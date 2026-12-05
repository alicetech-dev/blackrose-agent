"""Canal doll: streaming, etiquetas de cuerpo, varias dolls con experiencia propia y el WebSocket."""
import asyncio
import json

import httpx
import pytest
from aiohttp import ClientSession
from qdrant_client import QdrantClient

from agente import doll_serve, pipeline
from agente.app import build_agent, build_dolls
from agente.llm import LLM, LLMError
from agente.memory.embed import Embedder
from agente.memory.vector import VectorMemory
from agente.pipeline import strip_voice_tags

from .conftest import fake_transport, make_cfg

STREAM = ["<think>", "hmm</think>", "[emocion:feliz][gesto:saludo] Hola", "! Qué lindo", " verte. [mirar:chat] Contame."]


def sse(chunks):
    body = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks)
    return httpx.Response(200, text=body + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})


def streaming_transport(calls, chunks=STREAM):
    plain = fake_transport(calls)

    def handler(request):
        if request.method == "POST" and json.loads(request.content).get("stream"):
            calls.append(json.loads(request.content))
            return sse(chunks)
        return plain.handle_request(request)
    return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def _sin_espera(monkeypatch):
    monkeypatch.setattr(pipeline, "VOICE_LEARN_DELAY", 0.05)


VOICE = {"emociones": ["feliz", "triste"], "gestos": ["saludo"], "mirar": ["chat"], "cuerpo": "cyborg cat"}


async def _agent(cfg, calls, chunks=STREAM):
    mem = VectorMemory(cfg, Embedder(cfg), client=QdrantClient(":memory:"))
    return await build_agent(cfg, llm=LLM(cfg, transport=streaming_transport(calls, chunks)), memory=mem)


def test_strip_voice_tags():
    assert strip_voice_tags("[emocion:feliz][gesto:saludo] Hola!  [mirar: chat] Chau") == "Hola! Chau"
    assert strip_voice_tags("*[voces]: [emoção:alegre] [olhar:chat]* Hey!") == "Hey!"
    assert strip_voice_tags("ver [1] y [a]") == "ver [1] y [a]"  # números o una letra: no son etiquetas


async def test_chat_stream_skips_think(tmp_path):
    calls = []
    llm = LLM(make_cfg(tmp_path), transport=streaming_transport(calls))
    out = [c async for c in llm.chat_stream([{"role": "user", "content": "hola"}])]
    assert "".join(out).startswith("[emocion:feliz]") and "think" not in "".join(out)
    assert calls[0]["stream"] is True and calls[0]["cache_prompt"] is True
    await llm.aclose()


async def test_chat_stream_error_is_llmerror(tmp_path):
    llm = LLM(make_cfg(tmp_path), transport=httpx.MockTransport(lambda r: httpx.Response(503, text="loading")))
    try:
        [c async for c in llm.chat_stream([{"role": "user", "content": "hola"}])]
        raise AssertionError("tenía que fallar")
    except LLMError as e:
        assert "503" in str(e)
    await llm.aclose()


async def test_reply_stream_events_and_clean_memory(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    evs = [e async for e in a.reply_stream(1, "Alice", "te quiero mucho, ¿cómo estás hoy?", [], voice=VOICE)]
    types = [e["type"] for e in evs]
    assert types[0] == "reaction" and types[1] == "context" and types[-1] == "done" and "delta" in types
    assert evs[0]["emotion"].startswith("Una oleada de ternura")  # clasificada ANTES del LLM
    done = evs[-1]
    assert "[emocion:feliz]" in done["text"] and done["clean"] == "Hola! Qué lindo verte. Contame."
    system = calls[-1]["messages"][0]["content"]
    assert "VOICE CHANNEL" in system and "cyborg cat" in system and "feliz, triste" in system
    await a.drain()
    ep = a.vault.recent("episodes")[0]
    assert "Hola! Qué lindo" in ep and "[emocion" not in ep  # a memoria va sin etiquetas
    await a.llm.aclose()


async def test_reply_without_voice_has_no_tags_prompt(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    await a.reply(1, "Alice", "hola, contame algo", [])
    assert all("VOICE CHANNEL" not in m["content"] for c in calls for m in c.get("messages", []))
    await a.drain()
    await a.llm.aclose()


async def test_fast_skips_think_note(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    [e async for e in a.reply_stream(1, "Alice", "hola!", [], fast=True)]
    n_fast = len([c for c in calls if not c.get("response_format")])
    calls.clear()
    [e async for e in a.reply_stream(1, "Alice", "hola!", [], fast=False)]
    n_slow = len([c for c in calls if not c.get("response_format")])
    assert n_slow == n_fast + 1  # "pensar" es una llamada entera
    await a.drain()
    await a.llm.aclose()


async def test_build_dolls_separate_experience(tmp_path):
    calls = []
    cfg = make_cfg(tmp_path, main_doll="kuroki", extra_dolls=(("joy", "Joy"),), persona_name="Kuroki")
    main = await _agent(cfg, calls)
    dolls = await build_dolls(cfg, main)
    joy = dolls["joy"]
    assert set(dolls) == {"kuroki", "joy"} and joy.cfg.persona_name == "Joy" and "Joy" in joy.persona
    assert joy.llm is main.llm and joy.memory.client is main.memory.client  # mismo SO / misma GPU / un Qdrant
    assert joy.cfg.collection != main.cfg.collection and joy.cfg.data_dir == tmp_path / "dolls" / "joy"
    assert joy.state is not main.state and joy.lore_salt == "joy"
    assert joy.images is None and joy.tools.has("web_search") is joy.cfg.web_search  # latido sin dream, con web
    [e async for e in joy.reply_stream(1, "Alice", "me encanta tu cola de gata cyborg", [])]
    await joy.drain()
    assert joy.vault.recent("episodes") and not main.vault.recent("episodes")  # la experiencia es de Joy
    assert not [h for h in await main.memory.search("cola de gata", ["1"], limit=8) if h.type == "episode"]
    assert [h for h in await joy.memory.search("cola de gata", ["1"], limit=8) if h.type == "episode"]
    assert [h for h in await joy.memory.search("arcade robot", None, limit=3) if h.type == "lore"]  # el SO: canon
    await main.llm.aclose()


async def test_doll_server_protocol(tmp_path, unused_tcp_port):
    calls = []
    cfg = make_cfg(tmp_path, main_doll="kuroki", extra_dolls=(("joy", "Joy"),), persona_name="Kuroki")
    dolls = await build_dolls(cfg, await _agent(cfg, calls))
    runner = await doll_serve.start(dolls, "kuroki", unused_tcp_port)
    try:
        async with ClientSession() as s, s.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/") as ws:
            await ws.send_json({"cmd": "dolls", "req": 1})
            r = await ws.receive_json()
            assert r["req"] == 1 and [d["id"] for d in r["dolls"]] == ["kuroki", "joy"]

            async def turn(**msg):
                await ws.send_json(msg)
                evs = []
                while not evs or evs[-1]["type"] not in ("done", "error"):
                    evs.append(await asyncio.wait_for(ws.receive_json(), 5))
                return evs

            evs = await turn(doll="kuroki", user_id=1, user_name="Alice", text="hola chicas", voice=VOICE, req=2)
            assert evs[0]["type"] == "reaction" and evs[-1]["doll"] == "kuroki"
            evs = await turn(doll="joy", user_id=1, user_name="Alice", chime_in=True, req=3)
            assert evs[-1]["type"] == "done"
            joy_msgs = [c for c in calls if c.get("stream")][-1]["messages"]
            assert joy_msgs[-1]["content"].startswith("[Kuroki] Hola!")  # lo que dijo Kuroki, firmado por Kuroki
            assert "Kuroki is talking to you" in joy_msgs[0]["content"]  # encuadre de amigas
            await ws.send_json({"cmd": "state", "doll": "joy"})
            st = await ws.receive_json()
            assert st["name"] == "Joy" and "mood" in st
    finally:
        await runner.cleanup()
        for a in dolls.values():
            await a.drain()
        await dolls["kuroki"].llm.aclose()


async def test_voz_aprende_al_silencio_sin_perder(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    learned = []

    async def learn(llm, uid, name, text, lang):
        learned.append(text)
    a.profiles.learn = learn
    for t in ("I love matcha tea so much", "I work as a nurse at night"):
        [e async for e in a.reply_stream(1, "Alice", t, [], voice=VOICE, fast=True)]
    assert learned == []  # todavía no: está hablando
    await a.drain()
    assert learned == ["I love matcha tea so much", "I work as a nurse at night"]
    await a.llm.aclose()


async def test_fast_saltea_router_salvo_pedido(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    [e async for e in a.reply_stream(1, "Alice", "hola linda", [], voice=VOICE, fast=True)]
    assert not [c for c in calls if c.get("response_format")]
    calls.clear()
    [e async for e in a.reply_stream(1, "Alice", "buscá el clima de hoy", [], voice=VOICE, fast=True)]
    assert [c for c in calls if c.get("response_format")]  # router
    calls.clear()
    [e async for e in a.reply_stream(1, "Alice", "hola", [], voice={**VOICE, "idioma": "es"}, fast=True)]
    system = [c for c in calls if c.get("stream")][-1]["messages"][0]["content"]
    assert system.rstrip().endswith("answer in Spanish (rioplatense: vos, tenés).") and "SHORT" in system
    await a.drain()
    await a.llm.aclose()


async def test_slots_fijos_con_dos_slots(tmp_path):
    calls = []
    base = streaming_transport(calls)

    primed = []

    def handler(request):
        if request.method == "GET" and request.url.path == "/props":
            return httpx.Response(200, json={"total_slots": 2})
        if request.url.path == "/apply-template":
            msgs = json.loads(request.content)["messages"]
            return httpx.Response(200, json={"prompt": "<|im_start|>system\n" + msgs[0]["content"] + "<|im_end|>"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(len(json.loads(request.content)["content"]) // 4))})
        if request.url.path == "/completion":
            primed.append(json.loads(request.content))
            return httpx.Response(200, json={"content": ""})
        return base.handle_request(request)
    cfg = make_cfg(tmp_path)
    mem = VectorMemory(cfg, Embedder(cfg), client=QdrantClient(":memory:"))
    a = await build_agent(cfg, llm=LLM(cfg, transport=httpx.MockTransport(handler)), memory=mem)
    [e async for e in a.reply_stream(1, "Alice", "hola, contame de tu día en el estudio", [], voice=VOICE)]
    final = [c for c in calls if c.get("stream")][-1]
    aux = [c for c in calls if not c.get("stream")]
    assert final["id_slot"] == 0 and aux and all(c["id_slot"] == 1 for c in aux)
    assert len(primed) == 1 and primed[0]["id_slot"] == 0 and primed[0]["n_predict"] == 0
    [e async for e in a.reply_stream(1, "Alice", "y hoy?", [], voice=VOICE)]
    assert len(primed) == 1  # mismo prefijo estable: no se vuelve a cebar
    await a.drain()
    await a.llm.aclose()


async def test_doll_server_autonomia_modos_espontaneo(tmp_path, unused_tcp_port):
    calls = []
    cfg = make_cfg(tmp_path, main_doll="kuroki", extra_dolls=(("joy", "Joy"),), persona_name="Kuroki")
    dolls = await build_dolls(cfg, await _agent(cfg, calls))
    runner = await doll_serve.start(dolls, "kuroki", unused_tcp_port)
    try:
        async with ClientSession() as s, s.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/") as ws:
            async def hasta(pred):
                while True:
                    ev = await asyncio.wait_for(ws.receive_json(), 5)
                    if pred(ev):
                        return ev
            # modos
            await ws.send_json({"cmd": "modos", "doll": "joy", "req": 1})
            r = await hasta(lambda e: e.get("req") == 1)
            assert "lecture" in r["modos"] and r["autonomia"] == "off"
            await ws.send_json({"cmd": "modo", "doll": "joy", "user_id": 0, "modo": "lecture", "req": 2})
            assert (await hasta(lambda e: e.get("req") == 2))["modo"] == "lecture" and dolls["joy"].mode["0"] == "lecture"
            # espontáneo: Joy le habla a Kuroki, con su nombre en la consigna
            await ws.send_json({"doll": "joy", "espontaneo": "a_la_otra", "user_name": "Alice", "req": 3})
            done = await hasta(lambda e: e.get("req") == 3 and e["type"] in ("done", "error"))
            msgs = [c for c in calls if c.get("stream")][-1]["messages"]
            assert done["type"] == "done" and msgs[-1]["content"] == "(your turn)"  # la consigna no se "dice"
            assert "WHAT TO DO NOW" in msgs[0]["content"] and "Kuroki" in msgs[0]["content"]
            # autonomía "vida": el primer segmento llega a todos los clientes, sin req
            await ws.send_json({"cmd": "autonomia", "doll": "kuroki", "modo": "vida", "req": 4})
            seg = await hasta(lambda e: e["type"] == "segmento")
            assert seg["doll"] == "kuroki" and seg["origen"] == "vida" and seg["text"]
            await ws.send_json({"cmd": "autonomia", "doll": "kuroki", "modo": "off", "req": 5})
            assert (await hasta(lambda e: e.get("req") == 5))["modo"] == "off"
    finally:
        await runner.cleanup()
        for a in dolls.values():
            await a.drain()
        await dolls["kuroki"].llm.aclose()


async def test_eco_se_regenera_antes_de_hablar(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    hist = [{"role": "user", "content": "[Joy] Hola! Qué lindo verte. Contame todo."}]
    evs = [e async for e in a.reply_stream("doll:joy", "Joy", "Hola! Qué lindo verte. Contame todo.", hist[:0],
                                           voice=VOICE, friend=True)]
    streams = [c for c in calls if c.get("stream")]
    assert len(streams) == 2  # el primer intento copiaba a Joy: se cortó y se regeneró (sin decir nada antes)
    assert "Do not repeat" in streams[1]["messages"][0]["content"] or streams[1]["temperature"] > 0.8
    await a.drain()
    await a.llm.aclose()


async def test_charla_entre_dolls_se_guarda_con_la_otra_como_hablante(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    [e async for e in a.reply_stream("doll:kuroki", "Kuroki", "Joy, how do you pay for your upgrades?", [],
                                     voice=VOICE, friend=True)]
    await a.drain()
    ep = a.vault.recent("episodes")[0]
    assert "**Kuroki:** Joy, how do you pay" in ep and "Alice" not in ep
    await a.llm.aclose()


async def test_biblioteca_compartida(tmp_path, monkeypatch):
    from agente import inner_life
    from agente.biblioteca import Biblioteca

    async def search(cfg, q, n, news=False):
        return [{"title": "Budget tips", "snippet": "Save 20% for upgrades", "url": "https://example.com/a"}]

    async def fetch(url, max_chars=2000):
        return "Plan a monthly budget for beauty and tech upgrades."
    monkeypatch.setattr(inner_life.websearch, "search", search)
    monkeypatch.setattr(inner_life, "fetch_text", fetch)
    calls = []
    cfg = make_cfg(tmp_path, main_doll="kuroki", extra_dolls=(("joy", "Joy"),), persona_name="Kuroki")
    dolls = await build_dolls(cfg, await _agent(cfg, calls))
    lib = Biblioteca(tmp_path, dolls)
    ev = await lib.investigar("joy", tema="budgeting for body upgrades")
    assert ev["consulta"] == "budgeting for body upgrades" and ev["texto"]
    nota = lib.vault.read(ev["nota"])
    assert "Investigado por **Joy**" in nota and "[[" in nota  # enlazada a la nota de Joy (grafo de Obsidian)
    assert dolls["joy"].vault.list("docs")  # también en la bóveda de quien investigó
    assert any("budgeting" in n for n in dolls["kuroki"].news)  # novedad para la otra
    hits = await dolls["kuroki"].memory.search("budget upgrades", None, limit=5, types=["doc"])
    assert hits and "Joy read online" in hits[0].text  # y en su memoria
    assert "shared library" in dolls["kuroki"]._system("Alice", "", "chat", [])
    for a in dolls.values():
        await a.drain()
    await dolls["kuroki"].llm.aclose()


async def test_charla_con_tema(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path, min_sim=0.0), calls)  # el embedder "hash" de los tests da similitud ~0
    await a.memory.add("Joy read online about sponsors: always sign a clear monthly agreement", type="doc")
    [e async for e in a.reply_stream("doll:joy", "Joy", "So how do you choose a sponsor?", [], voice=VOICE,
                                     friend=True, tema="finding a good sponsor")]
    system = [c for c in calls if c.get("stream")][-1]["messages"][0]["content"]
    assert "You two are discussing: finding a good sponsor" in system
    assert "monthly agreement" in system  # lo que leyeron sobre el tema entra al prompt
    await a.drain()
    await a.llm.aclose()


async def test_replica_con_postura(tmp_path):
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    [e async for e in a.reply_stream("doll:joy", "Joy", "Sponsors are the only real way to make money.", [],
                                     voice=VOICE, friend=True, postura="contradecir")]
    system = [c for c in calls if c.get("stream")][-1]["messages"][0]["content"]
    assert "HOW TO ANSWER HER NOW: Disagree with her" in system
    await a.drain()
    await a.llm.aclose()


async def test_tele_de_fondo(tmp_path):
    """El video que pasa en la pantalla grande: el turno "tele" siempre sabe qué video es."""
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    vr = {"nombre": "Alice", "video": "speedrun of a retro racing game"}
    [e async for e in a.spontaneous_stream("tele", "Alice", [], voice=VOICE, other="Joy", vr=vr)]
    tele = [c["messages"][0]["content"] for c in calls if c.get("stream")][-1]
    assert "speedrun of a retro racing game" in tele and "big screen" in tele
    await a.drain()
    await a.llm.aclose()


async def test_ocurrencia_trae_una_chispa_distinta(tmp_path):
    """Turno "ocurrencia": una idea que sale de la nada, armada con una chispa al azar (no siempre la misma)."""
    calls = []
    a = await _agent(make_cfg(tmp_path), calls)
    chispas = set()
    for _ in range(6):
        [e async for e in a.spontaneous_stream("ocurrencia", "Alice", [], voice=VOICE, other="Joy")]
        system = [c for c in calls if c.get("stream")][-1]["messages"][0]["content"]
        assert "popped into your head" in system and "{chispa}" not in system
        chispas.add(system.split("HAVE to say it: ", 1)[1].split(". Make it", 1)[0])
    assert len(chispas) > 1
    await a.drain()
    await a.llm.aclose()
