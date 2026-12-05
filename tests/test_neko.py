"""Pack `neko` (modo para stream, PG-13): prompts propios, sin rastros de otros packs, memoria aparte y chat público."""
import asyncio
import json
import re

from aiohttp import ClientSession
from qdrant_client import QdrantClient

import pytest

from agente import config, daily_life, pipeline, prompts
from agente.app import build_agent, build_dolls
from agente import doll_serve
from agente.inner_life import Heartbeat
from agente.llm import LLM
from agente.memory.embed import Embedder
from agente.memory.vector import VectorMemory

from .conftest import make_cfg
from .test_dolls import VOICE, streaming_transport

# Palabras del mundo de otros packs (romance, roleplay, hipnosis): no pueden aparecer en NADA de lo que el pack
# neko (público, PG-13) le manda al LLM.
PROHIBIDO = re.compile(r"institut|daddy|boyfriend|novio|\bdolls?\b|\balphas?\b|sponsor|trance", re.I)


@pytest.fixture(autouse=True)
def _sin_espera(monkeypatch):
    monkeypatch.setattr(pipeline, "VOICE_LEARN_DELAY", 0.05)


def neko_cfg(tmp_path, **over):
    return make_cfg(tmp_path, persona_pack="neko", adult=False, persona_name="Blackrose", main_doll="rose",
                    extra_dolls=(("joy", "Joy"),), operator_ids=frozenset({0}),
                    persona_file=config.ROOT / "prompts" / "persona.core.neko.en.md", **over)


async def neko_dolls(tmp_path, calls, **over):
    cfg = neko_cfg(tmp_path, **over)
    mem = VectorMemory(cfg, Embedder(cfg), client=QdrantClient(":memory:"))
    main = await build_agent(cfg, llm=LLM(cfg, transport=streaming_transport(calls)), memory=mem)
    return await build_dolls(cfg, main)


async def cerrar(dolls):
    for a in dolls.values():
        await a.drain()
    await next(iter(dolls.values())).llm.aclose()


def enviado(calls) -> str:
    return "\n".join(m["content"] for c in calls for m in c["messages"])


def test_config_neko_es_sfw(monkeypatch, tmp_path):
    monkeypatch.setenv("PERSONA_PACK", "neko")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("PERSONA_FILE", raising=False)
    cfg = config.load()
    assert cfg.persona_pack == "neko" and not cfg.adult and not cfg.require_nsfw_channel
    assert cfg.persona_file.name == "persona.core.neko.en.md" and cfg.data_dir == tmp_path


def test_prompts_por_pack():
    P = prompts.for_pack("neko")
    assert prompts.for_pack("neutral") is prompts  # el pack base usa el módulo tal cual: nada cambia
    assert P.DOLL_FRIEND != prompts.DOLL_FRIEND and P.ROUTER == prompts.ROUTER  # pisa lo suyo, hereda lo común
    assert P.DOLL_AUTONOMY == ("vida",) and "sleep" in prompts.DOLL_AUTONOMY
    propios = [v for k, v in vars(P).items() if getattr(prompts, k, None) != v]
    assert propios and not PROHIBIDO.search(json.dumps(propios, ensure_ascii=False))


async def test_neko_no_manda_nada_de_otros_packs(tmp_path):
    calls = []
    dolls = await neko_dolls(tmp_path, calls)
    rose, joy = dolls["rose"], dolls["joy"]
    assert rose.modes_avail == [] and rose.lore == {} and rose.phrases == []
    # cada una es su personaje (aspecto sembrado en SU bóveda), sobre la misma persona base
    assert "Blackrose" in rose.vault.read("self/aspecto.md") and "hacker" in rose.vault.read("self/aspecto.md")
    assert "the cool one" in joy.vault.read("self/aspecto.md")
    [e async for e in rose.reply_stream(0, "Alice", "hola! qué opinás de los modelos locales de IA hoy en día?", [],
                                        voice=VOICE, fast=False)]
    [e async for e in joy.reply_stream("doll:rose", "Blackrose", "[Blackrose] Arch es mejor, punto.", [], voice=VOICE,
                                       friend=True, tema="Linux vs Windows", postura="contradecir")]
    for kind in prompts.SPONTANEOUS:
        [e async for e in joy.spontaneous_stream(kind, "Alice", [], voice=VOICE, other="Blackrose")]
    [e async for e in rose.reply_stream("yt:pepe", "Pepe", "hola chicas, saludos desde el chat!", [], voice=VOICE,
                                        fast=True, public=True)]
    hb = Heartbeat(rose, None)
    assert (await hb.tick_once("monologue", arg="open source", force=True)).startswith("monologue:monologues/")
    assert await hb.tick_once("lore", force=True) == "lore:sin_lore"  # no inventa recuerdos del otro mundo
    stop = asyncio.Event()

    async def un_segmento(text, _audio):
        stop.set()
    await asyncio.wait_for(daily_life.run(joy, None, un_segmento, stop, min_gap=0, max_gap=0), 5)
    texto = enviado(calls)
    assert "cat-girl" in texto and "co-host" in texto and "hacker" in texto and "viewer" in texto
    assert "Alice is the streamer" in texto
    assert not PROHIBIDO.search(texto), PROHIBIDO.search(texto)
    await cerrar(dolls)


async def test_neko_memoria_aparte(tmp_path):
    """Todo lo del modo SFW vive bajo SU data_dir (bóvedas, estado, Qdrant embebido) y en SUS colecciones."""
    calls = []
    dolls = await neko_dolls(tmp_path / "data_sfw", calls, collection="stream_memory")
    rose, joy = dolls["rose"], dolls["joy"]
    assert rose.vault.root == (tmp_path / "data_sfw" / "vault").resolve()
    assert joy.vault.root == (tmp_path / "data_sfw" / "dolls" / "joy" / "vault").resolve()
    assert (rose.cfg.collection, joy.cfg.collection) == ("stream_memory", "stream_memory_joy")
    assert not await rose.memory.search("arcade robot Pixel", None, limit=3, types=["lore"])  # sin canon del otro pack
    await cerrar(dolls)


async def test_publico_no_abre_urls_ni_arma_perfil(tmp_path, monkeypatch):
    calls = []
    dolls = await neko_dolls(tmp_path, calls)
    rose, usadas = dolls["rose"], []

    async def route(text, history, current="chat"):
        return "read_url", "http://ip-logger.example/x", "keep"

    async def run(name, arg, user_id, hint=""):
        usadas.append(name)
        return "contenido"
    monkeypatch.setattr(rose, "_route", route)
    monkeypatch.setattr(rose.tools, "run", run)
    texto = "I am Pepe and I live in Springfield, read this http://ip-logger.example/x please"
    evs = [e async for e in rose.reply_stream("yt:pepe", "Pepe", texto, [], voice=VOICE, public=True)]
    await rose.drain()
    assert next(e for e in evs if e["type"] == "context")["tool"] == "conversation" and usadas == []
    assert rose.profiles.known_users() == [] and rose.vault.recent("episodes")  # episodio sí, perfil no
    [e async for e in rose.reply_stream(0, "Alice", texto, [], voice=VOICE)]  # la operadora sí puede
    assert usadas == ["read_url"]
    await cerrar(dolls)


async def test_servidor_neko(tmp_path, unused_tcp_port):
    calls = []
    dolls = await neko_dolls(tmp_path, calls)
    runner = await doll_serve.start(dolls, "rose", unused_tcp_port)
    try:
        async with ClientSession() as s, s.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/") as ws:
            async def pedir(**msg):
                await ws.send_json(msg)
                evs = []
                while not evs or (evs[-1]["type"] not in ("done", "error") and "cmd" not in msg):
                    evs.append(await asyncio.wait_for(ws.receive_json(), 5))
                return evs[-1]
            r = await pedir(cmd="dolls", req=1)
            assert r["sfw"] is True and r["pack"] == "neko" and [d["name"] for d in r["dolls"]] == ["Blackrose", "Joy"]
            r = await pedir(cmd="modos", doll="joy", req=2)
            assert r["modos"] == ["chat"] and r["impulsos"] == ["reflect", "research", "monologue"]
            assert r["autonomias"] == ["vida"]
            assert (await pedir(cmd="autonomia", doll="joy", modo="sleep", req=3))["type"] == "error"
            await pedir(doll="rose", user_id="yt:pepe", user_name="Pepe", text="hola desde el chat", publico=True,
                        voice=VOICE, req=4)
            await pedir(doll="joy", user_id=0, user_name="Alice", text="y vos Joy?", voice=VOICE, req=5)
            vista = [c for c in calls if c.get("stream")][-1]["messages"]
            assert {"role": "user", "content": "[Pepe · chat] hola desde el chat"} in vista  # el espectador va firmado
    finally:
        await runner.cleanup()
        await cerrar(dolls)
