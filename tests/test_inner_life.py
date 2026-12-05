import json
import time

import httpx
import pytest

from agente import imagegen
from agente.imagegen import ImageError, ImageGen
from agente.inner_life import Heartbeat

PNG = b"\x89PNG\r\n\x1a\nfake-image-bytes"


def comfy_transport(calls, fail_first=0):
    state = {"n": 0}

    def handler(req):
        calls.append((req.method, req.url.path))
        if req.url.path == "/prompt":
            state["n"] += 1
            if state["n"] <= fail_first:
                return httpx.Response(503, text="VRAM insuficiente para comfy")
            body = json.loads(req.content)["prompt"]
            calls.append(("PROMPT", body))
            return httpx.Response(200, json={"prompt_id": "abc"})
        if req.url.path == "/history/abc":
            return httpx.Response(200, json={"abc": {"status": {"status_str": "success"},
                                                     "outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=PNG)
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def _hb(agent, cfg, calls, fail_first=0):
    import dataclasses
    agent.cfg = dataclasses.replace(cfg, images_enabled=True)
    hb = Heartbeat(agent, send=None)
    hb.images = ImageGen(agent.cfg, transport=comfy_transport(calls, fail_first), poll=0)
    agent.state.s.last_interaction = 0
    return hb


def test_inject_finds_prompt_nodes_and_sets_seed():
    wf = json.load(open("workflows/dream_sdxl.json"))
    out = imagegen.inject(wf, "POS", "NEG", seed=5)
    assert out["6"]["inputs"]["text"] == "POS" and out["7"]["inputs"]["text"] == "NEG"
    assert out["3"]["inputs"]["seed"] == 5 and out["9"]["inputs"]["filename_prefix"] == "agente_dream"
    assert wf["6"]["inputs"]["text"] == ""                      # el original no se muta
    with pytest.raises(ImageError):
        imagegen.inject({"1": {"class_type": "SaveImage", "inputs": {}}}, "p", "n")


async def test_dream_writes_note_with_embedded_image(agent, cfg):
    calls = []
    hb = _hb(agent, cfg, calls)
    out = await hb.tick_once("dream")
    assert out.startswith("dream:dreams/") and out.endswith("(image ok)")
    note = agent.vault.read(hb.last_result["note"])
    assert "![[" in note and "image: ok" in note and "I wove this for you." in note
    png = agent.vault.abs(hb.last_result["image"].split("vault/")[-1])
    assert png.read_bytes() == PNG
    sent = [c[1] for c in calls if c[0] == "PROMPT"][0]
    assert "1girl, neon lights, dreamy" in sent["6"]["inputs"]["text"] and "synthwave aesthetic" in sent["6"]["inputs"]["text"]
    hits = await agent.memory.search("neon doll dream", ["operator"], limit=3)
    assert any(h.type == "dream" for h in hits)


async def test_dream_without_gpu_stays_pending_and_is_retried(agent, cfg):
    calls = []
    hb = _hb(agent, cfg, calls, fail_first=1)
    out = await hb.tick_once("dream")
    assert "(image pending)" in out
    rel = hb.last_result["note"]
    assert "image: pending" in agent.vault.read(rel) and "VRAM" in agent.vault.read(rel)
    out2 = await hb.tick_once("dream")                        # el siguiente sueño reintenta el pendiente
    assert out2.startswith("dream:") and "(image ok)" in out2
    note = agent.vault.read(rel)
    assert "image: ok" in note and "![[" in note and "error:" not in note


async def test_dream_blocks_minor_terms_in_image_prompt(agent, cfg, monkeypatch):
    hb = _hb(agent, cfg, [])

    async def bad(messages, schema, **kw):
        return {"title": "x", "image_prompt": "a schoolgirl in a classroom", "caption": "c"}
    monkeypatch.setattr(agent.llm, "json_chat", bad)
    out = await hb.tick_once("dream")
    assert "(image blocked)" in out and hb.last_result["image"] is None


async def test_research_uses_real_search_pages_and_writes_sources(agent, cfg, monkeypatch):
    import dataclasses
    from agente import inner_life, websearch
    agent.cfg = dataclasses.replace(cfg, web_search=True)

    async def fake_search(c, q, n=5, news=False):
        return [{"title": "Yerba mate", "url": "https://example.org/mate", "snippet": "A traditional drink"}]

    async def fake_fetch(url, max_chars=0):
        return "Yerba mate is a caffeine-rich infusion from South America."
    monkeypatch.setattr(websearch, "search", fake_search)
    monkeypatch.setattr(inner_life, "fetch_text", fake_fetch)
    hb = Heartbeat(agent, send=None)
    agent.state.s.last_interaction = 0
    out = await hb.tick_once("research", arg="yerba mate history")
    assert out.startswith("research:docs/")
    note = agent.vault.read(hb.last_result["note"])
    assert "## Sources" in note and "https://example.org/mate" in note
    assert await agent.memory.search("yerba mate infusion", ["99"], limit=3, types=["doc"])  # compartido con cualquier usuario


async def test_monologue_and_forced_run_bypass_activity_check(agent, cfg):
    hb = Heartbeat(agent, send=None)
    agent.state.s.last_interaction = time.time()              # usuario activo
    assert (await hb.tick_once("monologue")).startswith("skip:")
    out = await hb.tick_once("monologue", arg="being a doll", force=True)
    assert out.startswith("monologue:monologues/")
    assert "being a doll" in agent.vault.read(hb.last_result["note"])


async def test_notify_reports_results(agent, cfg):
    seen = []
    hb = Heartbeat(agent, send=None, notify=seen.append)
    agent.state.s.last_interaction = 0
    await hb.tick_once("monologue", arg="x topic")
    assert seen and seen[0].startswith("monologue:")


async def test_imagegen_survives_hung_polls_and_reads_result_from_disk(cfg, tmp_path):
    """Otro cliente pide el LLM al orquestador: el sondeo se cuelga y ComfyUI se apaga. La imagen ya está en disco."""
    import dataclasses
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if req.url.path == "/prompt":
            body = json.loads(req.content)["prompt"]
            prefix = body["9"]["inputs"]["filename_prefix"]
            (tmp_path / f"{prefix}_00001_.png").write_bytes(PNG)        # ComfyUI terminó y guardó (tras la petición)
            return httpx.Response(200, json={"prompt_id": "abc"})
        raise httpx.ReadTimeout("bloqueado por el cambio de GPU")       # /history y /view colgados

    c = dataclasses.replace(cfg, comfy_output_dir=tmp_path, comfy_timeout=5)
    img = await ImageGen(c, transport=httpx.MockTransport(handler), poll=0).generate("p")
    assert img == PNG                                                    # aunque /history se cuelgue, la recoge del disco


async def test_imagegen_tolerates_timeouts_then_succeeds_via_history(cfg):
    n = {"h": 0}

    def handler(req):
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "abc"})
        if req.url.path == "/history/abc":
            n["h"] += 1
            if n["h"] < 3:
                raise httpx.ReadTimeout("orquestador cambiando de GPU")
            return httpx.Response(200, json={"abc": {"status": {"status_str": "success"},
                                                     "outputs": {"9": {"images": [{"filename": "a.png"}]}}}})
        return httpx.Response(200, content=PNG)
    import dataclasses
    c = dataclasses.replace(cfg, comfy_timeout=5)
    assert await ImageGen(c, transport=httpx.MockTransport(handler), poll=0).generate("p") == PNG and n["h"] == 3


async def test_imagegen_qwen_backend_posts_generate_and_returns_png(cfg):
    import dataclasses
    seen = {}

    def handler(req):
        seen["path"], seen["body"] = req.url.path, json.loads(req.content)
        return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})

    c = dataclasses.replace(cfg, image_backend="qwen", images_enabled=True, qwen_width=768, qwen_height=512)
    gen = ImageGen(c, transport=httpx.MockTransport(handler))
    assert gen.available()  # sin workflow de ComfyUI también cuenta
    assert await gen.generate("a cat") == PNG
    assert seen["path"] == "/generate" and seen["body"]["prompt"] == "a cat"
    assert (seen["body"]["width"], seen["body"]["height"]) == (768, 512) and seen["body"]["negative"] == c.image_negative


async def test_imagegen_qwen_backend_maps_errors(cfg):
    import dataclasses
    c = dataclasses.replace(cfg, image_backend="qwen")
    for resp, msg in ((httpx.Response(503, text="sin VRAM"), "VRAM"), (httpx.Response(500, text="boom"), "falló")):
        with pytest.raises(ImageError, match=msg):
            await ImageGen(c, transport=httpx.MockTransport(lambda r, resp=resp: resp)).generate("p")

    def down(req):
        raise httpx.ConnectError("refused")
    with pytest.raises(ImageError, match="No conecto"):
        await ImageGen(c, transport=httpx.MockTransport(down)).generate("p")


def test_image_prompts_follow_backend(cfg):
    import dataclasses, random
    from agente import prompts as P
    from agente.imagegen import compose, qwen_size
    c = dataclasses.replace(cfg, image_backend="qwen", image_style="STYLE", image_hair="long blonde hair", qwen_width=0, qwen_height=0)
    r = random.Random(1)
    p = compose(c, "in a pool", r)
    assert p.startswith("STYLE, long blonde hair, ") and p.endswith(", in a pool") and p.count(",") == 3  # pelo + encuadre por defecto
    q = compose(c, "pink ponytail, close-up portrait, in a pool", r)
    assert q == "STYLE, pink ponytail, close-up portrait, in a pool"  # la escena manda: no se agrega pelo ni encuadre
    assert compose(dataclasses.replace(c, image_backend="comfy", image_hair=""), "pool") == "STYLE, pool"
    assert qwen_size(c, "close-up portrait") == (768, 768) and qwen_size(c, "full body shot") == (768, 1024)
    assert qwen_size(dataclasses.replace(c, qwen_width=640, qwen_height=896), "x") == (640, 896)
    assert "VARY" in P.IMAGE_FORMAT["qwen"] and "tags" in P.IMAGE_FORMAT["comfy"]
    assert "{" not in P.DREAM.format(name="X", material="m", image_format=P.IMAGE_FORMAT["qwen"]).split("Inspiration:")[0]


async def test_draw_generates_directly_without_calling_the_llm(agent, cfg, calls):
    """`!blackrose image "prompt"`: va directo al generador (sin router ni LLM), con el estilo aplicado y el filtro de seguridad."""
    import dataclasses
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, content=PNG)

    agent.cfg = dataclasses.replace(cfg, images_enabled=True, image_backend="qwen", image_style="STYLE", image_hair="")
    agent.images = ImageGen(agent.cfg, transport=httpx.MockTransport(handler))
    n = len(calls)
    assert await agent.draw("  a woman\nin a pool  ") == PNG
    assert len(calls) == n                                          # ni una llamada al LLM
    assert sent[0]["prompt"].startswith("STYLE, ") and sent[0]["prompt"].endswith("a woman in a pool")
    with pytest.raises(ImageError, match="bloqueado"):
        await agent.draw("a school girl")
    with pytest.raises(ImageError, match="falta"):
        await agent.draw("   ")
    agent.images = None
    with pytest.raises(ImageError, match="desactivadas"):
        await agent.draw("x")


async def test_image_gate_blocks_heartbeat_and_makes_chat_wait(agent, cfg):
    import asyncio, dataclasses
    from agente.imagegen import IMAGE_GATE
    agent.cfg = dataclasses.replace(cfg, images_enabled=True)
    hb = Heartbeat(agent, send=None)
    agent.state.s.last_interaction = 0
    assert not IMAGE_GATE.busy
    async with IMAGE_GATE:
        assert IMAGE_GATE.busy
        assert await hb.tick_once("monologue") == "skip:imagen_en_curso"
        assert await IMAGE_GATE.wait_idle(0.05) is False            # sigue ocupada
    assert not IMAGE_GATE.busy and await IMAGE_GATE.wait_idle(0.05) is True

    async def finish():
        async with IMAGE_GATE:
            await asyncio.sleep(0.05)
    t = asyncio.create_task(finish()); await asyncio.sleep(0)
    assert await IMAGE_GATE.wait_idle(2) is True                     # la charla espera y sigue cuando termina
    await t
