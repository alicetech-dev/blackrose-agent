"""Grok as the agent's brain: a tiny llama-server look-alike that forwards to xAI (https://api.x.ai).

The agent speaks OpenAI /v1/chat/completions to LLM_URL and uses a few llama.cpp extras (slots, prompt cache, DRY).
This shim strips those extras, sets the Grok model and forwards everything to xAI, streaming included, so the
agent runs on Grok with zero GPU (the laptop GPU stays free for avatars, OBS and image generation).

  .venv/bin/python -m agente.grok_shim [--puerto 8087] [--modelo grok-4.20-0309-non-reasoning]
  LLM_URL=http://127.0.0.1:8087 .venv/bin/python -m agente run

- Key: XAI_API_KEY or GROK_API_KEY, from the environment or ./.env (never logged).
- /health and /props answer locally (1 slot, so the agent pins no slots); /apply-template, /tokenize and
  /completion return 404, so the agent skips cache priming.
- If xAI rejects a JSON schema (response_format), the request is retried without it.
"""
from __future__ import annotations

import argparse
import logging
import os

import httpx
from aiohttp import web

log = logging.getLogger("agente.grok")
XAI = "https://api.x.ai/v1/chat/completions"
MODELO = "grok-4.20-0309-non-reasoning"
PERMITIDOS = {"messages", "temperature", "max_tokens", "stream", "response_format", "top_p", "stop", "seed"}


def clave() -> str:
    for nombre in ("XAI_API_KEY", "GROK_API_KEY"):
        if os.getenv(nombre):
            return os.environ[nombre]
    try:
        with open(".env", encoding="utf-8") as f:
            for ln in f:
                nombre, _, valor = ln.partition("=")
                if nombre.strip() in ("XAI_API_KEY", "GROK_API_KEY") and valor.strip():
                    return valor.strip().strip("'\"")
    except OSError:
        pass
    return ""


def limpiar(body: dict, modelo: str) -> dict:
    """Keeps only the fields xAI accepts (drops id_slot, cache_prompt, DRY, chat_template_kwargs...) and sets the model."""
    p = {k: v for k, v in body.items() if k in PERMITIDOS}
    p["model"] = modelo
    return p


def app(modelo: str, key: str) -> web.Application:
    cli = httpx.AsyncClient(timeout=httpx.Timeout(15, read=120))
    hdr = {"Authorization": f"Bearer {key}"}
    a = web.Application()

    async def health(_):
        return web.json_response({"status": "ok"})

    async def props(_):
        return web.json_response({"total_slots": 1})

    async def chat(req: web.Request):
        p = limpiar(await req.json(), modelo)
        if not p.get("stream"):
            r = await cli.post(XAI, json=p, headers=hdr)
            if r.status_code == 400 and "response_format" in p:
                p.pop("response_format")
                r = await cli.post(XAI, json=p, headers=hdr)
            if r.status_code != 200:
                log.warning("xai %s: %s", r.status_code, r.text[:200])
            return web.Response(body=r.content, status=r.status_code, content_type="application/json")
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        async with cli.stream("POST", XAI, json=p, headers=hdr) as r:
            if r.status_code != 200:
                txt = (await r.aread()).decode(errors="replace")
                log.warning("xai %s: %s", r.status_code, txt[:200])
                return web.Response(text=txt, status=r.status_code)
            await resp.prepare(req)
            async for trozo in r.aiter_raw():
                await resp.write(trozo)
        await resp.write_eof()
        return resp

    async def cerrar(_):
        await cli.aclose()

    a.router.add_get("/health", health)
    a.router.add_get("/props", props)
    a.router.add_post("/v1/chat/completions", chat)
    a.on_cleanup.append(cerrar)
    return a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--puerto", type=int, default=8087)
    ap.add_argument("--modelo", default=os.getenv("GROK_MODEL", MODELO))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    key = clave()
    if not key:
        raise SystemExit("Missing XAI_API_KEY (environment or .env). Get one at https://console.x.ai")
    log.info("Grok shim on 127.0.0.1:%d -> %s (%s)", a.puerto, XAI, a.modelo)
    web.run_app(app(a.modelo, key), host="127.0.0.1", port=a.puerto, print=None)


if __name__ == "__main__":
    main()
