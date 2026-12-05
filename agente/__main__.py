"""Uso:  python -m agente [run|cli|check|serve]

run    bot de Discord (por defecto); con DOLL_SERVE_PORT también el WebSocket de las dolls
serve  solo el WebSocket de las dolls (sin Discord), en DOLL_SERVE_PORT o --port
cli    charla por terminal, sin Discord (para probar)
check  diagnóstico rápido; NO carga modelos
"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import logging
import pathlib
import sys

import httpx

from . import audio, config, modes as M, sleep_companion, trace, websearch
from .app import build_agent, build_dolls
from .llm import LLM
from .tts import TTS


def _logging(to_file: pathlib.Path | None = None) -> None:
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    if to_file:  # la TUI ocupa la terminal: los logs van a un archivo
        to_file.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(level=logging.INFO, format=fmt, filename=to_file)
    else:
        logging.basicConfig(level=logging.INFO, format=fmt)
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def _check(cfg: config.Config) -> int:
    llm = LLM(cfg)
    ok_llm = await llm.healthy()
    await llm.aclose()
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            ok_q = (await c.get(cfg.qdrant_url + "/collections")).status_code == 200
    except httpx.HTTPError:
        ok_q = False
    rows = [
        ("Token de Discord", bool(cfg.discord_token), "definido" if cfg.discord_token else "FALTA DISCORD_BOT_TOKEN"),
        ("Canales permitidos", bool(cfg.allowed_channels), str(sorted(cfg.allowed_channels) or "ninguno (solo DMs)")),
        ("llama-server", ok_llm, cfg.llm_url + (" (deep: " + cfg.llm_deep_url + ")" if cfg.llm_deep_url != cfg.llm_url else "")),
        ("Qdrant", ok_q, cfg.qdrant_url + ("" if ok_q else " — usaré modo embebido en disco")),
        ("Persona", cfg.persona_file.exists(), str(cfg.persona_file)),
        ("Embeddings", True, f"{cfg.embed_backend} ({cfg.embed_model})"),
        ("Búsqueda web", websearch.available(cfg),
         cfg.searxng_url or ("ddgs (DuckDuckGo, sin claves)" if websearch.available(cfg) else "desactivada: instala `ddgs` o define SEARXNG_URL")),
        ("TTS", cfg.tts_enabled, cfg.tts_url if cfg.tts_enabled else "desactivado (TTS_ENABLED=false)"),
    ]
    for name, ok, detail in rows:
        print(f"{'OK ' if ok else '-- '} {name}: {detail}")
    return 0 if cfg.discord_token else 1


def _show_trace(t: dict) -> None:
    if not t:
        return
    print("  ┌─ " + trace.summary(t) + " " + "─" * 30)
    for k, v in trace.rows(t):
        print(f"  │ {k:<8}{v[:300]}")
    print("  └" + "─" * 50)


async def _cli_plain(cfg: config.Config, debug: bool) -> None:
    agent = await build_agent(cfg)
    tts = TTS(cfg) if cfg.tts_enabled else None
    sleep_state: list = [None]  # [(task, stop_event)] o [None]; lista para poder mutarla desde la clausura
    hist: list[dict[str, str]] = []
    me = getpass.getuser().capitalize()
    print(f"Charla con {cfg.persona_name} [{cfg.language}]. Comandos: /debug /state /facts /reset /system /raw /sleep on|off. Ctrl+D para salir.")

    async def stop_sleep() -> None:
        if sleep_state[0]:
            sleep_state[0][1].set()

    try:
        while True:
            try:
                text = (await asyncio.to_thread(input, f"{me} > ")).strip()
            except EOFError:
                break
            if not text:
                continue
            if text.lower().startswith("/sleep"):
                arg = text[len("/sleep"):].strip().lower()
                if arg == "on":
                    if sleep_state[0]:
                        print("(ya te estoy hablando para dormir)")
                    else:
                        stop = asyncio.Event()

                        async def on_segment(seg: str, wav: bytes | None) -> None:
                            print(f"{cfg.persona_name} ~ {seg}")
                            if wav:
                                try:
                                    await audio.play(wav)
                                except audio.AudioError as e:
                                    print(f"(error de audio: {e})")

                        async def loop() -> None:
                            try:
                                await sleep_companion.run(agent, tts, on_segment, stop)
                            finally:
                                sleep_state[0] = None

                        sleep_state[0] = (asyncio.create_task(loop()), stop)
                        print("(ponete los audífonos...)" + ("" if tts else " (TTS_ENABLED=false: solo texto)"))
                elif arg == "off":
                    if sleep_state[0]:
                        await stop_sleep()
                        print("(listo, corto la vocecita)")
                    else:
                        print("(no te estaba hablando para dormir)")
                else:
                    print("Uso: /sleep on|off")
                continue
            if sleep_state[0]:
                if M.is_exit(text):
                    await stop_sleep()
                    print("(mmh? perdón, me quedé hablando sola)")
                else:
                    print("(te estoy hablando para dormir: decí /sleep off o 'stop' antes de charlar)")
                continue
            if text == "/debug":
                debug = not debug
                print(f"(debug {'activado' if debug else 'desactivado'})")
                continue
            if text == "/reset":
                hist.clear()
                print("(historial corto borrado; la memoria a largo plazo se conserva)")
                continue
            if text == "/state":
                print(agent.state.s, agent.state.layers(), sep="\n")
                continue
            if text == "/facts":
                print(agent.profiles.facts_text(0) or "(sin hechos aún)")
                continue
            if text == "/system":
                sysprompt = agent.last_trace.get("system")
                if not sysprompt:
                    print("(sin system prompt todavía: manda un mensaje primero)")
                else:
                    path = cfg.data_dir / "last_system_prompt.txt"
                    path.write_text(sysprompt, encoding="utf-8")
                    print(f"({len(sysprompt)} caracteres escritos en {path})")
                continue
            if text == "/raw":
                raw = agent.llm.last_raw
                if not raw:
                    print("(sin respuesta todavía: manda un mensaje primero)")
                else:
                    path = cfg.data_dir / "last_raw_response.txt"
                    path.write_text(raw, encoding="utf-8")
                    print(f"({len(raw)} caracteres SIN LIMPIAR (antes de strip_think/filtro) escritos en {path})")
                continue
            try:
                ans = await agent.reply(0, me, text, hist)
            except Exception as e:  # noqa: BLE001
                print(f"(error: {e})")
                continue
            hist += [{"role": "user", "content": text}, {"role": "assistant", "content": ans}]
            print(f"{cfg.persona_name} > {ans}")
            if debug:
                _show_trace(agent.last_trace)
    finally:
        await stop_sleep()
        await agent.drain()
        agent.state.save()
        await agent.llm.aclose()


async def _reindex(cfg: config.Config) -> None:
    from . import reindex as R
    from .memory.vault import Vault
    agent = await build_agent(cfg)
    n = await R.reindex(agent.memory, Vault(cfg.data_dir / "vault"),
                        progress=lambda i, t, new: print(f"\r  {i}/{t} notas·fragmentos ({new} nuevos)", end="", flush=True))
    print(f"\nReindexado desde el vault: {n} fragmentos nuevos. Total en memoria: {await agent.memory.count()}")
    await agent.llm.aclose()


async def _run(cfg: config.Config) -> None:
    from .discord_bot import AgentBot
    if not cfg.discord_token:
        sys.exit("Falta DISCORD_BOT_TOKEN en .env (ver .env.example)")
    agent = await build_agent(cfg)
    bot = AgentBot(cfg, agent)
    if cfg.doll_serve_port:  # mismo proceso que el bot: el Qdrant embebido admite un solo proceso
        from . import doll_serve
        dolls = await build_dolls(cfg, agent)
        await doll_serve.start(dolls, cfg.main_doll, cfg.doll_serve_port, research_minutes=_research_minutes())
        doll_serve.start_heartbeats(dolls, skip=cfg.main_doll, minutes=cfg.heartbeat_minutes)  # el suyo lo corre el bot
    async with bot:
        await bot.start(cfg.discord_token)


def _research_minutes() -> float:
    """DOLL_RESEARCH_MINUTES: cada cuánto investigan las dolls en internet (biblioteca compartida). 0 = nunca."""
    import os
    return float(os.getenv("DOLL_RESEARCH_MINUTES") or "12")


async def _serve(cfg: config.Config, port: int) -> None:
    from dataclasses import replace
    from . import doll_serve
    # sin Discord: nadie pide imágenes y la GPU no da; sin razonamiento largo (en CPU pasa el timeout del LLM)
    dolls = await build_dolls(replace(cfg, images_enabled=False, deep_thinking=False))
    await doll_serve.start(dolls, cfg.main_doll, port, research_minutes=_research_minutes())
    if cfg.heartbeat_minutes > 0:
        doll_serve.start_heartbeats(dolls, skip=None, minutes=cfg.heartbeat_minutes)
    await asyncio.Event().wait()


def main() -> None:
    ap = argparse.ArgumentParser(prog="agente")
    ap.add_argument("mode", nargs="?", default="run", choices=["run", "cli", "check", "reindex", "serve"])
    ap.add_argument("--port", type=int, default=0, help="serve: puerto del WebSocket de dolls (por defecto DOLL_SERVE_PORT o 8790)")
    ap.add_argument("--debug", action="store_true", help="cli: traza desplegada desde el inicio (en la TUI, F3 la pliega)")
    ap.add_argument("--plain", action="store_true", help="cli: modo de texto simple, sin TUI")
    args = ap.parse_args()
    mode = args.mode
    cfg = config.load()
    _logging(cfg.data_dir / "agente.log" if (mode == "cli" and not args.plain) else None)
    try:
        if mode == "check":
            sys.exit(asyncio.run(_check(cfg)))
        if mode == "serve":
            asyncio.run(_serve(cfg, args.port or cfg.doll_serve_port or 8790))
            return
        if mode == "reindex":
            asyncio.run(_reindex(cfg))
            return
        if mode == "cli" and not args.plain:
            from .tui import AgentTUI
            AgentTUI(cfg, expand_debug=args.debug).run()
        else:
            asyncio.run(_cli_plain(cfg, args.debug) if mode == "cli" else _run(cfg))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
