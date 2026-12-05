"""Charla autónoma en loop ('modo sleep'): segmentos cortos y continuos en la voz de la persona, pensados para
escuchar con audífonos mientras te quedás dormida. Usado por discord_bot.py (audio como adjunto) y tui.py/CLI
(audio por los parlantes vía audio.py). No persiste nada en la bóveda: es charla ambiental, no un recuerdo.
"""
from __future__ import annotations

import asyncio
import difflib
import logging
import re
import time
from typing import Awaitable, Callable

from . import modes as M
from .llm import LLMError
from .pipeline import Agent
from .tts import TTS, TTSError

log = logging.getLogger("agente.sleep")
OnSegment = Callable[[str, bytes | None], Awaitable[None]]


def _similar(a: str, b: str) -> bool:
    """El 4B a veces, con temas chicos como este, directamente ECOA el texto anterior que le pasamos
    como 'lo que dijiste hace un momento' en vez de continuar desde ahí."""
    norm = lambda t: re.sub(r"\W+", " ", t).lower().strip()  # noqa: E731
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio() > 0.92


async def run(agent: Agent, tts: TTS | None, on_segment: OnSegment, stop: asyncio.Event) -> None:
    cfg = agent.cfg
    block = M.block(cfg.persona_pack, "sleep")
    system = agent.identity() + ("\n\n" + block if block else "")
    previous, started = "", time.monotonic()
    while not stop.is_set():
        if cfg.sleep_max_minutes > 0 and time.monotonic() - started > cfg.sleep_max_minutes * 60:
            await on_segment("mmh... se me apagó la cabecita, dulces sueños 😴💤", None)
            return
        tail = agent.P.SLEEP_CONTINUE.format(text=previous) if previous else agent.P.SLEEP_FIRST
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": agent.P.SLEEP_USER.format(previous=tail)}]
        try:
            text = (await agent.llm.chat(messages, temperature=0.95, max_tokens=120)).strip()
            if previous and text and _similar(text, previous):
                # el 4B a veces se queda "pegado" repitiendo casi lo mismo en vez de continuar: primero
                # un pedido más insistente + temperatura más alta
                log.info("[Sleep] segmento repetido, regenerando")
                messages[0] = {"role": "system", "content": system + agent.P.NO_REPEAT}
                text = (await agent.llm.chat(messages, temperature=1.1, max_tokens=120)).strip() or text
            if previous and text and _similar(text, previous):
                # si con eso NO alcanzó (el "continuá desde acá" es en sí lo que lo engancha), se
                # corta el hilo del todo: arranca un tema nuevo como si fuera la primera frase de la
                # noche, en vez de insistir en seguir desde el mismo punto pegado
                log.info("[Sleep] seguía repetido: salto de tema")
                messages[1] = {"role": "user", "content": agent.P.SLEEP_USER.format(previous=agent.P.SLEEP_FIRST)}
                text = (await agent.llm.chat(messages, temperature=1.1, max_tokens=120)).strip() or text
        except LLMError as e:
            log.warning("[Sleep] LLM: %s", e)
            await _wait(stop, cfg.sleep_pause_seconds)
            continue
        if not text:
            await _wait(stop, cfg.sleep_pause_seconds)
            continue
        previous = text
        audio = None
        if tts:
            try:
                audio = await tts.synthesize(text)
            except TTSError as e:
                log.warning("[Sleep] TTS: %s", e)
        await on_segment(text, audio)
        await _wait(stop, cfg.sleep_pause_seconds)


async def _wait(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass
