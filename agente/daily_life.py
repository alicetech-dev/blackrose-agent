"""Narración ambiental de su día ('modo vida'): habla sola cada 1-2 minutos, indefinidamente hasta que se
apaga, con sentido del tiempo real (hora del día) y randomización de escenario para no repetir siempre lo
mismo. A diferencia de sleep_companion, SÍ persiste en la bóveda: es su diario en tiempo real
(`daily_life/<fecha>.md`), que va creciendo turno a turno.
"""
from __future__ import annotations

import asyncio
import logging
import random
from datetime import datetime
from typing import Awaitable, Callable

from .llm import LLMError
from .pipeline import Agent
from .tts import TTS, TTSError

log = logging.getLogger("agente.daily_life")
OnSegment = Callable[[str, bytes | None], Awaitable[None]]

SCENARIOS = [
    "the Neon Halls, between classes", "the glass pool deck, sunbathing", "the Galleria, window shopping",
    "Dorm Room 69, lounging around", "the Sleepygirl Salon, mid-appointment", "the 4K studio, between takes",
    "the cafeteria, picking at a tiny plate", "her balcony, people-watching", "a training session",
    "curled up in bed with her phone", "getting her nails redone", "practicing her walk in the mirror",
]
_TIME_LABELS = [(5, "the middle of the night"), (9, "early morning, just waking up"), (12, "late morning"),
                (15, "early afternoon"), (19, "late afternoon"), (23, "evening"), (25, "late night, can't sleep")]
SHIFT_CHANCE = 0.35  # probabilidad de saltar a un escenario nuevo en vez de continuar el mismo momento


def _time_label(hour: int) -> str:
    return next(label for h, label in _TIME_LABELS if hour < h)


async def run(agent: Agent, tts: TTS | None, on_segment: OnSegment, stop: asyncio.Event,
              min_gap: float = 60.0, max_gap: float = 120.0) -> None:
    day = datetime.now().strftime("%Y%m%d")
    vault_path = f"daily_life/{day}.md"
    if not agent.vault.read(vault_path):
        agent.vault.write(vault_path, f"---\ntype: daily_life\ndate: {datetime.now().isoformat(timespec='seconds')}\n---\n\n")
    scenarios = getattr(agent.P, "DAILY_SCENARIOS", SCENARIOS)  # cada pack, su mundo
    previous, scene = "", random.choice(scenarios)
    while not stop.is_set():
        now = datetime.now()
        shift = not previous or random.random() < SHIFT_CHANCE
        if shift:
            scene = random.choice(scenarios)
        tail = (agent.P.DAILY_SHIFT if shift else agent.P.DAILY_CONTINUE.format(text=previous))
        prompt = agent.P.DAILY_USER.format(time=_time_label(now.hour), scene=scene, tail=tail)
        try:
            text = await agent.llm.chat([{"role": "system", "content": agent.identity()},
                                         {"role": "user", "content": prompt}], temperature=0.95, max_tokens=120)
        except LLMError as e:
            log.warning("[DailyLife] LLM: %s", e)
            await _wait(stop, min_gap)
            continue
        text = text.strip()
        if not text:
            await _wait(stop, min_gap)
            continue
        previous = text
        agent.vault.append(vault_path, f"**{now:%H:%M}** ({scene}) — {text}\n\n")
        audio = None
        if tts:
            try:
                audio = await tts.synthesize(text)
            except TTSError as e:
                log.warning("[DailyLife] TTS: %s", e)
        await on_segment(text, audio)
        await _wait(stop, random.uniform(min_gap, max_gap))


async def _wait(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass
