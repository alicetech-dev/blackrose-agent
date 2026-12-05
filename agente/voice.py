"""Reproduce audio en canales de voz de Discord: un VoiceClient por guild, con una cola FIFO
para no solapar audios (la respuesta de un turno y un impulso espontáneo del latido pueden
llegar casi juntos). No escucha nada (sin STT): solo habla lo que le pasan.
"""
from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path

import discord

log = logging.getLogger("agente.voice")


class VoiceManager:
    def __init__(self):
        self._clients: dict[int, discord.VoiceClient] = {}
        self._queues: dict[int, asyncio.Queue] = {}
        self._workers: dict[int, asyncio.Task] = {}

    def connected(self, guild_id: int) -> bool:
        vc = self._clients.get(guild_id)
        return bool(vc and vc.is_connected())

    async def join(self, channel: discord.VoiceChannel) -> None:
        guild_id = channel.guild.id
        vc = self._clients.get(guild_id)
        if vc and vc.is_connected():
            if vc.channel.id != channel.id:
                await vc.move_to(channel)
            return
        self._clients[guild_id] = await channel.connect()
        self._queues[guild_id] = asyncio.Queue()
        self._workers[guild_id] = asyncio.create_task(self._worker(guild_id), name=f"voice-{guild_id}")

    async def leave(self, guild_id: int) -> None:
        vc = self._clients.pop(guild_id, None)
        if vc:
            await vc.disconnect(force=True)
        task = self._workers.pop(guild_id, None)
        if task:
            task.cancel()
        self._queues.pop(guild_id, None)

    async def leave_all(self) -> None:
        for guild_id in list(self._clients):
            await self.leave(guild_id)

    async def say(self, guild_id: int, audio_bytes: bytes) -> None:
        q = self._queues.get(guild_id)
        if q is not None:
            await q.put(audio_bytes)

    async def _worker(self, guild_id: int) -> None:
        q = self._queues[guild_id]
        try:
            while True:
                audio_bytes = await q.get()
                await self._play(guild_id, audio_bytes)
        except asyncio.CancelledError:
            pass

    async def _play(self, guild_id: int, audio_bytes: bytes) -> None:
        vc = self._clients.get(guild_id)
        if not vc or not vc.is_connected():
            return
        loop = asyncio.get_running_loop()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            path = f.name
        done = asyncio.Event()

        def after(err: Exception | None) -> None:
            if err:
                log.warning("[voz] error reproduciendo: %s", err)
            Path(path).unlink(missing_ok=True)
            loop.call_soon_threadsafe(done.set)

        try:
            vc.play(discord.FFmpegPCMAudio(path), after=after)
        except Exception:
            log.exception("[voz] no pude arrancar la reproducción")
            Path(path).unlink(missing_ok=True)
            return
        await done.wait()
