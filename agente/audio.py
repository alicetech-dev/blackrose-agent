"""Reproduce bytes de audio (wav) por los parlantes/auriculares locales. Solo lo usan la TUI y el CLI plano
(en Discord el audio se manda como adjunto, no hace falta reproducirlo acá).
"""
from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

# En orden de preferencia: lo primero que esté instalado se usa. paplay (PipeWire/PulseAudio) es lo
# más probable en un escritorio Linux moderno; el resto son fallbacks razonables.
_PLAYERS = (
    ("paplay", ["paplay", "{f}"]),
    ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "{f}"]),
    ("mpv", ["mpv", "--no-video", "--really-quiet", "{f}"]),
    ("aplay", ["aplay", "-q", "{f}"]),
)


class AudioError(RuntimeError):
    pass


def _cmd(path: str) -> list[str] | None:
    for name, tpl in _PLAYERS:
        if shutil.which(name):
            return [p.format(f=path) for p in tpl]
    return None


async def play(audio_bytes: bytes) -> None:
    """Bloquea hasta que termina de sonar (así el loop de sleep respeta el ritmo natural del habla)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        path = f.name
    cmd = _cmd(path)
    if not cmd:
        Path(path).unlink(missing_ok=True)
        raise AudioError("No encontré un reproductor de audio instalado (paplay, ffplay, mpv o aplay)")
    try:
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        await proc.wait()
    finally:
        Path(path).unlink(missing_ok=True)
