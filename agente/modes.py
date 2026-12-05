"""Modos de un pack de persona (módulos .md que se anexan al system solo mientras están activos)."""
from __future__ import annotations

import re
from pathlib import Path

from .config import ROOT

HINTS = {
    "recall": "tell a specific memory or story from your own past",
    "lecture": "give a class or lesson about a topic",
    "monologue": "talk continuously about a topic",
    "therapy": "genuine emotional support: they're going through something hard, want to talk it "
              "through or feel better for real — ONLY if they ask for that kind of support or clearly "
              "needs it, not for casual sadness that passes in one message",
}
MAX_TOKENS = {"recall": 600, "lecture": 600, "monologue": 600, "therapy": 500}
NO_THINK_NOTE = {"monologue"}  # modos de flujo continuo: sin nota interna (ahorra una llamada)
_EXIT = re.compile(r"\b(pop|stop|wake up|wake)\b", re.I)


def _dir(pack: str, root: Path) -> Path:
    return root / "prompts" / "modes" / pack


def available(pack: str, root: Path = ROOT) -> list[str]:
    return [m for m in HINTS if (_dir(pack, root) / f"{m}.md").exists()]


def block(pack: str, mode: str, root: Path = ROOT) -> str:
    f = _dir(pack, root) / f"{mode}.md"
    return f.read_text(encoding="utf-8").strip() if f.exists() else ""


def is_exit(text: str) -> bool:
    """Mensaje corto con pop/stop/wake up: corta cualquier escena al instante."""
    return len(text.split()) <= 6 and bool(_EXIT.search(text))
