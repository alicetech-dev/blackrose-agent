"""Lore rotativo del pack de persona (outfit, escenario, afirmación...). Estable durante el día (semilla = fecha)."""
from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path

from .config import ROOT

KEYS = ("outfit", "footwear", "scenario", "affirmation", "concept", "trophy", "aesthetic", "ambient")
# En charla normal solo lo físico (outfit, zapatos, trofeo): poco riesgo de citarse textual. El resto son líneas ya
# escritas (eslóganes del mundo): un 4B tiende a repetirlas casi literal si están en cada turno, así que se
# reservan para modos narrativos (recall/lecture/monologue) donde encajan como contenido, no como flavor.
CHAT_KEYS = ("outfit", "footwear", "trophy")
NARRATIVE_KEYS = ("outfit", "footwear", "scenario", "affirmation", "concept")


def load(pack: str, root: Path = ROOT) -> dict[str, list[str]]:
    f = root / "prompts" / f"lore.{pack}.json"
    if not f.exists():
        return {}
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {k: [str(x) for x in data.get(k, []) if x] for k in KEYS if data.get(k)}


def daily(lore: dict[str, list[str]], day: date | None = None, salt: str = "") -> dict[str, str]:
    """salt: distingue a cada doll (mismo día, outfit distinto). Vacío = la semilla de siempre (solo la fecha)."""
    rng = random.Random((day or date.today()).isoformat() + salt)
    return {k: rng.choice(v) for k, v in lore.items()}


def render(picks: dict[str, str], mode: str = "chat") -> str:
    if not picks:
        return ""
    label = {"outfit": "Outfit", "footwear": "Shoes", "scenario": "Where your head is at", "affirmation": "Affirmation of the day",
             "concept": "Lesson of the day", "trophy": "Trophy you're earning", "aesthetic": "Aesthetic", "ambient": "Scene"}
    if mode in ("recall", "lecture", "monologue"):
        keys = [k for k in NARRATIVE_KEYS if k in picks]
        note = ""
    else:
        keys = [k for k in CHAT_KEYS if k in picks]
        note = " (background flavor only: never quote these lines verbatim)"
    return "Today" + note + ":\n" + "\n".join(f"- {label[k]}: {picks[k]}" for k in keys) + "\n"
