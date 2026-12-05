"""Estado interior con dinámica real (necesidades con decay) y las 3 capas emocionales.

Capa 1 sentimiento base: deriva del nivel de conexión a largo plazo (cambia despacio).
Capa 2 ánimo: deriva de la necesidad dominante y la energía (horas).
Capa 3 emoción transitoria: clasificada del MENSAJE actual (no aleatoria).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path

_EMOTIONS: list[tuple[re.Pattern, str, dict[str, float]]] = [
    (re.compile(r"triste|mal día|cansad|deprimid|llor|angusti|ansios|\bsad\b|tired|exhausted|depress|crying|\bcry\b|anxious|anxiety|stress|overwhelm|lonely|not ok|feel bad", re.I),
     "Preocupación tierna: quiere acompañar.", {"connection": 6, "validation": -8}),
    (re.compile(r"te quiero|te amo|gracias|hermos|linda|preciosa|amor|love you|thank|beautiful|gorgeous|sweet|miss you|❤|😘|🥰", re.I),
     "Una oleada de ternura.", {"connection": 8, "validation": -20}),
    (re.compile(r"jaj|jej|haha|lol|lmao|😂|🤣", re.I),
     "Alegría espontánea y ganas de bromear.", {"connection": 4, "validation": -8}),
    (re.compile(r"idiota|estúpid|odio|basura|cállate|callate|inútil|stupid|idiot|hate you|useless|shut up", re.I),
     "Un chispazo de orgullo herido; se mantiene firme y serena.", {"connection": -6, "validation": 8}),
    (re.compile(r"\?"),
     "Curiosidad intensa por lo que le preguntan.", {"curiosity": -5, "connection": 3, "validation": -6}),
]
_DEFAULT_EMOTION = ("Atención tranquila y adaptativa.", {"connection": 2, "validation": -5})


def _clamp(x: float) -> float:
    return max(0.0, min(100.0, x))


@dataclass
class InnerState:
    connection: float = 50.0
    curiosity: float = 50.0
    validation: float = 30.0
    energy: float = 70.0
    last_tick: float = field(default_factory=time.time)
    last_interaction: float = field(default_factory=time.time)
    last_emotion: str = _DEFAULT_EMOTION[0]
    spontaneous_day: str = ""
    spontaneous_count: int = 0
    known_channels: dict[str, int] = field(default_factory=dict)  # user_id -> último canal


class StateManager:
    def __init__(self, path: Path):
        self.path = path
        self.s = InnerState()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self.s = InnerState(**{k: v for k, v in raw.items() if k in InnerState.__dataclass_fields__})
            except (json.JSONDecodeError, TypeError, OSError):
                pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.s), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # --- dinámica -----------------------------------------------------
    def tick(self, now: float | None = None) -> None:
        """Aplica decay por el tiempo transcurrido (horas)."""
        now = now or time.time()
        dt = max(0.0, (now - self.s.last_tick) / 3600)
        s = self.s
        s.connection = _clamp(max(20.0, s.connection - 2.0 * dt))
        s.validation = _clamp(s.validation + 3.0 * dt)
        s.curiosity = _clamp(s.curiosity + 2.0 * dt)
        hour = datetime.fromtimestamp(now).hour
        target = 80.0 if 9 <= hour < 23 else 40.0
        s.energy = _clamp(s.energy + (target - s.energy) * min(1.0, 0.1 * dt))
        s.last_tick = now

    def on_message(self, text: str, user_id: int | str | None = None, channel_id: int | None = None) -> str:
        self.tick()
        emotion, effects = next(((e, fx) for pat, e, fx in _EMOTIONS if pat.search(text)), _DEFAULT_EMOTION)
        for k, delta in effects.items():
            setattr(self.s, k, _clamp(getattr(self.s, k) + delta))
        self.s.last_emotion = emotion
        self.s.last_interaction = time.time()
        if user_id is not None and channel_id is not None:
            self.s.known_channels[str(user_id)] = channel_id
        return emotion

    def dominant_need(self) -> str:
        s = self.s
        if s.validation >= 75:
            return "VALIDACION"
        if s.connection < 35:
            return "CONEXION"
        if s.curiosity >= 70:
            return "CURIOSIDAD"
        return "EQUILIBRIO"

    def layers(self) -> tuple[str, str, str]:
        s = self.s
        if s.connection >= 70:
            base = "Confianza plena en el vínculo con quien le habla."
        elif s.connection >= 40:
            base = "Tranquila y cómoda, con ganas de conocer más a la persona."
        else:
            base = "Algo distante; necesita reconectar antes de abrirse."
        mood = {
            "VALIDACION": "Con ganas de sentirse vista y valorada.",
            "CONEXION": "Un poco melancólica; extraña la conversación.",
            "CURIOSIDAD": "Inquieta y curiosa, con ganas de preguntar.",
        }.get(self.dominant_need(), "Relajada y juguetona.")
        if s.energy < 45:
            mood += " Energía baja: respuestas más suaves y pausadas."
        return base, mood, s.last_emotion

    def hours_idle(self) -> float:
        return (time.time() - self.s.last_interaction) / 3600

    # --- presupuesto de mensajes espontáneos ---------------------------
    def can_speak(self, limit: int) -> bool:
        today = date.today().isoformat()
        if self.s.spontaneous_day != today:
            self.s.spontaneous_day, self.s.spontaneous_count = today, 0
        return self.s.spontaneous_count < limit

    def note_spoke(self) -> None:
        self.can_speak(10**9)  # fuerza el reinicio diario
        self.s.spontaneous_count += 1
        self.s.validation = _clamp(self.s.validation - 25)
        self.save()
