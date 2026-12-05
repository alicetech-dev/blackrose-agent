"""Cliente de xtts-voice-service. Por defecto habla directo con el servicio (puerto 8020, ver
~/xtts-voice-service). El orquestador de BlackRose puede apagarlo por inactividad: se espera sin
timeout de lectura, igual que hace ImageGen con ComfyUI.
"""
from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:  # sin importar config en ejecución: el director de los avatares usa este cliente sin el .env
    from .config import Config


class TTSError(RuntimeError):
    pass


# Lo único que llega al sintetizador: letras y números (de cualquier idioma), espacios, la puntuación que SÍ se
# pronuncia como entonación o pausa, y el apóstrofo dentro de una palabra (don't, I'm). Todo lo demás —markdown,
# comillas, guiones, paréntesis, emoji, símbolos sueltos— XTTS lo convierte en ruidos, así que se quita o se
# reemplaza por una pausa o por su palabra.
_PUNT = ",.!?"
_PERMITIDO = set(" " + _PUNT + "¿¡'")
_PALABRAS = {
    "es": {"%": " por ciento", "&": " y ", "+": " más ", "=": " igual ", "@": " arroba ", "$": "dólares", "€": "euros",
           "£": "libras", "°": " grados"},
    "en": {"%": " percent", "&": " and ", "+": " plus ", "=": " equals ", "@": " at ", "$": "dollars", "€": "euros",
           "£": "pounds", "°": " degrees"},
}
_URL = re.compile(r"(https?://|www\.)\S+", re.I)
_LETRA = r"[^\W\d_]"
_FUERZA = "?!.,"  # de una seguidilla de signos ("?!", "...,", "!!!") queda el más fuerte


def _un_signo(m: re.Match) -> str:
    return next(c for c in _FUERZA if c in m.group(0))


def clean_for_speech(text: str, lang: str = "") -> str:
    """Texto pronunciable para el TTS (solo para la copia que se sintetiza: lo que se ve en pantalla queda como
    estaba). `lang` (es/en) elige cómo se dicen %, &, +, $… Es idempotente."""
    pal = _PALABRAS["es" if (lang or "").lower().startswith("es") else "en"]
    t = _URL.sub(" ", unicodedata.normalize("NFC", text or ""))
    t = re.sub(r"[’‘`´ʼ]", "'", t)
    t = re.sub(r"([$€£])\s?(\d[\d.,]*\d|\d)", lambda m: f"{m.group(2)} {pal[m.group(1)]}", t)  # $5 -> 5 dólares
    t = re.sub(r"(?<!\w)@(?=\w)", "", t)  # @nombre -> nombre
    t = re.sub(r"[%&+=@°]", lambda m: pal[m.group(0)], t)
    # puntos suspensivos: fin de frase si sigue mayúscula o nada; si no, una pausa
    t = re.sub(r"\s*(?:\.{2,}|…)\s*(?=$|[A-ZÁÉÍÓÚÑ¿¡])", ". ", t)
    t = re.sub(r"\s*(?:\.{2,}|…)\s*", ", ", t)
    t = re.sub(r"(?<=\d):(?=\d)", " ", t)  # 10:30
    t = re.sub(r"[:;]", ", ", t)
    t = re.sub(r"(?<=\w)[-‐‑](?=\w)", " ", t)  # palabra-compuesta
    t = re.sub(r"[-–—―‐‑‒−]+", ", ", t)  # rayas de diálogo, guiones sueltos, viñetas
    t = re.sub(r"[()\[\]{}<>«»]", ", ", t)  # lo de adentro se dice, como un inciso
    t = re.sub(rf"(?<={_LETRA})'(?={_LETRA})", "\x00", t).replace("'", " ").replace("\x00", "'")
    t = "".join(c if c.isalnum() or c in _PERMITIDO or unicodedata.category(c)[0] == "M" else " " for c in t)
    t = re.sub(rf"({_LETRA})\1{{2,}}", lambda m: m.group(0)[:2], t, flags=re.I)  # "sooooo", "mmmmm": XTTS se traba en letras repetidas
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r"[,.!?](?:\s*[,.!?])+", _un_signo, t)
    t = re.sub(r"([¿¡])\1+", r"\1", t)
    t = re.sub(r"[¿¡]+(?=\s*(?:[,.!?]|$))", "", t)  # quedó abriendo nada
    t = re.sub(rf"([,!?])(?={_LETRA}|[¿¡])", r"\1 ", t)
    t = re.sub(r"([¿¡])\s+", r"\1", t)
    return re.sub(r"\s+", " ", t).strip(" ,").lstrip(".!? ")


class TTS:
    def __init__(self, cfg: Config, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg, self._transport = cfg, transport

    def available(self) -> bool:
        return self.cfg.tts_enabled

    async def synthesize(self, text: str, *, language: str | None = None, voice: str | None = None,
                         speaker: str | None = None, options: dict | None = None) -> bytes:
        """voice: wav de referencia por personaje en voices/ del servicio; speaker: voz de estudio de XTTS.
        Sin ninguno, la voz fija del servicio (como siempre)."""
        text = clean_for_speech(text, language or self.cfg.tts_language)[:500]
        if not text:
            raise TTSError("Nada que decir")
        # Timeout de lectura generoso (no None): el orquestador puede tardar en levantar XTTS
        # (cold-start de docker + turnarse con comfy/llama) antes de sintetizar, pero sin límite
        # un cuelgue real del contenedor (crash a mitad de arranque, reinicio) deja el canal de
        # Discord trabado para siempre sin ningún error visible — mejor fallar tarde que nunca.
        timeout = httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=None)
        async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as c:
            try:
                body = {"text": text, "language": language or self.cfg.tts_language}
                if voice:
                    body["voice"] = voice
                if speaker:
                    body["speaker"] = speaker
                body.update({k: v for k, v in (options or {}).items() if v is not None})  # temperature, speed
                r = await c.post(self.cfg.tts_url, json=body)
            except httpx.ConnectError as e:
                raise TTSError(f"No conecto al TTS en {self.cfg.tts_url}") from e
            except httpx.TimeoutException as e:
                raise TTSError("Timeout esperando al TTS (arranque en frío o GPU ocupada)") from e
            if r.status_code != 200:
                raise TTSError(f"TTS rechazó el pedido ({r.status_code}): {r.text[:200]}")
            return r.content
