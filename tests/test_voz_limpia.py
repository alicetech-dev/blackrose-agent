"""clean_for_speech: al TTS solo le llega texto pronunciable (los símbolos sueltos se oyen como ruidos)."""
import re

import pytest

from agente.tts import clean_for_speech as limpiar

# letras/números de cualquier idioma, espacio, la puntuación que se entona y el apóstrofo DENTRO de una palabra
SOLO_PRONUNCIABLE = re.compile(r"(?:[^\W_]|[ ,.!?¿¡]|(?<=[^\W\d_])'(?=[^\W\d_]))*")

CASOS = [
    ('*sonríe* "Hola"... ¿qué tal? — dijo **ella** (riendo) :)', "es", "sonríe Hola. ¿qué tal? dijo ella, riendo"),
    ("Mmm... no sé. Tal vez --- o no___", "es", "Mm, no sé. Tal vez, o no"),
    ("I'm 'fine', don’t worry… it's 100% ok & safe!!!", "en", "I'm fine, don't worry, it's 100 percent ok and safe!"),
    ("¡¡¡Wow!!! ¿¿En serio??  ,, bueno...", "es", "¡Wow! ¿En serio? bueno."),
    ("- primero\n- segundo: el kernel 6.12 (LTS) cuesta $5 y sale a las 10:30", "es",
     "primero, segundo, el kernel 6.12, LTS, cuesta 5 dólares y sale a las 10 30"),
    ("Mirá https://example.com/x?y=1 y el archivo `foo_bar.py` -> C++ > Rust 😼✨ ~nya~", "es",
     "Mirá y el archivo foo bar.py, C más más, Rust nya"),
    ("sooooo goooood... hmmmmm, jajajaja", "en", "soo good, hmm, jajajaja"),
    ("«Arch», 'btw'; self-hosted / open-source | 24/7 #linux @ana", "es", "Arch, btw, self hosted open source 24 7 linux ana"),
    ("3.5 GB, 1,000 fps y v2.0.", "es", "3.5 GB, 1,000 fps y v2.0."),
    ("Oh, hi! How's your day?", "en", "Oh, hi! How's your day?"),
    ('""" *** --- ___ ... \'\'\' ', "es", ""),
    ("¿", "es", ""),
    ("", "es", ""),
]


@pytest.mark.parametrize("texto,lang,esperado", CASOS)
def test_solo_texto_pronunciable(texto, lang, esperado):
    r = limpiar(texto, lang)
    assert r == esperado
    assert SOLO_PRONUNCIABLE.fullmatch(r), r
    assert limpiar(r, lang) == r  # idempotente: el cliente TTS la vuelve a pasar
