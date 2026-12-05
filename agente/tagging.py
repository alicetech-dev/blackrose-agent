"""Categorización automática de notas de la bóveda por tema (frontmatter `tags`), sin costo de LLM:
heurística por palabras clave sobre su canon. Así la bóveda se puede filtrar/agrupar por tema en
Obsidian (tags, vista gráfica) sin depender de que el modelo se autoetiquete en cada turno.
"""
from __future__ import annotations

import re

# tag -> patrón de palabras clave (el contenido mezcla inglés y español)
_TAXONOMY: dict[str, re.Pattern] = {
    "mundo": re.compile(r"\bworld|mundo|canon|\blore\b|ciudad|\bcity\b", re.I),
    "amistad": re.compile(r"\bfriend|amig[ao]|co-?host|compa[nñ]er", re.I),
    "juegos": re.compile(r"\bgame|juego|jugar|\bplay(?:ing)?\b|stream", re.I),
    "tecnologia": re.compile(r"\bai\b|\bia\b|robot|linux|c[oó]digo|\bcode\b|program", re.I),
    "suenos": re.compile(r"\bdream|sue[nñ]o", re.I),
    "vida_diaria": re.compile(r"\bdaily life|d[ií]a a d[ií]a|cafeter[ií]a|\bcaf[eé]\b|\bpark\b|parque", re.I),
    "rpg": re.compile(r"\brpg\b|nivel \d|\blevel \d|\bexp\b", re.I),
    "memoria_usuario": re.compile(r"\brecuerd|remember|\bprofile\b|\bperfil\b", re.I),
    "investigacion": re.compile(r"\bresearch|investigaci[oó]n|fuente|\bsource\b", re.I),
    "autoconocimiento": re.compile(r"\breflect|reflexi[oó]n|\blearning\b|aprend|self[- ]?reflection", re.I),
    "voz_audio": re.compile(r"\btts\b|\bvoz\b|\bvoice\b|\baudio\b", re.I),
    "malestar": re.compile(r"\bdistress|malestar|anxious|\btriste\b|\bsad\b", re.I),
}
# tipo de nota -> tag adicional (agrupa por función incluso cuando el texto no da pistas claras)
_TYPE_TAG = {"dream": "suenos", "monologue": "vida_diaria", "lore": "mundo",
             "learning": "autoconocimiento", "doc": "investigacion"}
DEFAULT_TAG = "charla"
MAX_TAGS = 5


def tags_for(text: str, note_type: str = "") -> list[str]:
    hits = [tag for tag, pat in _TAXONOMY.items() if pat.search(text)]
    extra = _TYPE_TAG.get(note_type, "")
    if extra and extra not in hits:
        hits.insert(0, extra)
    return hits[:MAX_TAGS] or [DEFAULT_TAG]
