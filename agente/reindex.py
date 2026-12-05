"""Reconstruye el índice vectorial desde el vault (fuente de verdad). Sirve al cambiar de embeddings.

Recorre episodes/docs/lore/thoughts; de los episodios indexa solo lo que dijo el usuario (igual que en vivo).
"""
from __future__ import annotations

import re
from typing import Callable

from . import lore_docs
from .memory.vault import Vault
from .memory.vector import VectorMemory

_FRONT = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.S)


def parse_note(raw: str) -> tuple[dict, str]:
    m = _FRONT.match(raw)
    if not m:
        return {}, raw.strip()
    meta = dict(l.split(": ", 1) for l in m.group(1).splitlines() if ": " in l)
    return meta, m.group(2).strip()


def user_line(body: str) -> tuple[str, str]:
    """'**Ana:** hola\\n\\n**Blackrose:** ...' -> ('Ana', 'hola')."""
    m = re.match(r"\*\*(.+?):\*\*\s*(.*?)(?:\n\n\*\*|\Z)", body, re.S)
    return (m.group(1), m.group(2).strip()) if m else ("", body)


def build_items(vault: Vault) -> list[dict]:
    items = []
    for folder, typ in (("episodes", "episode"), ("docs", "doc"), ("lore", "lore"), ("thoughts", "thought")):
        for rel in vault.list(folder):
            if rel.startswith(lore_docs.LIBRARY_DIR + "/"):
                continue  # la biblioteca importada se reindexa aparte, con sus tipos (lore/script)
            meta, body = parse_note(vault.read(rel) or "")
            uid = meta.get("user_id") or None
            if typ == "episode":
                name, text = user_line(body)
                if not uid or "(espontáneo)" in body[:20] or len(text) <= 15:
                    continue
                body = f"{name} dijo: {text}"
            elif typ == "thought" and meta.get("stage") == "think":
                continue  # trazas de "pensar": no son memoria
            if body:
                items.append({"text": body, "type": typ, "user_id": uid if typ in ("episode",) else None,
                              "vault_path": rel, "source": meta.get("source", "")})
    lib = vault.root / lore_docs.LIBRARY_DIR
    if lib.is_dir():
        items += lore_docs.build_items(lib, include=tuple(lore_docs.load_manifest(lib)["opt_in"]))[0]  # ya copiado: se clasifica igual por ruta
    return items


async def reindex(memory: VectorMemory, vault: Vault, progress: Callable | None = None) -> int:
    return await memory.add_many(build_items(vault), progress=progress)
