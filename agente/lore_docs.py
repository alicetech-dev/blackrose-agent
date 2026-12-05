"""Carpeta de lore del operador -> canon (type 'lore') y guiones de estilo (type 'script').

Se importa SOLO lo curado: una carpeta de lore suele mezclar versiones de prompts, respuestas sueltas de modelos,
diálogos de baja calidad y archivos ajenos. La lista explícita vive en `manifest.json` dentro de la carpeta:

    {"canon": ["world.md", "notes/places.md"], "scripts": ["style/monologue_01.txt"],
     "phrases": ["style/phrases.txt"], "opt_in": {"big": ["dump/everything.txt"]}}

Quedan fuera siempre: los archivos cuyo nombre coincide con LORE_EXCLUDE_PATTERN (material de personas reales) y todo lo
que contenga términos de menores (filtrado a nivel de FRAGMENTO, así una línea mala no arrastra el documento entero).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import phrasebook
from .memory.vector import chunk_text

LIBRARY_DIR = "lore/library"
MANIFEST = "manifest.json"
_EXCLUDE = os.getenv("LORE_EXCLUDE_PATTERN", "").strip()
REAL_PERSON = re.compile(_EXCLUDE, re.I) if _EXCLUDE else None


def load_manifest(root: Path) -> dict:
    """La lista curada de la carpeta (vacía si no hay manifest)."""
    try:
        data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    return {"canon": set(data.get("canon", [])), "scripts": set(data.get("scripts", [])),
            "phrases": tuple(data.get("phrases", [])),
            "opt_in": {k: set(v) for k, v in (data.get("opt_in") or {}).items()}}


def classify(rel: str, manifest: dict, include: tuple[str, ...] = ()) -> str | None:
    rel = rel.replace("\\", "/")
    if REAL_PERSON and REAL_PERSON.search(Path(rel).name):
        return None  # material de una persona real: nunca
    if rel in manifest["canon"] or any(rel in manifest["opt_in"].get(k, ()) for k in include):
        return "lore"
    if rel in manifest["scripts"]:
        return "script"
    return None


def read_clean(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").lstrip("﻿")


def build_items(root: Path, include: tuple[str, ...] = (), base: str = LIBRARY_DIR) -> tuple[list[dict], dict]:
    """(items por fragmento, estadísticas). Cada fragmento con términos de menores se descarta."""
    items, stats = [], {"files": 0, "chunks": 0, "dropped": 0, "by_type": {}}
    manifest = load_manifest(root)
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(f.relative_to(root))
        typ = classify(rel, manifest, include)
        if not typ:
            continue
        stats["files"] += 1
        for c in chunk_text(read_clean(f)):
            if phrasebook.BLOCK.search(c) or len(c) < 40:
                stats["dropped"] += 1 if phrasebook.BLOCK.search(c) else 0
                continue
            items.append({"text": c, "type": typ, "user_id": None, "vault_path": f"{base}/{rel}",
                          "source": f"lore_docs:{rel}", "salience": 0.8 if typ == "lore" else 0.5, "meta": {"imported": True}})
            stats["chunks"] += 1
            stats["by_type"][typ] = stats["by_type"].get(typ, 0) + 1
    return items, stats


def extract_phrases(root: Path) -> list[str]:
    """Frases de estilo de tus listas (viñetas o entre comillas). Sin términos de menores."""
    out = []
    for rel in load_manifest(root)["phrases"]:
        f = root / rel
        if not f.exists():
            continue
        for line in read_clean(f).splitlines():
            m = re.match(r"^\s*(?:[–\-•*]|\d+[.)])\s+(.*\S)\s*$", line) or re.match(r'^\s*["“](.+?)["”]\s*$', line)
            if not m:
                continue
            s = m.group(1).replace("’", "'").strip("*_ ")
            if 12 <= len(s) <= 220 and "{" not in s and not phrasebook.BLOCK.search(s):
                out.append(s)
    return list(dict.fromkeys(out))
