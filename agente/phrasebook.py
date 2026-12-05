"""Frases de estilo aportadas por el operador (data/phrasebook.<pack>.txt, una por línea).

El código no trae ninguna: se escriben a mano o salen de tu carpeta de lore (migrate/import_lore_folder.py).
Se muestrean unas pocas por turno como muestras de tono (few-shot), nunca todas.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

BLOCK = re.compile(r"little girl|school ?girl|underage|\bteen(s|age|ager|agers)?\b|pre-?teen|\btweens?\b|\bminors?\b|child|\bkids?\b"
                   r"|years? old|\bage[ds]? (of )?\d{1,2}\b|\b(thirteen|fourteen|fifteen|sixteen|seventeen)\b(?=[ -]*(years?|yo|y/o))"
                   r"|jailbait|lolita|\bloli|shota", re.I)


def path(data_dir: Path, pack: str) -> Path:
    return data_dir / f"phrasebook.{pack}.txt"


def load(data_dir: Path, pack: str) -> list[str]:
    f = path(data_dir, pack)
    if not f.exists():
        return []
    return [l.strip() for l in f.read_text(encoding="utf-8").splitlines()
            if l.strip() and not BLOCK.search(l)]


def sample(lines: list[str], n: int = 3, rng: random.Random | None = None) -> list[str]:
    return (rng or random).sample(lines, min(n, len(lines))) if lines else []
