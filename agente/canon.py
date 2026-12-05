"""Canon del pack (prompts/lore/<pack>/*.md) -> memoria compartida de tipo 'lore' (RAG). Idempotente."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import ROOT
from .memory.vector import VectorMemory


async def ingest(memory: VectorMemory, pack: str, data_dir: Path, root: Path = ROOT) -> int:
    d = root / "prompts" / "lore" / pack
    files = sorted(d.glob("*.md")) if d.is_dir() else []
    if not files:
        return 0
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    h.update(f"{memory.cfg.embed_backend}|{memory.cfg.embed_model}|{memory.cfg.collection}".encode())
    stamp = data_dir / "state" / f"canon_{pack}.json"
    if stamp.exists() and json.loads(stamp.read_text()).get("hash") == h.hexdigest():
        return 0
    n = 0
    for f in files:
        n += await memory.add(f.read_text(encoding="utf-8"), type="lore", source=f"canon:{f.name}", salience=0.9)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps({"hash": h.hexdigest(), "chunks": n}))
    return n
