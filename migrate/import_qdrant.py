"""Recupera un cerebro vectorial antiguo (Qdrant embebido en carpeta o servidor) hacia agent_memory.

Los vectores viejos NO sirven (otro modelo de embeddings): se lee el TEXTO de cada punto y se re-embebe con el embedder actual.
El origen no se modifica: una carpeta se copia a un temporal antes de abrirla.

Uso:
  python migrate/import_qdrant.py ~/morpheus/morpheus_vectordb                       # dry-run: solo cuenta
  python migrate/import_qdrant.py ~/morpheus/morpheus_vectordb --apply --user-id 123 # importa
  python migrate/import_qdrant.py http://127.0.0.1:6333 --collection my_memory --apply --user-id 123

Mapeo por payload.source: chat_conversation* -> episode del --user-id (si no se da, se omite) ·
autonomous_research_on_* -> thought privado (solo con --include-autonomous) · el resto (libros/documentos) -> doc compartido.
Reanudable: los ids son deterministas y lo ya indexado se salta.
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qdrant_client import QdrantClient  # noqa: E402

from agente import config  # noqa: E402
from agente.memory.embed import Embedder  # noqa: E402
from agente.memory.vector import VectorMemory  # noqa: E402


def classify(payload: dict, user_id: int | None, include_autonomous: bool) -> dict | None:
    text = (payload.get("text") or payload.get("content") or "").strip()
    if len(text) < 20:
        return None
    src = str(payload.get("source") or "")
    meta = {k: payload[k] for k in ("chapter", "page_number", "section") if payload.get(k) not in (None, "", 0)}
    ts = payload.get("timestamp") or payload.get("ts")
    base = {"text": text, "source": src, "meta": {"imported": True, **meta}, **({"ts": ts} if isinstance(ts, (int, float)) else {})}
    if src.startswith("chat_conversation") or payload.get("type") == "chat":
        return {**base, "type": "episode", "user_id": user_id, "salience": 0.6} if user_id else None
    if src.startswith("autonomous_research_on_") or payload.get("type") in ("autonomous_thought", "reflection", "deep_reflection"):
        return {**base, "type": "thought", "user_id": None, "salience": 0.4} if include_autonomous else None
    label = src + (f" · p.{meta['page_number']}" if "page_number" in meta else "")
    return {**base, "type": "doc", "user_id": None, "salience": 0.5, "source": label}


def open_source(src: str) -> tuple[QdrantClient, Path | None]:
    if src.startswith("http"):
        return QdrantClient(url=src, timeout=30, check_compatibility=False), None
    tmp = Path(tempfile.mkdtemp(prefix="qdrant_copy_"))
    shutil.copytree(src, tmp / "q", ignore=shutil.ignore_patterns(".lock"))
    return QdrantClient(path=str(tmp / "q")), tmp


def scroll_all(c: QdrantClient, name: str):
    offset = None
    while True:
        pts, offset = c.scroll(name, limit=256, offset=offset, with_payload=True, with_vectors=False)
        yield from pts
        if offset is None:
            return


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--collection")
    ap.add_argument("--user-id", type=int)
    ap.add_argument("--include-autonomous", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    client, tmp = open_source(a.src)
    try:
        names = [a.collection] if a.collection else [c.name for c in client.get_collections().collections]
        items, skipped = [], 0
        for name in names:
            total = client.get_collection(name).points_count
            n0 = len(items)
            for p in scroll_all(client, name):
                it = classify(p.payload or {}, a.user_id, a.include_autonomous)
                if it:
                    it["meta"]["orig_collection"] = name
                    items.append(it)
                else:
                    skipped += 1
            print(f"colección {name}: {total} puntos -> {len(items) - n0} importables")
        by_type: dict = {}
        for it in items:
            by_type[it["type"]] = by_type.get(it["type"], 0) + 1
        print(f"resumen: {by_type} · omitidos {skipped}")
        if not a.apply:
            print("Dry-run: añade --apply para re-embeber e importar.")
            return
        cfg = config.load()
        mem = VectorMemory(cfg, Embedder(cfg))
        await mem.init()
        t0 = time.time()

        def progress(i: int, t: int, new: int) -> None:
            rate = i / max(1e-6, time.time() - t0)
            print(f"\r  {i}/{t} fragmentos · {new} nuevos · {rate:.0f}/s · faltan ~{(t - i) / max(rate, 1e-6) / 60:.1f} min", end="", flush=True)

        new = await mem.add_many(items, progress=progress)
        print(f"\nImportados {new} fragmentos nuevos. Memoria total: {await mem.count()} (colección {cfg.collection}, {mem.embedder.dim}-d)")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
