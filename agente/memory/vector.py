"""Índice vectorial (Qdrant) reconstruible a partir del vault.

Búsqueda híbrida: similitud semántica + solapamiento de keywords + recencia + salience.
Aislamiento por usuario: cada usuario ve lo suyo + tipos compartidos (docs y aprendizajes).
Resiliencia: si no hay servidor Qdrant, usa el modo embebido en disco (data/qdrant_local).
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from ..config import Config
from .embed import Embedder

log = logging.getLogger("agente.vector")
SHARED_TYPES = ["doc", "learning", "lore", "therapy_ref", "academy_lore"]
_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
_STOP = set("""para pero como esto esta este esos esas cuando donde porque también entre sobre desde hasta
muy más menos tengo tiene quiero puedo pueden with that this have from what your about there their which""".split())


def chunk_text(text: str, size: int = 900, overlap: int = 100) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if c]


def extract_keywords(text: str, n: int = 8) -> list[str]:
    words = [w for w in re.findall(r"\w{4,}", text.lower(), re.U) if w not in _STOP]
    return [w for w, _ in Counter(words).most_common(n)]


@dataclass
class Hit:
    text: str
    type: str
    score: float
    ts: float
    user_id: str = ""
    sim: float = 0.0  # similitud coseno cruda (sin recencia ni keywords)
    vault_path: str = ""


class VectorMemory:
    def __init__(self, cfg: Config, embedder: Embedder, client: QdrantClient | None = None):
        self.cfg, self.embedder, self.client = cfg, embedder, client
        self.mode = "injected" if client else ""

    async def init(self) -> None:
        await self.embedder.init()
        if self.client is None:
            self.client, self.mode = await asyncio.to_thread(self._connect)
        await asyncio.to_thread(self._ensure_collection)
        log.info("Memoria vectorial: %s, colección %s (%d-d)", self.mode, self.cfg.collection, self.embedder.dim)

    def _connect(self) -> tuple[QdrantClient, str]:
        try:
            c = QdrantClient(url=self.cfg.qdrant_url, timeout=5, check_compatibility=False)
            c.get_collections()
            return c, "servidor"
        except Exception as e:  # noqa: BLE001
            log.warning("Qdrant no disponible (%s): uso modo embebido en disco", type(e).__name__)
            path = self.cfg.data_dir / "qdrant_local"
            path.mkdir(parents=True, exist_ok=True)
            return QdrantClient(path=str(path)), "embebido"

    def _ensure_collection(self) -> None:
        name = self.cfg.collection
        if self.client.collection_exists(name):
            size = self.client.get_collection(name).config.params.vectors.size
            if size != self.embedder.dim:
                raise RuntimeError(
                    f"La colección '{name}' tiene {size}-d y el embedder da {self.embedder.dim}-d. "
                    "Usa otra QDRANT_COLLECTION o re-indexa desde el vault.")
            return
        self.client.create_collection(
            name, vectors_config=qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE))

    async def add(self, text: str, *, type: str, user_id: int | str | None = None,
                  vault_path: str = "", salience: float = 0.5, source: str = "") -> int:
        chunks = chunk_text(text)
        await self.add_many([{"text": text, "type": type, "user_id": user_id, "vault_path": vault_path,
                              "salience": salience, "source": source}])
        return len(chunks)

    async def add_many(self, items: list[dict], batch: int = 64, progress=None) -> int:
        """items: {text, type, user_id?, vault_path?, salience?, source?, ts?, meta?}.

        Trocea, SALTA lo ya indexado (id determinista) y embebe por lotes: reanudable e idempotente.
        Devuelve el número de puntos NUEVOS."""
        rows = []
        for it in items:
            uid = str(it["user_id"]) if it.get("user_id") is not None else ""
            for c in chunk_text(it["text"]):
                rows.append((str(uuid.uuid5(_NS, f"{uid}|{it['type']}|{c}")), c, uid, it))
        new = 0
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            have = {str(p.id) for p in await asyncio.to_thread(
                self.client.retrieve, self.cfg.collection, ids=[r[0] for r in part],
                with_payload=False, with_vectors=False)}
            todo = [r for r in part if r[0] not in have]
            if todo:
                vectors = await self.embedder.embed([r[1] for r in todo])
                now = time.time()
                points = [
                    qm.PointStruct(
                        id=pid, vector=v,
                        payload={"text": c, "type": it["type"], "user_id": uid, "ts": it.get("ts", now),
                                 "salience": it.get("salience", 0.5), "keywords": extract_keywords(c),
                                 "vault_path": it.get("vault_path", ""), "source": it.get("source", ""),
                                 **(it.get("meta") or {})})
                    for (pid, c, uid, it), v in zip(todo, vectors)]
                await asyncio.to_thread(self.client.upsert, self.cfg.collection, points)
                new += len(points)
            if progress:
                progress(min(i + batch, len(rows)), len(rows), new)
        return new

    def _filter(self, user_id, types: list[str] | None = None) -> qm.Filter | None:
        """user_id puede ser un id, una lista de owners (p. ej. [uid, 'operator']) o None (sin filtro de dueño)."""
        must = [qm.FieldCondition(key="type", match=qm.MatchAny(any=types))] if types else None
        should = None
        if user_id is not None:
            owners = [str(u) for u in user_id] if isinstance(user_id, (list, tuple, set)) else [str(user_id)]
            should = [qm.FieldCondition(key="user_id", match=qm.MatchAny(any=owners)),
                      qm.FieldCondition(key="type", match=qm.MatchAny(any=SHARED_TYPES))]
        return qm.Filter(must=must, should=should) if (must or should) else None

    async def search(self, query: str, user_id: int | str | None, limit: int = 5,
                     types: list[str] | None = None) -> list[Hit]:
        if not query.strip():
            return []
        vec = (await self.embedder.embed([query]))[0]
        res = await asyncio.to_thread(
            lambda: self.client.query_points(
                self.cfg.collection, query=vec, query_filter=self._filter(user_id, types),
                limit=limit * 4, with_payload=True).points)
        qkw, now, hits = set(extract_keywords(query)), time.time(), []
        for p in res:
            pl = p.payload or {}
            kw = set(pl.get("keywords", []))
            overlap = len(qkw & kw) / max(1, len(qkw)) if qkw else 0.0
            age_days = (now - pl.get("ts", now)) / 86400
            score = (0.70 * p.score + 0.15 * overlap + 0.10 * math.exp(-age_days / 60)
                     + 0.05 * pl.get("salience", 0.5))
            hits.append(Hit(pl.get("text", ""), pl.get("type", ""), score, pl.get("ts", 0.0), pl.get("user_id", ""),
                            p.score, pl.get("vault_path", "")))
        return sorted(hits, key=lambda h: h.score, reverse=True)[:limit]

    async def forget_user(self, user_id: int | str) -> None:
        flt = qm.Filter(must=[qm.FieldCondition(key="user_id", match=qm.MatchValue(value=str(user_id)))])
        await asyncio.to_thread(self.client.delete, self.cfg.collection, points_selector=qm.FilterSelector(filter=flt))

    async def count(self) -> int:
        return (await asyncio.to_thread(self.client.count, self.cfg.collection)).count
