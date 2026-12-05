"""Embeddings intercambiables. Cada backend es independiente del proveedor LLM.

- fastembed: ONNX en CPU, sin torch (recomendado en poca RAM): EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384-d).
- st:   sentence-transformers en CPU (por defecto BAAI/bge-m3, 1024-d). Carga perezosa.
- http: endpoint /v1/embeddings (p. ej. llama-server --embedding).
- hash: bolsa de palabras hasheada (256-d). Sin dependencias: modo degradado y tests.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import re

import httpx

from ..config import Config

_WORD = re.compile(r"\w{2,}", re.U)


def hash_embed(text: str, dim: int = 256) -> list[float]:
    v = [0.0] * dim
    for w in _WORD.findall(text.lower()):
        h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "big")
        v[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Embedder:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.backend = cfg.embed_backend
        self.dim = 256
        self._model = None

    async def init(self) -> None:
        if self.backend == "hash":
            self.dim = 256
            return
        self.dim = len((await self.embed(["sonda de dimensión"]))[0])

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self.backend == "hash":
            return [hash_embed(t, self.dim) for t in texts]
        if self.backend == "http":
            async with httpx.AsyncClient(timeout=60) as c:
                r = await c.post(self.cfg.embed_url + "/v1/embeddings",
                                 json={"input": texts, "model": self.cfg.embed_model})
                r.raise_for_status()
                return [d["embedding"] for d in r.json()["data"]]
        if self.backend == "fastembed":
            return await asyncio.to_thread(self._fe, texts)
        if self.backend == "st":
            return await asyncio.to_thread(self._st, texts)
        raise ValueError(f"EMBED_BACKEND desconocido: {self.backend}")

    def _fe(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from fastembed import TextEmbedding  # instalación opcional
            self._model = TextEmbedding(model_name=self.cfg.embed_model)
        out = []
        for v in self._model.embed(texts):
            n = math.sqrt(sum(float(x) * float(x) for x in v)) or 1.0
            out.append([float(x) / n for x in v])  # coseno: vectores unitarios
        return out

    def _st(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # instalación opcional
            self._model = SentenceTransformer(self.cfg.embed_model, device="cpu")
        return self._model.encode(texts, normalize_embeddings=True).tolist()
