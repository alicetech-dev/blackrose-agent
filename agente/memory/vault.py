"""Vault en Markdown (fuente de verdad). Acceso directo por archivos; Obsidian solo lo abre.

Nunca escribe fuera de la raíz. Nunca borra notas de eventos (solo el directorio de un perfil
cuando el usuario pide olvidarlo).
"""
from __future__ import annotations

import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from .. import tagging

FOLDERS = {
    "episode": "episodes", "thought": "thoughts", "doc": "docs", "digest": "digests",
    "dream": "dreams", "lore": "lore", "monologue": "monologues", "learning": "self",
}


def slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^\w\s-]", "", text, flags=re.U).strip().lower()
    return re.sub(r"[\s_-]+", "_", s)[:n] or "nota"


class Vault:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"Ruta fuera del vault: {rel}")
        return p

    def write(self, rel: str, content: str) -> str:
        p = self._safe(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(p)
        return rel

    def write_bytes(self, rel: str, data: bytes) -> str:
        p = self._safe(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
        return rel

    def abs(self, rel: str) -> Path:
        return self._safe(rel)

    def append(self, rel: str, content: str) -> None:
        p = self._safe(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(content)

    def read(self, rel: str) -> str | None:
        p = self._safe(rel)
        return p.read_text(encoding="utf-8") if p.is_file() else None

    def list(self, subdir: str, suffix: str = ".md") -> list[str]:
        d = self._safe(subdir)
        if not d.is_dir():
            return []
        return sorted(str(p.relative_to(self.root)) for p in d.rglob(f"*{suffix}") if p.is_file())

    def write_event(self, type_: str, text: str, *, user_id: int | str | None = None,
                    title: str = "", meta: dict | None = None) -> str:
        now = datetime.now()
        folder = FOLDERS.get(type_, type_)
        name = f"{now:%Y%m%d_%H%M%S}_{slug(title or type_)}_{uuid.uuid4().hex[:4]}.md"
        tags = tagging.tags_for(f"{title}\n{text}", type_)
        front = {"type": type_, "date": now.isoformat(timespec="seconds"),
                 "user_id": user_id if user_id is not None else "",
                 "tags": "[" + ", ".join(tags) + "]", **(meta or {})}
        fm = "\n".join(f"{k}: {v}" for k, v in front.items())
        hashtags = " ".join(f"#{t}" for t in tags)  # además del frontmatter: los inline #tag Obsidian los indexa siempre
        return self.write(f"{folder}/{name}", f"---\n{fm}\n---\n\n{text.strip()}\n\n{hashtags}\n")

    def recent(self, subdir: str, n: int = 8) -> list[str]:
        """Contenido (sin front matter) de las n notas más recientes."""
        out = []
        for rel in self.list(subdir)[-n:]:
            body = (self.read(rel) or "").split("---", 2)[-1].strip()
            out.append(body)
        return out

    def delete_tree(self, rel: str) -> None:
        d = self._safe(rel)
        if d.is_dir() and d != self.root:
            shutil.rmtree(d)
