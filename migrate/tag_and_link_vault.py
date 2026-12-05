"""Categoriza (tags) y enlaza (backlinks `[[...]]`) retroactivamente las notas YA EXISTENTES en la
bóveda, con la misma heurística/índice vectorial que usan las notas nuevas desde ahora (ver
agente/tagging.py y agente/linking.py). Agrega los tags tanto al frontmatter YAML como en hashtags
inline en el cuerpo (`#tag`) — Obsidian siempre indexa estos últimos, con independencia de si
reconoce bien el frontmatter de cada versión. Sin esto, las notas escritas antes de esta feature se
quedan sin tags ni links, y la vista gráfica de Obsidian se ve como puntos sueltos y sin color.

Uso:
  python migrate/tag_and_link_vault.py            # dry-run: solo cuenta
  python migrate/tag_and_link_vault.py --apply     # aplica (reescribe tags/hashtags y agrega enlaces)
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agente import config, linking, tagging  # noqa: E402
from agente.memory.embed import Embedder  # noqa: E402
from agente.memory.vault import Vault  # noqa: E402
from agente.memory.vector import VectorMemory  # noqa: E402
from agente.reindex import parse_note  # noqa: E402

FOLDERS = ("episodes", "docs", "lore", "thoughts", "dreams", "monologues")
_FRONT = re.compile(r"^(---\n)(.*?)(\n---\n)", re.S)


def _frontmatter_tags(meta: dict) -> list[str]:
    return [t.strip() for t in meta.get("tags", "").strip("[]").split(",") if t.strip()]


def _with_frontmatter_tags(raw: str, tags: list[str]) -> str:
    m = _FRONT.match(raw)
    if not m:
        return raw
    return raw[:m.end(2)] + f"\ntags: [{', '.join(tags)}]\n" + raw[m.end(2):]


async def main(apply: bool) -> None:
    cfg = config.load()
    vault = Vault(cfg.data_dir / "vault")
    memory = VectorMemory(cfg, Embedder(cfg))
    await memory.init()

    total = tagged = hashtagged = would_link = 0
    for folder in FOLDERS:
        for rel in vault.list(folder):
            total += 1
            raw = vault.read(rel) or ""
            meta, body = parse_note(raw)
            tags = _frontmatter_tags(meta)
            if not tags:
                tags = tagging.tags_for(body, meta.get("type", ""))
                tagged += 1
                raw = _with_frontmatter_tags(raw, tags)
            hashtag_line = " ".join(f"#{t}" for t in tags)
            if hashtag_line and not re.search(re.escape(hashtag_line), raw):
                hashtagged += 1
                raw = raw.rstrip("\n") + f"\n\n{hashtag_line}\n"
            if apply and raw != (vault.read(rel) or ""):
                vault.write(rel, raw)

            owners = [meta["user_id"]] if meta.get("user_id") else None
            if apply:
                if await linking.link_related(vault, memory, rel, body[:1500], owners):
                    would_link += 1
            else:
                hits = await memory.search(body[:1500], owners, limit=linking.MAX_LINKS + 3)
                if any(h.vault_path and h.vault_path != rel and h.sim >= linking.MIN_SIM for h in hits):
                    would_link += 1

    verb = "recibieron" if apply else "recibirían"
    suffix = "" if apply else " (correr con --apply)"
    print(f"{total} notas revisadas · {tagged} sin tags en frontmatter{suffix} · "
          f"{hashtagged} sin hashtags inline{suffix} · {would_link} {verb} enlaces nuevos{suffix}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="aplica los cambios (por defecto: dry-run)")
    args = ap.parse_args()
    asyncio.run(main(args.apply))
