"""Importa tu carpeta de lore como canon del pack.

  python migrate/import_lore_folder.py ~/mi_lore                    # dry-run: qué entra y qué no
  python migrate/import_lore_folder.py ~/mi_lore --apply            # copia a la bóveda + vectoriza + frases
  python migrate/import_lore_folder.py ~/mi_lore --apply --include big

Entra solo lo curado en ~/mi_lore/manifest.json (ver agente/lore_docs.py). El origen no se modifica. Reanudable.
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agente import config, lore_docs, phrasebook  # noqa: E402
from agente.memory.embed import Embedder  # noqa: E402
from agente.memory.vault import Vault  # noqa: E402
from agente.memory.vector import VectorMemory  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--include", action="append", default=[], help="grupos opt_in del manifest")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    cfg = config.load()
    inc = tuple(a.include)
    items, st = lore_docs.build_items(a.src, inc)
    phrases = lore_docs.extract_phrases(a.src)
    total = sum(1 for p in a.src.rglob("*") if p.is_file())
    real = [p.name for p in a.src.rglob("*") if p.is_file() and lore_docs.REAL_PERSON and lore_docs.REAL_PERSON.search(p.name)]
    print(f"carpeta: {total} archivos · IMPORTADOS {st['files']} ({st['by_type']}) -> {st['chunks']} fragmentos")
    print(f"descartados por términos de menores: {st['dropped']} fragmentos · frases nuevas para el phrasebook: {len(phrases)}")
    print(f"excluidos siempre: {len(real)} de personas reales · el resto (versiones de prompts, respuestas sueltas, diálogos, scripts, ajenos): {total - st['files'] - len(real)}")
    if not a.apply:
        print("Dry-run: usa --apply (cierra antes la TUI/bot: bloquean el Qdrant embebido).")
        return
    vault = Vault(cfg.data_dir / "vault")
    if (a.src / lore_docs.MANIFEST).exists():  # la copia de la bóveda se reclasifica con el mismo manifest (reindex)
        vault.write(f"{lore_docs.LIBRARY_DIR}/{lore_docs.MANIFEST}", (a.src / lore_docs.MANIFEST).read_text(encoding="utf-8"))
    for rel in sorted({i["vault_path"].removeprefix(lore_docs.LIBRARY_DIR + "/") for i in items}):
        vault.write(f"{lore_docs.LIBRARY_DIR}/{rel}", lore_docs.read_clean(a.src / rel))
    mem = VectorMemory(cfg, Embedder(cfg))
    await mem.init()
    new = await mem.add_many(items, progress=lambda i, t, n: print(f"\r  {i}/{t} fragmentos · {n} nuevos", end="", flush=True))
    pb = phrasebook.path(cfg.data_dir, cfg.persona_pack)
    have = pb.read_text(encoding="utf-8").splitlines() if pb.exists() else []
    merged = list(dict.fromkeys([l for l in have if l.strip()] + phrases))
    pb.parent.mkdir(parents=True, exist_ok=True)
    pb.write_text("\n".join(merged) + "\n", encoding="utf-8")
    print(f"\nVectorizados {new} fragmentos nuevos (memoria total {await mem.count()}) · phrasebook: {len(have)} -> {len(merged)} frases")


if __name__ == "__main__":
    asyncio.run(main())
