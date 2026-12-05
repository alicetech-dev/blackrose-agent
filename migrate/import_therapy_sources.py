"""Importa la fuente del modo therapy a la bóveda + memoria compartida: un PDF de técnicas de apoyo psicológico
reales -> tipo 'therapy_ref'. Queda en memoria COMPARTIDA (cualquier usuario la recupera por RAG cuando el modo
therapy está activo).

Uso:
  python migrate/import_therapy_sources.py <psicología.pdf>              # dry-run
  python migrate/import_therapy_sources.py <psicología.pdf> --apply      # aplica
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
import unicodedata
from pathlib import Path


def _resolve(p: Path) -> Path:
    """Normaliza a NFD si hace falta: nombres con tildes en disco pueden venir compuestos distinto
    a como los tipeás/pasás por shell (NFC vs NFD), y Path.is_file() es sensible a esa diferencia."""
    if p.is_file():
        return p
    nfd = Path(unicodedata.normalize("NFD", str(p)))
    return nfd if nfd.is_file() else p

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pypdf  # noqa: E402

from agente import config  # noqa: E402
from agente.memory.embed import Embedder  # noqa: E402
from agente.memory.vault import Vault  # noqa: E402
from agente.memory.vector import VectorMemory, chunk_text  # noqa: E402

MIN_CHUNK_CHARS = 200  # descarta fragmentos basura (encabezados sueltos, páginas casi vacías)


def extract_text(pdf_path: Path) -> str:
    reader = pypdf.PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001  (una página rota no tira todo el libro)
            continue
    text = "\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_items(text: str, type_: str, source: str) -> list[dict]:
    chunks = [c for c in chunk_text(text, size=1000, overlap=100) if len(c) >= MIN_CHUNK_CHARS]
    return [{"text": c, "type": type_, "user_id": None, "vault_path": "", "salience": 0.5, "source": source}
            for c in chunks]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("psych_pdf", type=Path)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    a.psych_pdf = _resolve(a.psych_pdf)
    if not a.psych_pdf.is_file():
        print(f"No existe: {a.psych_pdf}")
        return

    cfg = config.load()
    psych_text = extract_text(a.psych_pdf)
    items = build_items(psych_text, "therapy_ref", a.psych_pdf.name)
    print(f"{a.psych_pdf.name}: {len(psych_text)} chars extraídos -> {len(items)} fragmentos (therapy_ref)")
    if not a.apply:
        print("Dry-run: usa --apply (cierra antes la TUI/bot si usan el Qdrant embebido).")
        return

    vault = Vault(cfg.data_dir / "vault")
    vault.write(f"therapy_ref/{a.psych_pdf.stem}.md",
               f"---\ntype: therapy_ref\nsource: {a.psych_pdf.name}\n---\n\n{psych_text}\n")
    mem = VectorMemory(cfg, Embedder(cfg))
    await mem.init()
    new = await mem.add_many(items, progress=lambda i, t, n: print(f"\r  {i}/{t} fragmentos · {n} nuevos", end="", flush=True))
    print(f"\nVectorizados {new} fragmentos nuevos (memoria total {await mem.count()})")


if __name__ == "__main__":
    asyncio.run(main())
