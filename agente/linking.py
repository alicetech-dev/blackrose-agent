"""Enlaces automáticos entre notas relacionadas de la bóveda (wikilinks `[[...]]`), reusando el
índice vectorial que ya existe para la memoria: busca las notas más parecidas semánticamente y las
linkea en ambos sentidos, para que la vista gráfica de Obsidian deje de ser puntos sueltos.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .memory.vault import Vault
from .memory.vector import VectorMemory

log = logging.getLogger("agente.linking")
MIN_SIM = 0.45  # similitud coseno mínima para considerar dos notas "relacionadas"
MAX_LINKS = 3


def _append_link_once(vault: Vault, path: str, target_stem: str) -> None:
    """Agrega `[[target_stem]]` a `path` solo si no está ya (idempotente: dos tareas concurrentes
    linkeando el mismo par de notas no deberían duplicar la línea)."""
    link = f"[[{target_stem}]]"
    if link not in (vault.read(path) or ""):
        vault.append(path, f"{link}\n")


async def link_related(vault: Vault, memory: VectorMemory, vault_path: str, text: str,
                       owners: list[str] | None = None) -> list[str]:
    """Busca notas ya indexadas parecidas a `text` y agrega un link mutuo `[[...]]` con la nota en
    `vault_path`. Best-effort: si la memoria falla, no rompe el turno. Devuelve los nombres (stem)
    de las notas que quedaron linkeadas."""
    try:
        hits = await memory.search(text, owners, limit=MAX_LINKS + 3)
    except Exception:  # noqa: BLE001
        log.warning("No pude buscar notas relacionadas", exc_info=True)
        return []
    stem = Path(vault_path).stem
    linked: list[str] = []
    for h in hits:
        if len(linked) >= MAX_LINKS:
            break
        if not h.vault_path or h.vault_path == vault_path or h.sim < MIN_SIM:
            continue
        other_stem = Path(h.vault_path).stem
        if other_stem in linked:
            continue
        try:
            _append_link_once(vault, vault_path, other_stem)
            _append_link_once(vault, h.vault_path, stem)
        except ValueError:
            continue  # ruta fuera del vault (no debería pasar, pero no vale la pena romper el turno)
        linked.append(other_stem)
    return linked
