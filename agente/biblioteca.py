"""Biblioteca compartida de las dolls: lo que cualquiera investiga en internet es conocimiento de TODAS.

- Cada investigación queda en la bóveda de quien la hizo (docs/, como siempre) y además en data/biblioteca/, con un
  enlace [[...]] a la nota original: abriendo data/ como bóveda de Obsidian, el grafo muestra cómo circula.
- El resumen entra en la memoria de las demás dolls (tipo "doc") y como novedad en su prompt ("Joy read about..."),
  así pueden sacar el tema, preguntarle a la otra o dar un consejo con eso.
- El tema lo elige la doll según su aspecto (self/aspecto.md), lo que charlaron hace poco y lo que ya hay en la
  biblioteca (para no repetir). Sin tema, la consulta sale del LLM (slot auxiliar).
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
from pathlib import Path

from .inner_life import Heartbeat
from .memory.vault import Vault
from .pipeline import ASPECT_PATH, Agent

log = logging.getLogger("agente.biblioteca")
NEWS_MAX = 4


class Biblioteca:
    def __init__(self, data_dir: Path, dolls: dict[str, Agent], hbs: dict | None = None):
        self.vault = Vault(data_dir / "biblioteca")
        self.dolls = dolls
        self.hbs = hbs if hbs is not None else {}
        self.lock = asyncio.Lock()  # una investigación a la vez (web + LLM)

    def titulos(self, n: int = 12) -> list[str]:
        out = []
        for rel in self.vault.list("docs")[-n:]:
            first = next((l for l in (self.vault.read(rel) or "").splitlines() if l.startswith("# ")), "")
            if first:
                out.append(first[2:].strip())
        return out

    async def _consulta(self, a: Agent, recent: list[str]) -> str:
        prompt = a.P.DOLL_RESEARCH_QUERY.format(
            name=a.cfg.persona_name, aspect=(a.vault.read(ASPECT_PATH) or "(nothing special)")[:900],
            recent="\n".join(f"- {r[:200]}" for r in recent[-8:]) or "(nothing yet)",
            done="\n".join(f"- {t}" for t in self.titulos()) or "(empty)")
        q = await a.llm.chat([{"role": "user", "content": prompt}], temperature=0.9, max_tokens=30)
        q = re.sub(r"[\"'\[\]*#]", "", q.splitlines()[0] if q else "").strip()
        return q[:120]

    async def investigar(self, doll_id: str, tema: str | None = None, recent: list[str] | None = None) -> dict:
        async with self.lock:
            a = self.dolls[doll_id]
            query = (tema or "").strip() or await self._consulta(a, recent or [])
            if not query:
                return {"type": "investigacion", "doll": doll_id, "error": "sin tema"}
            hb = self.hbs.setdefault(doll_id, Heartbeat(a, None))
            r = await hb.tick_once("research", arg=query, force=True)
            res = hb.last_result or {}
            summary = (res.get("text") or "").strip()
            if not summary:
                return {"type": "investigacion", "doll": doll_id, "consulta": query, "error": r}
            propia = Path(res.get("note", "")).stem
            name = a.cfg.persona_name
            rel = self.vault.write_event(
                "doc", f"# {query}\n\nInvestigado por **{name}** → [[{propia}]]\n\n{summary}",
                title=query, meta={"autora": doll_id, "source": f"research:{query}"})
            for other_id, o in self.dolls.items():
                if other_id == doll_id:
                    continue
                await o.memory.add(f"{name} read online about {query}: {summary}", type="doc", vault_path=rel,
                                   source=f"biblioteca:{doll_id}")
                o.news = ([*getattr(o, "news", []), f"{name} read online about: {query}"])[-NEWS_MAX:]
            a.news = ([*getattr(a, "news", []), f"You read online about: {query}"])[-NEWS_MAX:]
            log.info("Biblioteca: %s investigó %r -> %s", doll_id, query, rel)
            return {"type": "investigacion", "doll": doll_id, "consulta": query, "texto": summary, "nota": rel}

    async def loop(self, minutes: float, recent_fn, broadcast, ocupado_fn) -> None:
        """Investigación continua: cada ~`minutes` (al azar ±30 %), una doll por vez (alternando), solo si la persona
        no está charlando con ellas (no le quita el 4B a tu conversación; entre ellas sí pueden seguir)."""
        ids = list(self.dolls)
        i = random.randrange(len(ids))
        while True:
            await asyncio.sleep(minutes * 60 * random.uniform(0.7, 1.3))
            while ocupado_fn():
                await asyncio.sleep(60)
            doll_id = ids[i % len(ids)]
            i += 1
            try:
                ev = await self.investigar(doll_id, recent=recent_fn())
                await broadcast({**ev, "req": None})
            except Exception:  # noqa: BLE001  (la biblioteca nunca tumba al servidor)
                log.exception("Investigación de %s falló", doll_id)

