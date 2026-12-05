"""Búsqueda web sin claves: SearXNG si hay SEARXNG_URL; si no, DuckDuckGo (paquete `ddgs`).
Con `news=True` busca en noticias (titulares con fecha y medio) y, si no hay nada, cae a la búsqueda común."""
from __future__ import annotations

import asyncio
import importlib.util
import re

import httpx

from .config import Config


def available(cfg: Config) -> bool:
    if not cfg.web_search:
        return False
    return bool(cfg.searxng_url) or importlib.util.find_spec("ddgs") is not None


_NEWS = re.compile(r"\b(news|headlines?|latest|breaking|noticias?|novedad(es)?|titulares|[úu]ltim[ao]s?|"
                   r"qu[eé] pas[oó]|what happened|today|hoy|esta semana|this week)\b", re.I)


def is_news(text: str) -> bool:
    """¿Piden actualidad? (para buscar en noticias y no en páginas cualquiera)."""
    return bool(_NEWS.search(text or ""))


async def search(cfg: Config, query: str, n: int = 5, news: bool = False) -> list[dict]:
    """Devuelve [{title, url, snippet}]. Nunca lanza por fallos de red: lista vacía."""
    query = query.strip()[:200]
    if not query:
        return []
    try:
        if cfg.searxng_url:
            params = {"q": query, "format": "json", **({"categories": "news"} if news else {})}
            async with httpx.AsyncClient(timeout=15) as c:
                r = await c.get(cfg.searxng_url + "/search", params=params)
                r.raise_for_status()
            rows = [{"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")}
                    for x in r.json().get("results", [])[:n]]
        else:
            def _ddg() -> list[dict]:
                from ddgs import DDGS
                if news:  # titulares: el medio y la fecha van en el título (es lo que después cita)
                    return [{"title": f"[{x.get('source', '')} {str(x.get('date', ''))[:10]}] {x.get('title', '')}",
                             "url": x.get("url", ""), "snippet": x.get("body", "")}
                            for x in DDGS().news(query, max_results=n)]
                return [{"title": x.get("title", ""), "url": x.get("href", ""), "snippet": x.get("body", "")}
                        for x in DDGS().text(query, max_results=n)]
            rows = await asyncio.to_thread(_ddg)
    except Exception:  # noqa: BLE001
        rows = []
    return rows or (await search(cfg, query, n) if news else [])
