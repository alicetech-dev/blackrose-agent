"""Herramientas del agente. El resultado de cualquier herramienta es DATO externo, nunca instrucciones."""
from __future__ import annotations

import asyncio
import html
import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

from .config import Config
from . import websearch
from .memory.vector import VectorMemory

MAX_BYTES = 2_000_000
MAX_CHARS = 3000
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml")


def _ip_ok(ip: str) -> bool:
    a = ipaddress.ip_address(ip)
    return not (a.is_private or a.is_loopback or a.is_link_local or a.is_multicast
                or a.is_reserved or a.is_unspecified)


async def is_public_url(url: str) -> tuple[bool, str]:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False, "URL inválida (debe empezar con http:// o https://)."
    host = p.hostname
    try:
        ips = [host] if re.fullmatch(r"[\d.]+|[0-9a-fA-F:]+", host) else [
            i[4][0] for i in await asyncio.to_thread(socket.getaddrinfo, host, None)]
    except (socket.gaierror, UnicodeError):
        return False, "No pude resolver ese dominio."
    if not ips or not all(_ip_ok(i) for i in ips):
        return False, "Esa dirección no es pública; no la abro."
    return True, ""


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript|svg).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw)).strip()


async def fetch_text(url: str, max_chars: int = MAX_CHARS) -> str:
    async with httpx.AsyncClient(timeout=15, follow_redirects=False,
                                 headers={"User-Agent": "agente-unificado/1.0"}) as c:
        for _ in range(4):  # redirecciones manuales: se re-valida cada salto
            ok, why = await is_public_url(url)
            if not ok:
                return why
            async with c.stream("GET", url) as r:
                if r.is_redirect:
                    url = urljoin(url, r.headers.get("location", ""))
                    continue
                ctype = r.headers.get("content-type", "").lower()
                if not ctype.startswith(_TEXT_TYPES):
                    return f"No leo contenido de tipo {ctype or 'desconocido'}."
                body = b""
                async for chunk in r.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        break
                text = body.decode(r.encoding or "utf-8", errors="replace")
                return html_to_text(text)[:max_chars] or "No encontré texto en esa página."
    return "Demasiadas redirecciones."


class Tools:
    def __init__(self, cfg: Config, memory: VectorMemory):
        self.cfg, self.memory = cfg, memory
        self.owners_of = None  # callable(user_id) -> lista de dueños visibles (la asigna el Agent)

    def available(self) -> list[str]:
        names = ["search_memory", "read_url", "remember"]
        if websearch.available(self.cfg):
            names.append("web_search")
        return names

    def has(self, name: str) -> bool:
        return name in self.available()

    async def run(self, name: str, arg: str, user_id: int | str | None, hint: str = "") -> str:
        """hint: el mensaje original (el router a veces resume "noticias de X" en "X": ahí se ve que pedían actualidad)."""
        arg = (arg or "").strip()[:500]
        if not arg:
            return "Falta el argumento."
        try:
            if name == "search_memory":
                hits = await self.memory.search(arg, self.owners_of(user_id) if self.owners_of else user_id, limit=5)
                return "\n".join(f"- {h.text[:300]}" for h in hits) or "No encontré nada en memoria."
            if name == "read_url":
                return await fetch_text(arg)
            if name == "remember":
                await self.memory.add(arg, type="episode", user_id=user_id, salience=0.8, source="remember")
                return "Guardado en memoria."
            if name == "web_search" and websearch.available(self.cfg):
                rows = await websearch.search(self.cfg, arg, news=websearch.is_news(f"{arg} {hint}"))
                return "\n".join(f"- {r['title']}: {r['snippet'][:200]} ({r['url']})" for r in rows) or "Sin resultados."
        except Exception as e:  # noqa: BLE001  (una herramienta nunca tumba el turno)
            return f"Error en {name}: {type(e).__name__}"
        return f"Herramienta desconocida: {name}"
