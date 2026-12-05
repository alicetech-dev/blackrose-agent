"""Cliente de llama-server (API compatible OpenAI).

- Un único semáforo: la GPU atiende una petición a la vez (sin cooldowns artificiales).
- `schema` fuerza salida JSON válida (response_format/json_schema de llama.cpp).
- Los roles `fast` y `deep` pueden apuntar al mismo servidor (por defecto) o a otro.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx

from .config import Config

log = logging.getLogger("agente.llm")


class LLMError(RuntimeError):
    pass


_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S)
# Red de seguridad: algunos modelos de roleplay pequeños (entrenados con transcripciones de apps de chat)
# repiten frases de la INTERFAZ de esas apps como si fueran texto propio (p. ej. el aviso que esas apps
# muestran cuando cortan una respuesta larga). No es nuestro código ni el servidor: se filtra aquí.
_ARTIFACT_RE = re.compile(
    r"[\[\(]?\s*(content|message|response)\s+(has been|was|got)?\s*(trimmed|truncated|cut( off)?)\s+for\s+length\.?\s*[\]\)]?",
    re.I)


def strip_think(text: str) -> str:
    text = _THINK_RE.sub("", text or "").strip()
    cleaned = _ARTIFACT_RE.sub("", text).strip()
    if cleaned != text:
        log.warning("Filtrado un artefacto de interfaz en la respuesta del modelo: %r", text[:200])
    return cleaned


def collapse_loops(text: str) -> str:
    """Quita párrafos repetidos dentro de una misma respuesta (bucle típico del 4B) y el último párrafo si quedó
    cortado a media frase por el límite de tokens tras un bucle."""
    paras = [p for p in re.split(r"\n{2,}|\n(?=\*)", text or "") if p.strip()]
    seen: set[str] = set()
    kept: list[str] = []
    for p in paras:
        key = re.sub(r"\W+", " ", p).lower().strip()
        if key in seen:
            continue
        seen.add(key)
        kept.append(p.strip())
    out = "\n\n".join(kept)
    return out if len(kept) < len(paras) else (text or "").strip()


def extract_json(text: str) -> dict[str, Any]:
    text = strip_think(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise LLMError(f"Respuesta sin JSON válido: {text[:120]!r}")


class LLM:
    def __init__(self, cfg: Config, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self._sem = asyncio.Semaphore(1)
        self._client = httpx.AsyncClient(timeout=cfg.llm_timeout, transport=transport)
        self.last_raw = ""  # respuesta cruda de la última llamada, sin strip_think ni el filtro de artefactos (diagnóstico)
        self._slots, self._slots_t = 1, -1e9
        self._primed: dict[int, int] = {}
        self._primed_n: dict[int, int] = {}
        self.last_timings: dict = {}  # timings del último stream (prompt_n, cache_n...): diagnóstico de la caché

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _id_slot(self, main: bool, slot: int = 0) -> dict:
        """Con 2+ slots en llama-server (perfil "cpu" del orquestador) las respuestas finales van a un slot fijo (uno
        por doll: `slot`) y el resto (router, nota, perfil, latido) al último: así la persona queda en caché entre
        turnos en vez de reprocesarse entera. Con 1 slot no se fija nada."""
        await self._refresh_slots()
        if self._slots < 2:
            return {}
        aux = self._slots - 1
        return {"id_slot": min(slot, aux - 1) if main else aux}

    async def _refresh_slots(self) -> None:
        now = asyncio.get_running_loop().time()
        if now - self._slots_t > 60:
            self._slots_t = now
            try:
                r = await self._client.get(self.cfg.llm_url + "/props", timeout=5)
                self._slots = int(r.json().get("total_slots", 1)) if r.status_code == 200 else 1
            except (httpx.HTTPError, ValueError, TypeError):
                self._slots = 1

    async def _prime(self, messages: list[dict[str, str]], stable_chars: int, id_slot: int) -> None:
        """Modelos híbridos (Qwen3.5: capas recurrentes) solo reusan caché desde un checkpoint, y llama-server los deja
        al FINAL de cada pedido. El prompt de una doll comparte ~3000 tokens (persona) y después cambia: sin un
        checkpoint justo ahí se reprocesa entero (~9 s en CPU). Esto hace un pedido que termina exactamente en el
        corte (ids de token, para que coincidan) y deja ese checkpoint; los turnos siguientes lo reusan (~3 s).
        Solo se repite si el prefijo estable cambia (otro modo) o el servidor se reinició."""
        head = messages[0]["content"][:stable_chars]
        key = hash(head)
        if not stable_chars or self._primed.get(id_slot) == key:
            return
        base = self.cfg.llm_url
        try:
            r = await self._client.post(base + "/apply-template", json={
                "messages": messages, "chat_template_kwargs": {"enable_thinking": False}})
            rendered = r.json()["prompt"]
            cut = rendered.index(head) + len(head)
            r = await self._client.post(base + "/tokenize", json={"content": rendered[:cut], "add_special": False,
                                                                  "parse_special": True})
            tokens = r.json()["tokens"][:-2]  # margen: el último token del corte puede fusionarse distinto
            r = await self._client.post(base + "/completion", json={"prompt": tokens, "n_predict": 0,
                                                                    "id_slot": id_slot, "cache_prompt": True})
            if r.status_code == 200:
                self._primed[id_slot] = key
                self._primed_n[id_slot] = len(tokens)
                log.info("slot %d cebado: %d tokens estables", id_slot, len(tokens))
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            log.info("no pude cebar el slot %d: %s", id_slot, e)

    def _url(self, role: str) -> str:
        return (self.cfg.llm_deep_url if role == "deep" else self.cfg.llm_url) + "/v1/chat/completions"

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        role: str = "fast",
        temperature: float = 0.7,
        max_tokens: int = 512,
        schema: dict | None = None,
        thinking: bool = False,
        anti_loop: bool = False,
        main: bool = False,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.cfg.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens + (1500 if thinking else 0),  # el razonamiento consume tokens antes de responder
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if role != "deep":
            payload.update(await self._id_slot(main))
        if anti_loop:
            # el 4B entra en bucles (párrafos enteros repetidos): DRY penaliza secuencias ya emitidas y
            # repeat_last_n amplía la ventana (por defecto 64 tokens no alcanza a ver el párrafo anterior)
            payload.update({"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 3,
                            "dry_penalty_last_n": 1024, "repeat_last_n": 512})
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "out", "strict": True, "schema": schema},
            }
        headers = {"Authorization": f"Bearer {self.cfg.llm_api_key}"} if self.cfg.llm_api_key else {}
        async with self._sem:
            try:
                r = await self._client.post(self._url(role), json=payload, headers=headers)
                if r.status_code == 400 and schema:
                    # Servidor sin soporte de json_schema: reintenta sin restricción.
                    payload.pop("response_format")
                    r = await self._client.post(self._url(role), json=payload, headers=headers)
            except httpx.ConnectError as e:
                raise LLMError(f"No conecto al modelo en {self._url(role)}") from e
            except httpx.TimeoutException as e:
                raise LLMError("El modelo tardó demasiado") from e
            except httpx.RemoteProtocolError as e:
                # El orquestador puede cortar la conexión a mitad de pedido (reinicio, cambio de
                # modelo): sin este catch, la excepción cruda de httpx no la atrapa ningún código
                # de arriba (ni _route ni discord_bot lo esperan como LLMError) y el turno se
                # pierde sin avisar en el canal.
                raise LLMError(f"El servidor se desconectó a mitad de pedido en {self._url(role)}") from e
        if r.status_code != 200:
            raise LLMError(f"llama-server {r.status_code}: {r.text[:150]}")
        try:
            content = r.json()["choices"][0]["message"]["content"] or ""
            self.last_raw = content
        except (KeyError, IndexError, ValueError) as e:
            raise LLMError("Respuesta inesperada de llama-server") from e
        return strip_think(content)

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        role: str = "fast",
        temperature: float = 0.7,
        max_tokens: int = 512,
        anti_loop: bool = False,
        slot: int = 0,
        prime_chars: int = 0,
    ):
        """Como chat() pero en streaming (SSE de llama-server): va cediendo trozos de texto. Para la voz de las dolls,
        donde importa el tiempo hasta la primera frase. Un bloque <think> inicial se descarta. El semáforo se retiene
        hasta el final del stream (la GPU sigue ocupada mientras genera)."""
        payload: dict[str, Any] = {
            "model": self.cfg.llm_model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": True, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if role != "deep":
            payload.update(await self._id_slot(True, slot))
        if anti_loop:
            payload.update({"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 3,
                            "dry_penalty_last_n": 1024, "repeat_last_n": 512})
        headers = {"Authorization": f"Bearer {self.cfg.llm_api_key}"} if self.cfg.llm_api_key else {}
        raw: list[str] = []
        pending, thinking = "", None  # thinking: None = todavía no se sabe si abre con <think>
        async with self._sem:
            if "id_slot" in payload and prime_chars:
                await self._prime(messages, prime_chars, payload["id_slot"])
            try:
                async with self._client.stream("POST", self._url(role), json=payload, headers=headers) as r:
                    if r.status_code != 200:
                        body = (await r.aread()).decode(errors="replace")
                        raise LLMError(f"llama-server {r.status_code}: {body[:150]}")
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                            if obj.get("timings"):
                                self.last_timings = obj["timings"]
                            delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
                            continue
                        if not delta:
                            continue
                        raw.append(delta)
                        pending += delta
                        if thinking is None:
                            head = pending.lstrip()
                            if len(head) < 7 and "<think>".startswith(head):
                                continue
                            thinking = head.startswith("<think>")
                        if thinking:
                            if "</think>" not in pending:
                                continue
                            pending, thinking = pending.split("</think>", 1)[1].lstrip(), False
                        if pending:
                            yield pending
                            pending = ""
            except httpx.ConnectError as e:
                raise LLMError(f"No conecto al modelo en {self._url(role)}") from e
            except httpx.TimeoutException as e:
                raise LLMError("El modelo tardó demasiado") from e
            except httpx.RemoteProtocolError as e:
                raise LLMError(f"El servidor se desconectó a mitad de pedido en {self._url(role)}") from e
        if pending and not thinking:
            yield pending
        self.last_raw = "".join(raw)
        slot_id = payload.get("id_slot")
        if slot_id in self._primed and self.last_timings.get("cache_n", 1 << 30) < self._primed_n.get(slot_id, 0) // 2:
            # casi no reusó caché (servidor reiniciado, checkpoint desalojado): se vuelve a cebar en el próximo turno
            log.info("slot %s sin caché (cache_n=%s): se re-ceba", slot_id, self.last_timings.get("cache_n"))
            self._primed.pop(slot_id, None)

    async def json_chat(self, messages: list[dict[str, str]], schema: dict, **kw: Any) -> dict[str, Any]:
        kw.setdefault("temperature", 0.1)
        return extract_json(await self.chat(messages, schema=schema, **kw))

    async def healthy(self) -> bool:
        try:
            r = await self._client.get(self.cfg.llm_url + "/health", timeout=3)
            return r.status_code == 200
        except httpx.HTTPError:
            return False
