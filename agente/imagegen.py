"""Cliente de ComfyUI. Por defecto habla con el PROXY del orquestador (puerto 9188), que apaga el LLM, enciende ComfyUI
bajo demanda y devuelve 503 si la VRAM no alcanza. El workflow debe estar en formato API ("Save (API Format)").

No depende de ids de nodo fijos: localiza el prompt positivo/negativo siguiendo los enlaces del KSampler.
"""
from __future__ import annotations

import asyncio
import copy
import json
import random
import re
import time
import uuid

import httpx

from .config import Config


class ImageError(RuntimeError):
    pass


def _text_node(wf: dict, ref) -> str | None:
    """Sigue los enlaces desde un input del KSampler hasta el primer nodo con un campo `text` editable."""
    stack, seen = [ref[0] if isinstance(ref, list) and ref else ref], set()
    while stack:
        nid = str(stack.pop())
        if nid in seen or nid not in wf:
            continue
        seen.add(nid)
        inputs = wf[nid].get("inputs", {})
        if isinstance(inputs.get("text"), str):
            return nid
        stack += [v[0] for v in inputs.values() if isinstance(v, list) and v]
    return None


def inject(wf: dict, positive: str, negative: str | None, seed: int | None = None, prefix: str = "agente_dream") -> dict:
    wf = copy.deepcopy(wf)
    seed = random.randint(0, 2**48) if seed is None else seed
    samplers = [n for n in wf.values() if str(n.get("class_type", "")).startswith("KSampler")]
    if not samplers:
        raise ImageError("El workflow no tiene ningún KSampler")
    for s in samplers:
        inp = s["inputs"]
        for k in ("seed", "noise_seed"):
            if k in inp and not isinstance(inp[k], list):
                inp[k] = seed
        pos = _text_node(wf, inp.get("positive"))
        if not pos:
            raise ImageError("No encuentro el nodo de prompt positivo del workflow")
        wf[pos]["inputs"]["text"] = positive
        neg = _text_node(wf, inp.get("negative"))
        if neg and negative is not None:
            wf[neg]["inputs"]["text"] = negative
    for n in wf.values():
        if n.get("class_type") == "SaveImage":
            n["inputs"]["filename_prefix"] = prefix
    return wf


_HAIR = re.compile(r"\b(hair|ponytail|pigtails|twintails|braids?|bun|bob cut|updo|bangs|blonde|brunette|redhead)\b", re.I)
_FRAMING = re.compile(r"\b(full[- ]body|full[- ]length|cowboy shot|medium shot|close[- ]up|portrait|headshot|selfie|low angle|"
                      r"high angle|from behind|from above|from below|wide shot)\b", re.I)
_FRAMINGS = ("full body shot", "full body shot", "cowboy shot", "medium shot", "low angle full body shot", "close-up portrait")
_CLOSE = re.compile(r"close[- ]up|portrait|headshot|selfie", re.I)


def compose(cfg: Config, subject: str, rng: random.Random | None = None) -> str:
    """Estilo fijo (calidad + rasgos) + pelo por defecto + encuadre + escena. El pelo y el encuadre solo se agregan si la
    escena no los define, así el LLM o quien pide la foto puede variar peinado, color y plano; lo demás queda fijo."""
    parts = [cfg.image_style]
    if cfg.image_hair and not _HAIR.search(subject):
        parts.append(cfg.image_hair)
    if cfg.image_backend == "qwen" and not _FRAMING.search(subject):
        parts.append((rng or random).choice(_FRAMINGS))
    parts.append(subject)
    return ", ".join(p.strip(" ,") for p in parts if p)


def qwen_size(cfg: Config, prompt: str) -> tuple[int, int]:
    """Tamaño fijo si QWEN_IMAGE_WIDTH/HEIGHT están definidos; si no, vertical 768x1024 (cuerpo entero) o cuadrado (primer plano)."""
    if cfg.qwen_width and cfg.qwen_height:
        return cfg.qwen_width, cfg.qwen_height
    return (768, 768) if _CLOSE.search(prompt) else (768, 1024)


class ImageGate:
    """Imágenes en curso en este proceso (chat, comando, sueños del latido). La GPU es una sola: mientras haya una, la charla
    espera (wait_idle) y el latido se salta el turno, en vez de pedirle el LLM al orquestador y pelearse por la VRAM."""

    def __init__(self) -> None:
        self.n = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def busy(self) -> bool:
        return self.n > 0

    async def __aenter__(self) -> "ImageGate":
        self.n += 1
        self._idle.clear()
        return self

    async def __aexit__(self, *exc) -> None:
        self.n -= 1
        if self.n <= 0:
            self.n = 0
            self._idle.set()

    async def wait_idle(self, timeout: float) -> bool:
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False


IMAGE_GATE = ImageGate()


def enabled(cfg: Config) -> bool:
    """¿Hay con qué generar imágenes? El backend qwen no usa workflow de ComfyUI."""
    return cfg.images_enabled and (cfg.image_backend == "qwen" or cfg.comfy_workflow.exists())


class ImageGen:
    def __init__(self, cfg: Config, transport: httpx.AsyncBaseTransport | None = None, poll: float = 2.0):
        self.cfg, self._transport, self.poll = cfg, transport, poll

    def available(self) -> bool:
        return enabled(self.cfg)

    async def _generate_qwen(self, positive: str, negative: str | None) -> bytes:
        """qwen_imgd vía el proxy del orquestador (:9190): apaga lo que haya en la GPU, enciende el servicio y
        responde con el PNG en la misma petición. Un pedido = una conexión larga (arranque en frío + ~75 s de sampleo)."""
        w, h = qwen_size(self.cfg, positive)
        body = {"prompt": positive, "width": w, "height": h}
        if negative:
            body["negative"] = negative
        url = self.cfg.qwen_url
        try:
            async with httpx.AsyncClient(timeout=self.cfg.comfy_timeout, transport=self._transport) as c:
                r = await c.post(f"{url}/generate", json=body)
        except httpx.ConnectError as e:
            raise ImageError(f"No conecto a qwen_imgd/orquestador en {url}") from e
        except httpx.TimeoutException as e:
            raise ImageError("Timeout esperando a qwen_imgd (arranque en frío o GPU ocupada)") from e
        except httpx.TransportError as e:
            raise ImageError(f"Conexión con qwen_imgd interrumpida: {e}") from e
        if r.status_code == 503:
            raise ImageError(f"GPU ocupada o VRAM insuficiente: {r.text[:200]}")
        if r.status_code != 200 or not r.content.startswith(b"\x89PNG"):
            raise ImageError(f"qwen_imgd falló ({r.status_code}): {r.text[:200]}")
        return r.content

    def _from_disk(self, prefix: str, since: float) -> bytes | None:
        """La imagen ya guardada por ComfyUI (prefijo único de esta petición). No toca el servidor ni la GPU."""
        d = self.cfg.comfy_output_dir
        if not d or not d.is_dir():
            return None
        files = sorted(d.glob(f"{prefix}_*.png"), key=lambda p: p.stat().st_mtime)
        for f in reversed(files):
            st = f.stat()
            if st.st_mtime >= since - 1 and st.st_size > 0 and time.time() - st.st_mtime > 1.0:  # ya terminó de escribirse
                return f.read_bytes()
        return None

    async def generate(self, positive: str, negative: str | None = None) -> bytes:
        async with IMAGE_GATE:
            return await self._generate(positive, negative)

    async def _generate(self, positive: str, negative: str | None = None) -> bytes:
        if self.cfg.image_backend == "qwen":
            return await self._generate_qwen(positive, self.cfg.image_negative if negative is None else negative)
        try:
            wf = json.loads(self.cfg.comfy_workflow.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise ImageError(f"No puedo leer el workflow {self.cfg.comfy_workflow}: {e}") from e
        prefix = f"agente_dream_{uuid.uuid4().hex[:8]}"  # único: permite localizar SU imagen en disco
        wf = inject(wf, positive, self.cfg.image_negative if negative is None else negative, prefix=prefix)
        url, submitted = self.cfg.comfy_url, time.time()
        async with httpx.AsyncClient(timeout=60, transport=self._transport) as c:
            try:
                r = await c.post(f"{url}/prompt", json={"prompt": wf, "client_id": f"agente-{uuid.uuid4().hex[:8]}"},
                                 timeout=self.cfg.comfy_timeout)
            except httpx.ConnectError as e:
                raise ImageError(f"No conecto a ComfyUI/orquestador en {url}") from e
            except httpx.TimeoutException as e:
                raise ImageError("Timeout esperando a ComfyUI (arranque en frío o GPU ocupada)") from e
            if r.status_code == 503:
                raise ImageError(f"GPU ocupada o VRAM insuficiente: {r.text[:200]}")
            if r.status_code != 200:
                raise ImageError(f"ComfyUI rechazó el prompt ({r.status_code}): {r.text[:200]}")
            pid = r.json().get("prompt_id")
            if not pid:
                raise ImageError("ComfyUI no devolvió prompt_id")
            deadline = time.monotonic() + self.cfg.comfy_timeout
            while time.monotonic() < deadline:
                await asyncio.sleep(self.poll)
                disk = self._from_disk(prefix, submitted)
                if disk:
                    return disk
                try:
                    h = await c.get(f"{url}/history/{pid}", timeout=15)
                except (httpx.TimeoutException, httpx.TransportError):
                    continue  # el orquestador puede estar cambiando de GPU (otro cliente pidió el LLM): seguimos y miramos el disco
                if h.status_code != 200 or pid not in h.json():
                    continue
                entry = h.json()[pid]
                if entry.get("status", {}).get("status_str") == "error":
                    raise ImageError("ComfyUI falló al generar la imagen")
                for out in entry.get("outputs", {}).values():
                    for img in out.get("images", []):
                        try:
                            v = await c.get(f"{url}/view", params={"filename": img["filename"],
                                                                   "subfolder": img.get("subfolder", ""),
                                                                   "type": img.get("type", "output")}, timeout=30)
                        except (httpx.TimeoutException, httpx.TransportError):
                            continue
                        if v.status_code == 200:
                            return v.content
        raise ImageError(f"ComfyUI tardó más de {self.cfg.comfy_timeout:.0f}s sin devolver imagen")
