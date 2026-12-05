"""Ciclo por turno (pipeline por etapas de la v1, con salida restringida para un 4B):

mensaje → estado emocional → router (JSON: herramienta + modo) → recuperar (memoria del usuario + canon del pack)
→ pensar (sin persona) → humanizar (persona + modo activo + lore del día) → [async] episodio, traza y perfil.

Modos (recall, lecture, monologue, therapy): persisten hasta que la persona pide cambiar o dice pop/stop/wake up.
Red de seguridad: si detecta malestar real, se sale de cualquier modo automáticamente.
"""
from __future__ import annotations

import asyncio
import difflib
import random
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from . import linking
from . import lore as L
from . import modes as M
from . import phrasebook as PB
from . import prompts as P
from .config import Config
from .imagegen import ImageError, ImageGen, compose as compose_image_prompt, enabled as images_enabled
from .llm import LLM, LLMError, collapse_loops, strip_think
from .rpg import RPG
from .memory.profile import Profiles
from .memory.vault import Vault
from .memory.vector import VectorMemory
from .state import StateManager
from .tools import Tools

log = logging.getLogger("agente.pipeline")
_URL = re.compile(r"https?://\S+")
LEARNINGS_PATH = "self/learnings.md"
ASPECT_PATH = "self/aspecto.md"  # rasgos propios de cada doll (editable a mano); va a la parte estable del prompt
DISTRESS = "Preocupación tierna"  # prefijo de la emoción que clasifica malestar (state.py)
SCRIPT_MODES = ("monologue", "lecture")  # modos que usan guiones como muestra de estilo
CANON_TYPES = {m: ["lore", "script"] for m in SCRIPT_MODES}
CANON_TYPES["therapy"] = ["lore", "therapy_ref"]  # técnicas de apoyo reales + canon del pack
FAST_MAX_CHARS = 140  # reply_stream(fast=True): mensajes cortos de charla sin la nota "pensar"
# reply_stream(fast=True) saltea el router salvo que el mensaje pida algo que solo él resuelve (herramienta o modo).
# En CPU el router cuesta ~3-4 s y además pisa la caché del prompt grande en llama-server.
_NEEDS_ROUTER = re.compile(
    r"https?://|\b(search|look up|google|busc|averigu|investig|news|noticia|remember|don'?t forget|recordá|recuerda|acordate|anot|"
    r"sleep|lecture|lesson|clase|monolog|recall|memor|therap|terap|story|historia|cuento)", re.I)
PUBLIC_TOOLS = ("conversation", "web_search")  # lo único que dispara un mensaje del chat público de un stream
VOICE_LEARN_DELAY = 60  # s: en voz, el aprendizaje de perfil espera a que haya silencio (no compite con el turno siguiente)
# [emocion:x][gesto:y][mirar:z], también traducidas por el 4B ([emoção:x], [olhar:y]) o sueltas ([voces]:)
_VOICE_TAG = re.compile(r"\*?\[\s*[^\W\d_]{2,12}\s*(?:[:\s][^\]\n]{0,30})?\]\s*:?\*?")  # también "[mirar derecha]"


def strip_voice_tags(text: str) -> str:
    """Quita las etiquetas de cuerpo del canal doll (no van a memoria ni a la voz)."""
    text = re.sub(r"\*?\[[^\]\n]{0,40}$", "", _VOICE_TAG.sub("", text or ""))  # etiqueta cortada al final
    return re.sub(r"[ \t]{2,}", " ", text).strip()


_REMEMBER = re.compile(r"remember|don'?t forget|keep in mind|note that|recuerd|acordate|anot", re.I)


@dataclass
class Turn:
    text: str
    note: str = ""
    tool: str = "conversation"
    mode: str = "chat"


class Agent:
    def __init__(self, cfg: Config, llm: LLM, vault: Vault, memory: VectorMemory,
                 profiles: Profiles, state: StateManager, tools: Tools):
        self.cfg, self.llm, self.vault, self.memory = cfg, llm, vault, memory
        self.P = P.for_pack(cfg.persona_pack)  # los prompts de SU pack (neutral: prompts.py; neko: + prompts_neko.py)
        self.profiles, self.state, self.tools = profiles, state, tools
        self.persona = self._load_persona()
        self.lore = L.load(cfg.persona_pack)
        self.modes_avail = M.available(cfg.persona_pack)
        # las dolls extra (data/dolls/<id>) usan el phrasebook de la principal si no tienen uno propio
        self.phrases = (PB.load(cfg.data_dir, cfg.persona_pack) or PB.load(cfg.data_dir.parent.parent, cfg.persona_pack)
                        if cfg.adult else [])
        self.mode: dict[str, str] = {}  # user_id -> modo activo
        self._bg: set[asyncio.Task] = set()
        self.last_trace: dict = {}
        self.lore_salt = ""  # cada doll extra usa su id: mismo día, otro outfit
        self.news: list[str] = []  # novedades de la biblioteca compartida (ver biblioteca.py)
        self.slot = 0  # slot de llama-server para SUS respuestas finales (cada doll el suyo; build_dolls los reparte)
        self.last_stable_chars = 0
        self._pending_learn: list[tuple] = []  # voz: textos cuyo aprendizaje de perfil espera al silencio
        self._last_voice = 0.0
        self.images = ImageGen(cfg) if images_enabled(cfg) else None
        self.rpg = RPG(vault, llm, memory)
        self.tools.owners_of = self._owners

    def _load_persona(self) -> str:
        try:
            raw = self.cfg.persona_file.read_text(encoding="utf-8")
        except OSError:
            raw = "Eres {name}, una compañera virtual cálida y curiosa."
            log.warning("No pude leer %s; uso persona mínima", self.cfg.persona_file)
        return raw.replace("{name}", self.cfg.persona_name).strip()

    def identity(self) -> str:
        """Persona para los textos sueltos (monólogo, vida, sleep). En los packs donde el personaje vive en el
        aspecto de cada doll (neko) lo incluye; en el resto es la persona sola, como siempre."""
        aspect = (self.vault.read(ASPECT_PATH) or "").strip() if getattr(self.P, "IDENTITY_WITH_ASPECT", False) else ""
        return self.persona + (self.P.ASPECT_HEADER + aspect if aspect else "")

    def _is_operator(self, user_id) -> bool:
        try:
            return int(user_id) in self.cfg.operator_ids
        except (TypeError, ValueError):
            return False

    def _owners(self, user_id) -> list[str]:
        """Dueños cuya memoria puede ver esta persona: la suya y, si es el operador, el cerebro original."""
        return [str(user_id)] + (["operator"] if self._is_operator(user_id) else [])

    # --- etapas -----------------------------------------------------------
    @staticmethod
    def _fmt_history(history: list[dict[str, str]], n: int = 4) -> str:
        return "\n".join(f"{h['role']}: {h['content'][:200]}" for h in history[-n:]) or "(sin historial)"

    async def _route(self, text: str, history: list[dict[str, str]], current: str = "chat") -> tuple[str, str, str]:
        names = ["conversation"] + self.tools.available() + (["send_image"] if self.images else [])
        props = {"tool": {"type": "string", "enum": names}, "argument": {"type": "string"}}
        required = ["tool", "argument"]
        mode_section = ""
        if self.modes_avail:
            props["mode"] = {"type": "string", "enum": ["keep", "chat", *self.modes_avail]}
            required.append("mode")
            mode_section = self.P.ROUTER_MODE.format(
                current=current, modes="\n".join(f"- {m}: {M.HINTS[m]}" for m in self.modes_avail))
        schema = {"type": "object", "properties": props, "required": required, "additionalProperties": False}
        desc = self.P.TOOL_DESC
        prompt = self.P.ROUTER.format(tools="\n".join(f"- {desc[n]}" for n in names[1:]), mode_section=mode_section,
                                 history=self._fmt_history(history), text=text[:600])
        try:
            r = await self.llm.json_chat([{"role": "user", "content": prompt}], schema, max_tokens=90)
            tool, arg = str(r.get("tool", "conversation")), str(r.get("argument", ""))
            mode = str(r.get("mode", "keep"))
            if mode not in ("keep", "chat", *self.modes_avail):
                mode = "keep"
            if tool == "remember" and not _REMEMBER.search(text):
                tool = "conversation"  # el 4B lo elige de más: solo si la persona pide recordar algo
            if tool in names:
                # una herramienta sin argumento es un falso positivo del router: se charla normal
                return (tool, arg, mode) if tool == "conversation" or arg.strip() else ("conversation", "", mode)
        except LLMError as e:
            log.info("Router degradado a heurística: %s", e)
        m = _URL.search(text)
        return ("read_url", m.group(0), "keep") if m else ("conversation", "", "keep")

    async def _send_image(self, arg: str, text: str) -> tuple[str, bytes | None]:
        """Genera una imagen real con ComfyUI para el turno de chat (no el latido). Sale rápido y con un
        [DATO EXTERNO] honesto si falla o se bloquea: nunca se le dice al LLM que "ya la mandó" si no es así."""
        arg = arg.strip()[:300] or "a selfie"
        if PB.BLOCK.search(arg + " " + text):
            return "No se generó ninguna imagen (pedido bloqueado por seguridad). No prometas haberla mandado.", None
        try:
            image = await self.images.generate(compose_image_prompt(self.cfg, arg))
        except ImageError as e:
            log.warning("send_image falló: %s", e)
            return f"No se pudo generar la imagen ahora ({e}). No digas que la mandaste; explicá que no salió.", None
        path = self.vault.write_bytes(f"episodes/attachments/{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.png", image)
        return f"Imagen real generada y adjunta a tu respuesta ({arg}); podés describirla brevemente.", image

    async def draw(self, prompt: str) -> bytes:
        """Imagen directa (comando `image`): sin router ni LLM. Mismo filtro de seguridad y misma composición de estilo que la
        herramienta send_image. Lanza ImageError con un mensaje legible si no se puede."""
        prompt = " ".join(prompt.split())[:1200]
        if not self.images:
            raise ImageError("las imágenes están desactivadas")
        if not prompt:
            raise ImageError("falta el prompt")
        if PB.BLOCK.search(prompt):
            raise ImageError("pedido bloqueado por seguridad")
        self.state.s.last_interaction = time.time()
        try:
            image = await self.images.generate(compose_image_prompt(self.cfg, prompt))
        finally:
            self.state.s.last_interaction = time.time()  # el latido espera 2 min más tras terminar
        self.vault.write_bytes(f"episodes/attachments/{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.png", image)
        return image

    async def _think(self, user: str, text: str, history, facts: str, memories: str, tool_out: str,
                     canon: list[str] | None = None) -> str:
        prompt = self.P.THINK.format(canon="\n".join(f"- {c}" for c in (canon or [])) or "(nada)", facts=facts or "(nada aún)", memories=memories or "(nada relevante)",
                                tool=tool_out or "(sin herramienta)", history=self._fmt_history(history),
                                user=user, text=text[:800], note_lang=self.P.NOTE_LANG.get(self.cfg.language, "English"))
        try:
            return await self.llm.chat([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=220)
        except LLMError as e:
            log.info("Sin nota interna: %s", e)  # degradación: se responde sin ella
            return ""

    def _chispa(self) -> str:
        """Una semilla al azar para una idea emergente: una chispa (secreto, plan, sueño, teoría...) sobre algo suelto
        del lore o de los temas. Cada vez distinta."""
        cosas = [x for v in self.lore.values() for x in v] + list(self.P.FRIEND_TOPICS)
        cosa = random.choice(cosas) if cosas else "your day"
        return random.choice(self.P.SPARKS).format(cosa=cosa.rstrip("."))

    def _system(self, user: str, note: str, mode: str, canon: list[str], voice_block: str = "") -> str:
        """Persona (+ modo + reglas de voz de la doll) primero y ESTABLE; después lo que cambia en cada turno (estado,
        canon, muestras, nota). self.last_stable_chars marca el corte: el LLM ceba su slot hasta ahí (caché)."""
        base, mood, emotion = self.state.layers()
        extra = L.render(L.daily(self.lore, salt=self.lore_salt), mode)
        if canon:
            label = ("Real supportive technique relevant now — use the parts that fit, "
                    "translate into your own plain warm words, never quote or list it like a manual:"
                    if mode == "therapy" else "Your canon relevant now (stay consistent with it):")
            extra += label + "\n" + "\n".join(f"- {c}" for c in canon) + "\n"
        if self.phrases and mode in ("chat", "recall", "fusion"):
            extra += ("Style samples — borrow the tone, vary them, never repeat verbatim:\n") + "\n".join(
                f"- {s}" for s in PB.sample(self.phrases, 5)) + "\n"
        learn = (self.vault.read(LEARNINGS_PATH) or "").strip()
        if learn:
            extra += "Things you've been learning:\n" + "\n".join(learn.splitlines()[-6:]) + "\n"
        if self.news:  # biblioteca compartida: lo que leyeron ella y las otras dolls (para sacar el tema)
            extra += self.P.NEWS_HEADER + "\n".join(f"- {n}" for n in self.news) + "\n"
        system = self.persona
        aspect = (self.vault.read(ASPECT_PATH) or "").strip()
        if aspect:  # lo que hace distinta a ESTA doll (mismo SO, otra trayectoria): parte estable del prompt
            system += self.P.ASPECT_HEADER + aspect
        if mode != "chat":
            system += "\n\n" + M.block(self.cfg.persona_pack, mode)
        system += voice_block
        self.last_stable_chars = len(system)
        voice_check = self.P.VOICE_CHECK.get(self.cfg.language, self.P.VOICE_CHECK["en"])
        return system + self.P.HUMANIZE_STATE.format(
            base=base, mood=mood, emotion=emotion, learnings=extra, note=note or "(ninguna)", user=user,
            lang_rule=self.P.LANG_RULE.get(self.cfg.language, self.P.LANG_RULE["en"]),
            length_rule=self.P.LENGTH["chat"] if mode == "chat" else self.P.LENGTH["long"], voice_check=voice_check)

    @staticmethod
    def _same(a: str, b: str) -> bool:
        norm = lambda t: re.sub(r"\W+", " ", t).lower().strip()  # noqa: E731
        a, b = norm(a), norm(b)
        # copia casi literal, o mismo arranque (el 4B reabre siempre con la misma acotación) + gran parecido global
        return (difflib.SequenceMatcher(None, a, b).ratio() > 0.9
                or (a[:60] == b[:60] and difflib.SequenceMatcher(None, a, b).ratio() > 0.6))

    @staticmethod
    def _degenerate(text: str) -> bool:
        """True si la respuesta es basura de markdown suelta (p. ej. un '**' colgado, sin ninguna letra/número)."""
        return not re.search(r"\w", text)

    # --- modos ------------------------------------------------------------
    def _update_mode(self, uid: str, text: str, routed: str) -> str:
        """Devuelve el modo efectivo del turno y actualiza el estado por usuario."""
        cur = self.mode.get(uid, "chat")
        if self.modes_avail and M.is_exit(text):
            self.mode.pop(uid, None)
            return "chat"
        if routed == "chat":
            self.mode.pop(uid, None)
            cur = "chat"
        elif routed != "keep":
            self.mode[uid] = cur = routed
        if cur != "chat" and self.state.s.last_emotion.startswith(DISTRESS):
            self.mode.pop(uid, None)  # malestar real: se sale de CUALQUIER modo y se apoya
            cur = "chat"
        return cur

    # --- API pública ------------------------------------------------------
    async def reply(self, user_id: int | str, user_name: str, text: str,
                    history: list[dict[str, str]], channel_id: int | None = None,
                    mentioned: dict[str, str] | None = None) -> str:
        """mentioned: {user_id: nombre} de otras personas mencionadas en el mensaje (canal compartido) — su
        memoria/perfil también se trae, no solo la de quien escribe (así aprovecha el contexto del canal)."""
        t0 = time.perf_counter()
        emotion = self.state.on_message(text, user_id, channel_id)
        exiting = bool(self.modes_avail) and M.is_exit(text)  # pop/stop/wake up se respetan SIEMPRE
        c = await self._prepare(user_id, user_name, text, history, mentioned, emotion, exiting, t0)
        messages, system, max_tokens = c["messages"], c["system"], c["max_tokens"]
        answer = collapse_loops(await self.llm.chat(messages, temperature=0.8, max_tokens=max_tokens, anti_loop=True, main=True))
        recent = [h["content"] for h in reversed(history) if h["role"] == "assistant"][:3]
        if answer and self._degenerate(answer):
            # el 4B a veces suelta basura de markdown (un "**" colgado, sin texto real): se regenera una vez
            log.info("Respuesta degenerada (%r): regenerando", answer[:20])
            answer = collapse_loops(await self.llm.chat(messages, temperature=0.9, max_tokens=max_tokens, anti_loop=True, main=True))
        if answer and any(self._same(answer, r) for r in recent):
            # el 4B a veces copia su respuesta anterior: se regenera una vez, más suelta y con aviso explícito
            log.info("Respuesta repetida: regenerando")
            messages[0] = {"role": "system", "content": system + self.P.NO_REPEAT}
            answer = collapse_loops(await self.llm.chat(messages, temperature=1.0, max_tokens=max_tokens, anti_loop=True, main=True))
        if self._degenerate(answer):
            answer = "..."
        answer = answer or "..."
        self._finish(c, answer)
        return answer

    async def reply_stream(self, user_id: int | str, user_name: str, text: str,
                           history: list[dict[str, str]], *, voice: dict | None = None, fast: bool = False,
                           mentioned: dict[str, str] | None = None, friend: bool = False, tema: str = "",
                           postura: str = "", public: bool = False, vr: dict | None = None):
        """Como reply() pero para la voz de una doll: router, recuperar y pensar igual, y SOLO la etapa final en
        streaming. Cede eventos (dict):
          {"type": "reaction", ...}  enseguida, antes de llamar al LLM: emoción transitoria del mensaje + capas
          {"type": "context", ...}   tras router+pensar: modo, herramienta y tiempos
          {"type": "delta", "text"}  trozos de la respuesta a medida que salen
          {"type": "done", ...}      texto completo (con etiquetas) y limpio (sin etiquetas: el que va a memoria)
        voice: {"emociones": [...], "gestos": [...], "mirar": [...], "cuerpo": "..."} pide las etiquetas
        [emocion:x][gesto:y][mirar:z] (solo en este canal: Discord y la TUI no las ven).
        fast: en charla corta sin herramienta ni modo se saltea la nota "pensar" (una llamada menos al LLM).
        public: el mensaje viene del chat público de un stream (no de la operadora): solo puede disparar PUBLIC_TOOLS
        (nunca read_url: abrir una URL que pega un espectador le mostraría tu IP a su servidor) y no arma perfil.
        Sin reintentos por respuesta degenerada/repetida: lo ya dicho en voz alta no se puede des-decir."""
        t0 = time.perf_counter()
        emotion = self.state.on_message(text, user_id, None)
        exiting = bool(self.modes_avail) and M.is_exit(text)
        base, mood, _ = self.state.layers()
        yield {"type": "reaction", "emotion": emotion, "base": base, "mood": mood,
               "need": self.state.dominant_need(), "energy": round(self.state.s.energy),
               "mode": self.mode.get(str(user_id), "chat"), "exiting": exiting}
        c = await self._prepare(user_id, user_name, text, history, mentioned, emotion, exiting, t0,
                                voice=voice, fast=fast, friend=friend, tema=tema, postura=postura, public=public,
                                vr=vr)
        yield {"type": "context", "mode": c["mode"], "tool": c["tool"], "thought": bool(c["note"]),
               "secs": {"router": round(c["t1"] - t0, 2), "retrieve+think": round(c["t2"] - c["t1"], 2)}}
        parts: list[str] = []
        first = None
        recent = self._recent_lines(history) + ([text] if friend else [])
        async for chunk in self._stream_guarded(c["messages"], temperature=0.8, max_tokens=c["max_tokens"],
                                                recent=recent, prime_chars=c["stable_chars"]):
            first = first or time.perf_counter()
            parts.append(chunk)
            yield {"type": "delta", "text": chunk}
        answer = collapse_loops(strip_think("".join(parts)))
        clean = strip_voice_tags(answer)
        if self._degenerate(clean):
            answer = clean = "..."
        self._finish(c, clean)
        secs = {k: round(v, 2) for k, v in self.last_trace["secs"].items()}
        tm = self.llm.last_timings
        yield {"type": "done", "text": answer, "clean": clean, "mode": c["mode"],
               "secs": {**secs, "first_token": round((first or time.perf_counter()) - c["t2"], 2)},
               "cache": {"reused": tm.get("cache_n"), "processed": tm.get("prompt_n"),
                         "prompt_s": round(tm.get("prompt_ms", 0) / 1000, 2)}}

    def _turno_espontaneo(self, kind: str, lang: str) -> str:
        """El mensaje del turno espontáneo: la promo y el idioma elegido van acá (el 9B obedece más que al sistema)."""
        if kind == "promo" and getattr(self.P, "PROMO_TURN", None):
            return self.P.PROMO_TURN.get(lang or "es", self.P.PROMO_TURN["es"])
        return getattr(self.P, "TURN_LANG_USER", {}).get(lang, self.P.SPONTANEOUS_TURN)

    async def spontaneous_stream(self, kind: str, user_name: str, history: list[dict[str, str]], *,
                                 voice: dict | None = None, other: str = "", topic: str = "", vr: dict | None = None):
        """Habla sin que le escriban (silencios, charla entre dolls, consola). Mismos eventos que reply_stream pero
        sin router ni memoria: no es algo que la persona dijo. Usa el slot cebado de la doll (rápido)."""
        t0 = time.perf_counter()
        instr = self.P.SPONTANEOUS.get(kind, self.P.SPONTANEOUS["pensamiento"]).format(
            other=other or "the other doll", user=user_name, topic=topic or random.choice(self.P.FRIEND_TOPICS),
            chispa=self._chispa())
        base, mood, emotion = self.state.layers()
        yield {"type": "reaction", "emotion": emotion, "base": base, "mood": mood, "need": self.state.dominant_need(),
               "energy": round(self.state.s.energy), "mode": "chat", "exiting": False, "spontaneous": kind}
        voice_block = self.P.DOLL_VOICE.format(
            body=voice.get("cuerpo") or "your doll body", emociones=", ".join(voice.get("emociones", [])),
            gestos=", ".join(voice.get("gestos", [])), mirar=", ".join(voice.get("mirar", []))) if voice else ""
        system = self._system(user_name, "", "chat", [], voice_block) + (self.P.DOLL_VOICE_SHORT if voice else "")
        lang = self.P.LANG_NAMES.get(str((voice or {}).get("idioma", "")))
        if lang:
            system += self.P.DOLL_VOICE_LANG.format(lang=lang)
        turno_lang = getattr(self.P, "TURN_LANG", {}).get(str((voice or {}).get("idioma_turno", "")))
        # la consigna va al sistema (al final, la parte variable): como mensaje de "usuario" el 4B la leía en voz alta
        if kind in ("a_la_otra", "tema") and other:
            system += self.P.DOLL_FRIEND_TALK.format(other=other)
        if topic:  # lo que tenga en memoria/biblioteca sobre el tema, para arrancar con algo propio
            try:
                hits = await self.memory.search(topic, ["operator"], limit=3, types=["doc", "thought", "episode"])
                if hits:
                    system += "\nWhat you know about it:\n" + "\n".join(f"- {h.text[:300]}" for h in hits)
            except Exception as e:  # noqa: BLE001
                log.info("sin memoria para el tema: %s", e)
        if kind == "tele" and vr and vr.get("video"):  # el turno de la tele sí necesita saber qué video es
            system += self.P.DOLL_TELE.format(user=str(vr.get("nombre") or user_name), video=str(vr["video"])[:120])
        system += "\n\nWHAT TO DO NOW (a stage direction for you — never say it or mention it): " + instr.strip("()")
        if turno_lang:  # idioma de este turno (es/en/ja): al final, para que mande sobre la regla fija de español
            system += turno_lang
        messages = [{"role": "system", "content": system}, *history[-self.cfg.history_limit:],
                    {"role": "user", "content": self._turno_espontaneo(kind, str((voice or {}).get("idioma_turno", "")))}]
        t2 = time.perf_counter()
        yield {"type": "context", "mode": "chat", "tool": "spontaneous", "thought": False,
               "secs": {"router": 0.0, "retrieve+think": round(t2 - t0, 2)}}
        parts: list[str] = []
        async for chunk in self._stream_guarded(messages, temperature=0.95, max_tokens=110,
                                                recent=self._recent_lines(history), prime_chars=self.last_stable_chars):
            parts.append(chunk)
            yield {"type": "delta", "text": chunk}
        answer = collapse_loops(strip_think("".join(parts)))
        clean = strip_voice_tags(answer)
        if self._degenerate(clean):
            answer = clean = "..."
        self.state.s.last_interaction = time.time()
        yield {"type": "done", "text": answer, "clean": clean, "mode": "chat",
               "secs": {"total": round(time.perf_counter() - t0, 2)}, "cache": {}}

    @staticmethod
    def _recent_lines(history: list[dict[str, str]], n: int = 6) -> list[str]:
        """Lo último que se dijo en la sala (suyo y de la otra doll, sin el prefijo [Nombre]): contra esto se mide el eco."""
        return [re.sub(r"^\[[^\]]{1,30}\]\s*", "", h["content"]) for h in history[-n:]
                if h["role"] == "assistant" or h["content"].startswith("[")]

    def _echo(self, probe: str, recent: list[str]) -> bool:
        """True si el comienzo de la respuesta copia algo recién dicho (el 4B tiende a repetir la última línea)."""
        norm = lambda t: re.sub(r"\W+", " ", strip_voice_tags(t)).lower().strip()  # noqa: E731
        p = norm(probe)
        if len(p) < 12:
            return False
        for r in recent:
            rn = norm(r)
            if p[:40] in rn or difflib.SequenceMatcher(None, p, rn[:len(p) + 20]).ratio() > 0.72:
                return True
        return False

    async def _stream_guarded(self, messages, *, temperature: float, max_tokens: int, recent: list[str],
                              prime_chars: int = 0):
        """Streaming con freno de eco: retiene el comienzo hasta la primera frase; si copia algo recién dicho, corta
        y regenera UNA vez (más temperatura y aviso NO_REPEAT) antes de que se diga nada en voz alta."""
        for intento in (0, 1):
            held, released, eco = "", False, False
            gen = self.llm.chat_stream(messages, temperature=temperature, max_tokens=max_tokens, anti_loop=True,
                                       slot=self.slot, prime_chars=prime_chars)
            try:
                async for chunk in gen:
                    if released:
                        yield chunk
                        continue
                    held += chunk
                    probe = strip_voice_tags(held)
                    if len(probe) >= 90 or (len(probe) >= 20 and re.search(r"[.!?…~](\s|$)", probe)):
                        if intento == 0 and recent and self._echo(probe, recent):
                            eco = True
                            break
                        released = True
                        yield held
            finally:
                await gen.aclose()
            if not eco:
                if not released and held:
                    yield held
                return
            log.info("Eco (%r): regenerando", held[:60])
            messages = [{"role": "system", "content": messages[0]["content"] + self.P.NO_REPEAT}, *messages[1:]]
            temperature = min(1.1, temperature + 0.25)

    def _finish(self, c: dict, answer: str) -> None:
        """Traza + tareas de fondo (episodio, perfil). `answer` es el texto que queda en memoria."""
        self.last_trace = {
            "emotion": c["emotion"], "layers": self.state.layers(), "need": self.state.dominant_need(),
            "mode": c["mode"], "router": (c["tool"], c["arg"]), "tool_out": c["tool_out"][:300], "facts": c["facts"],
            "memories": [(round(h.score, 2), h.type, h.text[:120]) for h in c["hits"]],
            "canon": [x[:100] for x in c["canon"]], "note": c["note"], "system_chars": len(c["system"]),
            "system": c["system"], "image": c["image"],
            "secs": {"router": c["t1"] - c["t0"], "retrieve+think": c["t2"] - c["t1"],
                     "answer": time.perf_counter() - c["t2"]}}
        self._spawn(self._after_turn(c["user_id"], c["user_name"], Turn(c["text"], c["note"], c["tool"], c["mode"]),
                                     answer, learn_delay=VOICE_LEARN_DELAY if c.get("voice") else 0,
                                     learn=not c.get("public")))

    async def _prepare(self, user_id, user_name: str, text: str, history: list[dict[str, str]],
                       mentioned: dict[str, str] | None, emotion: str, exiting: bool, t0: float,
                       *, voice: dict | None = None, fast: bool = False, friend: bool = False,
                       tema: str = "", postura: str = "", public: bool = False, vr: dict | None = None) -> dict:
        """Router → herramienta → recuperar → pensar → prompt. Devuelve lo que necesita la etapa final."""
        uid = str(user_id)
        mentioned = {str(k): v for k, v in (mentioned or {}).items() if str(k) != uid}
        if exiting:
            tool, arg, routed = "conversation", "", "chat"
        elif friend or (fast and self.mode.get(uid, "chat") == "chat" and not _NEEDS_ROUTER.search(text)):
            tool, arg, routed = "conversation", "", "keep"
        else:
            tool, arg, routed = await self._route(text, history, self.mode.get(uid, "chat"))
        if public and tool not in PUBLIC_TOOLS:
            tool, arg = "conversation", ""
        mode = self._update_mode(uid, text, routed)
        t1 = time.perf_counter()
        image_bytes = None
        if tool == "send_image":
            tool_out, image_bytes = await self._send_image(arg, text)
        elif tool != "conversation":
            tool_out = await self.tools.run(tool, arg, user_id, text)
        else:
            tool_out = ""
        owners = self._owners(user_id) + [m for m in mentioned if m not in self._owners(user_id)]
        query = f"{tema} {text}" if tema else text  # charla con tema: trae lo que leyeron/recuerdan de ESO
        try:
            hits = [h for h in await self.memory.search(query, owners, limit=8)
                    if h.type not in ("lore", "script") and h.sim >= self.cfg.min_sim][:5]
            canon = ([h.text[:350] for h in await self.memory.search(
                f"{mode} {text}" if mode != "chat" else text, None, limit=3,
                types=CANON_TYPES.get(mode, ["lore"]))]
                if self.modes_avail else [])
        except Exception as e:  # noqa: BLE001  (memoria caída no detiene la charla)
            log.warning("Memoria no disponible: %s", e)
            hits, canon = [], []
        memories = "\n".join(f"- {h.text[:300]}" for h in hits)
        facts = self.profiles.facts_text(user_id)
        if self._is_operator(user_id):
            facts = (facts + "\n" + self.profiles.facts_text("operator")).strip()
        for muid, mname in mentioned.items():
            mfacts = self.profiles.facts_text(muid)
            if mfacts:
                facts = (facts + f"\n(sobre {mname}, mencionada/o en el canal):\n{mfacts}").strip()
        note = ""
        if exiting:
            note = self.P.NOTE_EXIT
        elif emotion.startswith(DISTRESS):
            note = self.P.NOTE_DISTRESS  # prioriza apoyar sobre el personaje (regla dura de la persona)
        elif friend or (fast and mode == "chat" and tool == "conversation" and len(text) <= FAST_MAX_CHARS):
            pass  # voz, charla corta: sin nota interna (ahorra una llamada entera al LLM)
        elif mode not in M.NO_THINK_NOTE:
            note = await self._think(user_name, text, history, facts, memories, tool_out, canon)
        t2 = time.perf_counter()
        voice_block = self.P.DOLL_VOICE.format(
            body=voice.get("cuerpo") or "your doll body",
            emociones=", ".join(voice.get("emociones", [])), gestos=", ".join(voice.get("gestos", [])),
            mirar=", ".join(voice.get("mirar", []))) if voice else ""
        system = self._system(user_name, note, mode, canon, voice_block)
        if memories and not note:  # sin nota "pensar" (voz rápida, charla entre dolls) los recuerdos van directo
            system += "\nThings you remember or read that may matter now (use them in your own words):\n" + memories
        if friend:  # le habla otra doll (su co-conductora), no la persona
            system += self.P.DOLL_FRIEND.format(other=user_name)
            if tema:
                system += self.P.DOLL_TOPIC.format(tema=tema)
            if postura in self.P.STANCES:  # réplica: seguirle el tema, contradecir, repreguntar o debatir
                system += "\nHOW TO ANSWER HER NOW: " + self.P.STANCES[postura]
            if not tema and random.random() < 0.2:  # a veces se van por las ramas: menos predecibles
                system += self.P.SPARK_TANGENT.format(chispa=self._chispa())
            if voice:
                voice = {**voice, "max_tokens": min(int(voice.get("max_tokens", 160)), 110)}
        if public:
            system += self.P.DOLL_PUBLIC.format(user=user_name)
        elif not friend and self._is_operator(user_id):
            system += self.P.DOLL_OPERATOR.format(user=user_name)
        if voice:
            if mode == "chat":
                system += self.P.DOLL_VOICE_SHORT
            lang = self.P.LANG_NAMES.get(str(voice.get("idioma", "")))
            if lang:
                system += self.P.DOLL_VOICE_LANG.format(lang=lang)
        actual = f"[{user_name} · chat] {text}" if public else text   # firmado igual que en el historial (doll_serve.view)
        messages = [{"role": "system", "content": system}, *history[-self.cfg.history_limit:],
                    {"role": "user", "content": actual}]
        return {"user_id": user_id, "user_name": user_name, "text": text, "emotion": emotion, "tool": tool,
                "arg": arg, "mode": mode, "tool_out": tool_out, "image": image_bytes, "hits": hits, "canon": canon,
                "facts": facts, "note": note, "system": system, "messages": messages,
                "max_tokens": (min(M.MAX_TOKENS.get(mode, 400), int(voice.get("max_tokens", 160)))
                               if voice and mode == "chat" else M.MAX_TOKENS.get(mode, 400)),
                "voice": bool(voice), "public": public, "stable_chars": self.last_stable_chars, "t0": t0, "t1": t1, "t2": t2}

    async def _after_turn(self, user_id, user_name: str, turn: Turn, answer: str, learn_delay: float = 0,
                          learn: bool = True) -> None:
        if str(user_id).startswith("doll:"):  # la firma "[Nombre]" es para el LLM; en memoria ya figura quién habló
            turn = Turn(re.sub(r"^\[[^\]]{1,30}\]\s*", "", turn.text), turn.note, turn.tool, turn.mode)
        try:
            if len(turn.text) > 15:
                path = self.vault.write_event(
                    "episode", f"**{user_name}:** {turn.text}\n\n**{self.cfg.persona_name}:** {answer}",
                    user_id=user_id, title=turn.text[:30], meta={"tool": turn.tool, "mode": turn.mode})
                await self.memory.add(f"{user_name} dijo: {turn.text}",
                                      type="episode", user_id=user_id, vault_path=path)
                await linking.link_related(self.vault, self.memory, path,
                                           f"{turn.text}\n{answer}"[:1500], self._owners(user_id))
            if turn.note:
                self.vault.write_event("thought", f"Pregunta: {turn.text}\n\nNota: {turn.note}",
                                       user_id=user_id, title="traza", meta={"stage": "think"})
            lang = self.P.NOTE_LANG.get(self.cfg.language, "English")
            if not learn:  # espectador del chat público: queda el episodio, no se le arma perfil
                pass
            elif learn_delay:
                # voz: se acumula y se aprende cuando hay `learn_delay` s de silencio (el último turno lo dispara)
                self._pending_learn.append((user_id, user_name, turn.text))
                self._last_voice = mine = time.monotonic()
                await asyncio.sleep(learn_delay)
                if self._last_voice == mine:
                    pending, self._pending_learn = self._pending_learn, []
                    for uid, uname, text in pending:
                        await self.profiles.learn(self.llm, uid, uname, text, lang)
            else:
                await self.profiles.learn(self.llm, user_id, user_name, turn.text, lang)
            self.state.save()
        except Exception as e:  # noqa: BLE001
            log.warning("Post-turno falló: %s", e)

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def drain(self) -> None:
        """Espera las tareas de fondo (tests y apagado limpio)."""
        if self._bg:
            await asyncio.gather(*self._bg, return_exceptions=True)
