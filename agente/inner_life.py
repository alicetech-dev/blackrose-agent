"""Latido único: la vida interior autónoma (a lo v1, con acciones reales) y las notas que deja en su bóveda.

reflect   · pregunta → recuerdos → síntesis (rol deep) → pensamiento en thoughts/ + aprendizaje acotado
dream     · idea → prompt de imagen → ComfyUI (vía orquestador) → dreams/<nota>.md con la imagen incrustada (![[...]])
research  · consulta → búsqueda web real → lee páginas → resumen en research/ + memoria compartida
monologue · monólogo en su voz sobre un tema → monologues/
lore      · recuerdo inventado del mundo del pack, coherente con el canon (solo packs con lore)
engage    · mensaje espontáneo (SPEAK/SILENCE + presupuesto diario + horas de silencio)
digest    · resumen diario de madrugada

Lo suyo (pensamientos, sueños, monólogos) tiene dueño 'operator': solo lo recupera el operador. Solo se usan para
inspirarse los episodios del operador, nunca los de otros usuarios. Las investigaciones web son documentos compartidos.
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from datetime import date, datetime
from typing import Awaitable, Callable

from . import linking
from . import modes as M
from . import phrasebook as PB
from . import tagging
from . import websearch
from .imagegen import IMAGE_GATE, ImageError, ImageGen, compose as compose_image_prompt, enabled as images_enabled
from .llm import LLMError
from .memory.vault import slug
from .pipeline import LEARNINGS_PATH, Agent
from .reindex import parse_note
from .tools import fetch_text

log = logging.getLogger("agente.heartbeat")
MAX_LEARNINGS = 30
Send = Callable[[int, str], Awaitable[None]]
IMPULSES = ("reflect", "dream", "research", "monologue", "lore", "engage", "digest")
_REFUSALS = ("URL inválida", "Esa dirección", "No ", "Demasiadas")


class Heartbeat:
    def __init__(self, agent: Agent, send: Send | None = None, notify: Callable[[str], None] | None = None):
        self.a, self.send, self.notify = agent, send, notify
        self.images = ImageGen(agent.cfg) if images_enabled(agent.cfg) else None
        self.last_result: dict = {}
        self._digest_day = ""

    # --- selección ---------------------------------------------------------
    def in_quiet_hours(self, hour: int) -> bool:
        a, b = self.a.cfg.quiet_hours
        if a == b:
            return False
        return a <= hour < b if a < b else (hour >= a or hour < b)

    def choose(self, now: datetime | None = None) -> str:
        now = now or datetime.now()
        if 3 <= now.hour < 6 and self._digest_day != date.today().isoformat():
            return "digest"
        w = {"reflect": 25.0, "monologue": 10.0}
        if self.a.lore:
            w["lore"] = 15.0
        if self.images:
            w["dream"] = 15.0
        if self.a.tools.has("web_search"):
            w["research"] = 30.0
        if self.a.profiles.known_users(3) and not self.in_quiet_hours(now.hour):
            w["engage"] = 25.0
        need = self.a.state.dominant_need()
        if need in ("VALIDACION", "CONEXION") and "engage" in w:
            w["engage"] *= 3
        if need == "CURIOSIDAD" and "research" in w:
            w["research"] *= 2
        return random.choices(list(w), weights=list(w.values()))[0]

    # --- bucle ---------------------------------------------------------------
    async def run(self) -> None:
        await asyncio.sleep(60)
        while True:
            try:
                await self.tick_once()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  (el latido nunca muere)
                log.warning("Latido falló: %s", e)
            await asyncio.sleep(max(1, self.a.cfg.heartbeat_minutes) * 60)

    async def tick_once(self, impulse: str | None = None, arg: str | None = None, force: bool = False) -> str:
        st = self.a.state
        st.tick()
        if not force and time.time() - st.s.last_interaction < 120:
            return "skip:usuario_activo"  # no compite por la GPU con una charla en curso
        if not force and IMAGE_GATE.busy:
            return "skip:imagen_en_curso"  # ni con una imagen (la GPU es una sola)
        impulse = impulse or self.choose()
        if impulse not in IMPULSES:
            return f"skip:impulso_desconocido({impulse})"
        log.info("Latido: %s (necesidad=%s)", impulse, st.dominant_need())
        self.last_result = {}
        try:
            result = await getattr(self, f"_{impulse}")(arg)
        except LLMError as e:
            result = f"skip:llm({e})"
        except Exception as e:  # noqa: BLE001
            log.exception("Impulso %s falló", impulse)
            result = f"skip:error({type(e).__name__}: {e})"
        st.save()
        out = f"{impulse}:{result}"
        if self.notify and not str(result).startswith("skip"):
            self.notify(out)
        return out

    # --- material ---------------------------------------------------------------
    def _operator_episodes(self, n: int = 6) -> list[str]:
        """Últimos episodios del operador (nunca de otros usuarios)."""
        ops = {str(i) for i in self.a.cfg.operator_ids}
        out = []
        for rel in reversed(self.a.vault.list("episodes")[-60:]):
            meta, body = parse_note(self.a.vault.read(rel) or "")
            if meta.get("user_id") in ops and body:
                out.append(body)
            if len(out) >= n:
                break
        return list(reversed(out))

    def _material(self) -> str:
        eps = "\n---\n".join(self._operator_episodes(4))
        thoughts = self.a.vault.recent("thoughts", 2)
        return ((eps + "\n---\n" + "\n".join(t[:400] for t in thoughts)).strip() or "(nothing yet: dream freely)")[-1800:]

    def _result(self, impulse: str, note: str, text: str = "", image: str | None = None, status: str = "") -> str:
        self.last_result = {"impulse": impulse, "note": note, "text": text, "image": image, "status": status}
        return note + (f" (image {status})" if status else "")

    # --- impulsos ------------------------------------------------------------
    async def _reflect(self, arg: str | None = None) -> str:
        a = self.a
        recent = "\n---\n".join(self._operator_episodes(6))[-2500:]
        if not recent and not arg:
            return "sin_material"
        q = arg or await a.llm.chat([{"role": "user", "content": self.a.P.REFLECT_QUESTION.format(
            name=a.cfg.persona_name, recent=recent, lang=self.a.P.NOTE_LANG.get(a.cfg.language, "English"))}], temperature=0.9, max_tokens=80)
        hits = await a.memory.search(q, ["operator"], limit=5)
        thought = await a.llm.chat(
            [{"role": "user", "content": self.a.P.REFLECT_SYNTH.format(
                name=a.cfg.persona_name, question=q, memories="\n".join(f"- {h.text[:250]}" for h in hits) or "(nada)")}],
            role="deep", temperature=0.85, max_tokens=900, thinking=a.cfg.deep_thinking)
        if not thought and a.cfg.deep_thinking:  # el razonamiento se comió el presupuesto: reintento directo
            thought = await a.llm.chat(
                [{"role": "user", "content": self.a.P.REFLECT_SYNTH.format(
                    name=a.cfg.persona_name, question=q, memories="\n".join(f"- {h.text[:250]}" for h in hits) or "(nada)")}],
                role="deep", temperature=0.85, max_tokens=900, thinking=False)
        if not thought:
            return "vacío"
        path = a.vault.write_event("thought", f"# Autonomous thought\n\n**Trigger:** {q}\n\n---\n\n{thought}",
                                   user_id="operator", title=q[:30], meta={"impulse": "reflect"})
        await a.memory.add(thought, type="thought", user_id="operator", vault_path=path)
        await linking.link_related(a.vault, a.memory, path, thought, ["operator"])
        try:
            r = await a.llm.json_chat([{"role": "user", "content": self.a.P.LEARNING.format(thought=thought[:1200])}],
                                      self.a.P.LEARNING_SCHEMA, max_tokens=80)
            self._add_learning(str(r.get("learning", "")).strip())
        except LLMError:
            pass
        a.state.s.curiosity = max(0.0, a.state.s.curiosity - 15)
        return self._result("reflect", path, thought)

    def _add_learning(self, line: str) -> None:
        if len(line) < 10:
            return
        a = self.a
        lines = [l for l in (a.vault.read(LEARNINGS_PATH) or "").splitlines() if l.strip()]
        if line in lines:
            return
        a.vault.write(LEARNINGS_PATH, "\n".join((lines + [line])[-MAX_LEARNINGS:]) + "\n")

    async def _dream(self, arg: str | None = None) -> str:
        a = self.a
        if not arg:
            retried = await self._retry_pending_dream()
            if retried:
                return retried
        data = await a.llm.json_chat(
            [{"role": "user", "content": self.a.P.DREAM.format(name=a.cfg.persona_name, material=(arg or self._material())[:1500],
                                                    image_format=self.a.P.IMAGE_FORMAT.get(a.cfg.image_backend, self.a.P.IMAGE_FORMAT["comfy"]))}],
            self.a.P.DREAM_SCHEMA, max_tokens=320, temperature=0.9)
        title = " ".join(str(data.get("title", "dream")).split())[:60] or "dream"
        prompt = " ".join(str(data.get("image_prompt", "")).split())
        caption = " ".join(str(data.get("caption", "")).split())
        if not prompt:
            return "vacío"
        stem = f"{datetime.now():%Y%m%d_%H%M%S}_{slug(title)}"
        img_rel, status, err = f"dreams/attachments/{stem}.png", "none", ""
        if PB.BLOCK.search(prompt + " " + title):
            status = "blocked"  # salvaguarda: términos de menores en el prompt -> no se genera imagen
        elif self.images:
            try:
                a.vault.write_bytes(img_rel, await self.images.generate(compose_image_prompt(a.cfg, prompt)))
                status = "ok"
            except ImageError as e:
                status, err = "pending", str(e)
                log.warning("Sueño sin imagen (queda pendiente): %s", e)
        embed = f"![[{stem}.png]]\n\n" if status == "ok" else ""
        note = self._dream_note(title, prompt, caption, status, embed, err)
        rel = f"dreams/{stem}.md"
        a.vault.write(rel, note)
        await a.memory.add(f"{title}. {caption} (dream image: {prompt})", type="dream", user_id="operator", vault_path=rel)
        await linking.link_related(a.vault, a.memory, rel, f"{title}. {caption}", ["operator"])
        return self._result("dream", rel, caption, str(a.vault.abs(img_rel)) if status == "ok" else None, status)

    @staticmethod
    def _dream_note(title: str, prompt: str, caption: str, status: str, embed: str, err: str = "") -> str:
        tag_list = tagging.tags_for(f"{title} {prompt} {caption}", "dream")
        tags = "[" + ", ".join(tag_list) + "]"
        front = (f"---\ntype: dream\ndate: {datetime.now().isoformat(timespec='seconds')}\nuser_id: operator\n"
                f"image: {status}\ntitle: {title}\nprompt: {prompt}\ntags: {tags}\n")
        if err:
            front += f"error: {err[:160]}\n"
        hashtags = " ".join(f"#{t}" for t in tag_list)
        return (f"{front}---\n\n# {title}\n\n{embed}*A dream I wove for you on {datetime.now():%Y-%m-%d %H:%M}:* "
                f"{caption}\n\n{hashtags}\n")

    async def _retry_pending_dream(self) -> str | None:
        """Si un sueño anterior se quedó sin imagen (GPU ocupada, ComfyUI apagado), lo reintenta antes de soñar otro."""
        a = self.a
        if not self.images:
            return None
        for rel in a.vault.list("dreams"):
            raw = a.vault.read(rel) or ""
            meta, _ = parse_note(raw)
            if meta.get("image") != "pending" or not meta.get("prompt"):
                continue
            stem = rel.rsplit("/", 1)[-1][:-3]
            img_rel = f"dreams/attachments/{stem}.png"
            try:
                a.vault.write_bytes(img_rel, await self.images.generate(compose_image_prompt(a.cfg, meta['prompt'])))
            except ImageError as e:
                log.info("Sueño pendiente sigue sin imagen: %s", e)
                return f"{rel} (sigue pendiente: {e})"
            raw = raw.replace("image: pending", "image: ok", 1)
            raw = re.sub(r"\nerror: .*", "", raw, count=1)
            raw = raw.replace("\n# ", f"\n# ", 1).replace("\n\n*A dream", f"\n\n![[{stem}.png]]\n\n*A dream", 1)
            a.vault.write(rel, raw)
            return self._result("dream", rel, meta.get("title", ""), str(a.vault.abs(img_rel)), "ok")
        return None

    async def _research(self, arg: str | None = None) -> str:
        a = self.a
        query = arg
        if not query:
            recent = "\n".join(self._operator_episodes(5))[-1500:]
            query = (await a.llm.chat([{"role": "user", "content": self.a.P.RESEARCH_QUERY.format(recent=recent or "(nada)")}],
                                      temperature=0.8, max_tokens=30)).strip().strip('"')
        if not query:
            return "sin_consulta"
        rows = await websearch.search(a.cfg, query, 5, news=websearch.is_news(query))
        if not rows:
            return "sin_resultados"
        blocks = [f"- {r['title']}: {r['snippet'][:250]} ({r['url']})" for r in rows]
        for r in rows[:2]:  # como en la v1: además de los resultados, lee las mejores páginas
            text = await fetch_text(r["url"], max_chars=2000)
            if text and not text.startswith(_REFUSALS):
                blocks.append(f"[page {r['url']}]\n{text}")
        summary = await a.llm.chat([{"role": "user", "content": self.a.P.RESEARCH_SUMMARY.format(query=query, lang=self.a.P.NOTE_LANG.get(a.cfg.language, "English"), results="\n".join(blocks)[:6000])}],
                                   temperature=0.3, max_tokens=350)
        if not summary:
            return "vacío"
        sources = "\n".join(f"- [{r['title']}]({r['url']})" for r in rows)
        rel = a.vault.write_event("doc", f"# Research: {query}\n\n{summary}\n\n## Sources\n{sources}", title=query,
                                  meta={"source": f"research:{query}", "impulse": "research"})
        await a.memory.add(summary, type="doc", vault_path=rel, source=f"research:{query}")
        await linking.link_related(a.vault, a.memory, rel, summary)
        a.state.s.curiosity = max(0.0, a.state.s.curiosity - 25)
        return self._result("research", rel, summary)

    async def _monologue(self, arg: str | None = None) -> str:
        a = self.a
        topic = arg
        if not topic:
            thoughts = a.vault.recent("thoughts", 1)
            topic = (thoughts[0][:200] if thoughts else "") or random.choice(a.lore.get("concept", []) or ["being yourself"])
        block = M.block(a.cfg.persona_pack, "monologue")
        system = a.identity() + ("\n\n" + block if block else "")
        text = await a.llm.chat([{"role": "system", "content": system},
                                 {"role": "user", "content": self.a.P.MONOLOGUE_USER.format(topic=topic)}],
                                temperature=0.9, max_tokens=M.MAX_TOKENS["monologue"])
        if not text:
            return "vacío"
        rel = a.vault.write_event("monologue", f"# Monologue\n\n**Topic:** {topic}\n\n---\n\n{text}",
                                  user_id="operator", title=topic[:30], meta={"impulse": "monologue"})
        await a.memory.add(text, type="monologue", user_id="operator", vault_path=rel)
        await linking.link_related(a.vault, a.memory, rel, text, ["operator"])
        return self._result("monologue", rel, text)

    async def _lore(self, arg: str | None = None) -> str:
        a = self.a
        if not a.lore:  # solo packs con lore: un pack sin él no inventa recuerdos de ese mundo
            return "sin_lore"
        recent = "\n---\n".join(self._operator_episodes(4))[-1200:] or "(nothing yet)"
        q = arg or await a.llm.chat([{"role": "user", "content": self.a.P.REFLECT_QUESTION.format(name=a.cfg.persona_name, recent=recent, lang=self.a.P.NOTE_LANG.get(a.cfg.language, "English"))}],
                                    temperature=0.9, max_tokens=80)
        earlier = await a.memory.search(q, None, limit=3, types=["lore"])
        story = await a.llm.chat([{"role": "user", "content": self.a.P.LORE.format(
            name=a.cfg.persona_name, question=q,
            memories="\n".join(f"- {h.text[:250]}" for h in earlier) or "(none)")}],
            role="deep", temperature=1.0, max_tokens=700)
        if not story:
            return "vacío"
        path = a.vault.write_event("lore", f"**Trigger:** {q}\n\n{story}", title=q[:30], meta={"impulse": "lore"})
        await a.memory.add(story, type="lore", vault_path=path, salience=0.7)
        await linking.link_related(a.vault, a.memory, path, story, ["operator"])
        return self._result("lore", path, story)

    async def _engage(self, arg: str | None = None) -> str:
        a, st = self.a, self.a.state
        if not self.send:
            return "sin_canal"
        if not st.can_speak(a.cfg.spontaneous_per_day) or self.in_quiet_hours(datetime.now().hour):
            return "sin_presupuesto"
        candidates = [u for u in a.profiles.known_users(3) if u in st.s.known_channels
                      and (not a.cfg.allowed_users or int(u) in a.cfg.allowed_users)]
        if not candidates:
            return "sin_candidatos"
        uid = random.choice(candidates)
        msg = await a.llm.chat([{"role": "user", "content": self.a.P.ENGAGE.format(
            name=a.cfg.persona_name, user="esa persona", facts=a.profiles.facts_text(uid))}],
            temperature=0.85, max_tokens=120)
        if not msg:
            return "vacío"
        d = await a.llm.json_chat([{"role": "user", "content": self.a.P.SPEAK.format(
            need=st.dominant_need(), idle=st.hours_idle(), msg=msg)}], self.a.P.SPEAK_SCHEMA, max_tokens=20)
        if d.get("decision") != "SPEAK":
            return "silencio"
        await self.send(st.s.known_channels[uid], msg)
        st.note_spoke()
        a.vault.write_event("episode", f"(espontáneo) **{a.cfg.persona_name}:** {msg}", user_id=uid, title="espontaneo")
        return "enviado"

    async def _digest(self, arg: str | None = None) -> str:
        a = self.a
        self._digest_day = date.today().isoformat()
        recent = "\n---\n".join(self._operator_episodes(30))[-4000:]
        if not recent:
            return "sin_material"
        text = await a.llm.chat([{"role": "user", "content": self.a.P.DIGEST.format(recent=recent, lang=self.a.P.NOTE_LANG.get(a.cfg.language, "English"))}],
                                role="deep", temperature=0.4, max_tokens=500)
        if text:
            a.vault.write(f"digests/{self._digest_day}.md", text + "\n")
        return "ok"
