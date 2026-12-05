"""WebSocket para las dolls (avatares VRM con voz): el director manda el texto y recibe la respuesta en
streaming, con etiquetas de cuerpo y el estado emocional.

Corre dentro del mismo proceso que el bot de Discord (`run` con DOLL_SERVE_PORT) porque el Qdrant embebido solo admite
un proceso; `python -m agente serve` lo levanta solo, sin Discord (para probar cuando el bot está apagado).

Protocolo (JSON por mensaje; cada respuesta lleva el "req" que mandó el cliente):
  → {"cmd": "dolls"}                         ← {"type": "dolls", "dolls": [{"id", "name"}], "main", "pack", "sfw"}
  → {"cmd": "state", "doll": id}             ← {"type": "state", "doll", "base", "mood", "emotion", "need", ...}
  → {"cmd": "health"}                        ← {"type": "health", "llm": bool}
  → {"cmd": "forget_room", "room"}           ← {"type": "ok"}   (borra el historial corto de la sala)
  → {"doll": id, "user_id", "user_name", "text", "room"?, "voice"?, "fast"?, "chime_in"?, "publico"?}
      ← reaction → context → delta… → done   (eventos de Agent.reply_stream, con "doll")
      ← {"type": "error", "error", "sleeping": true}   si el LLM no responde: la doll se queda dormida
  chime_in: la doll no contesta a la persona sino que opina sobre lo último que dijo OTRA doll en la sala.
  publico: el mensaje es de un espectador del chat de un stream (user_name = su nombre): ver Agent.reply_stream.

La sala guarda el historial corto compartido. Cada doll lo ve desde su lado: sus frases como "assistant", las de la
persona tal cual y las de otra doll (o de un espectador del chat) como "[Nombre] ..." para que reaccione y no repita.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict

from aiohttp import WSMsgType, web

from .llm import LLMError
from .pipeline import Agent

log = logging.getLogger("agente.doll_serve")
ROOM_LIMIT = 24


class DollServer:
    def __init__(self, dolls: dict[str, Agent], main: str):
        self.dolls, self.main = dolls, main
        self.rooms: dict[str, list[dict]] = defaultdict(list)  # room -> [{"doll"|"user", "name", "text"}]
        self.clients: set = set()  # funciones send de cada conexión: eventos sin pedido (autonomía) van a todas
        self.loops: dict[str, tuple[str, asyncio.Task, asyncio.Event]] = {}  # doll -> (modo, tarea, stop)
        self.hbs: dict = {}  # doll -> Heartbeat (impulsos a mano)
        from .biblioteca import Biblioteca
        main_agent = dolls[main]
        self.biblioteca = Biblioteca(main_agent.cfg.data_dir, dolls, self.hbs)
        self.last_user = 0.0  # último mensaje de la persona (la investigación continua no le compite)

    def recientes(self, room: str = "default") -> list[str]:
        return [f"{e['name']}: {e['text']}" for e in self.rooms[room][-10:]]

    def persona_charlando(self) -> bool:
        return time.monotonic() - self.last_user < 150

    async def broadcast(self, obj: dict) -> None:
        for send in list(self.clients):
            try:
                await send(obj)
            except Exception:  # noqa: BLE001  (un cliente caído no frena a los demás)
                self.clients.discard(send)

    # --- autonomía --------------------------------------------------------------
    async def autonomia(self, doll_id: str, modo: str, room: str = "default") -> dict:
        """vida: narra su día cada 1-2 min (daily_life, queda en su diario) · sleep: charla ambiental continua ·
        off: apaga. Los segmentos van a todos los clientes (el director los dice) y quedan en la sala."""
        viejo = self.loops.pop(doll_id, None)
        if viejo:
            viejo[2].set()
        if modo in ("off", "", None):
            return {"type": "autonomia", "doll": doll_id, "modo": "off"}
        if modo not in self.dolls[doll_id].P.DOLL_AUTONOMY:
            return {"type": "error", "error": f"modo de autonomía desconocido: {modo} "
                                              f"({', '.join(self.dolls[doll_id].P.DOLL_AUTONOMY)}, off)"}
        from . import daily_life, sleep_companion
        agent, stop = self.dolls[doll_id], asyncio.Event()

        async def on_segment(text: str, _audio) -> None:
            self._remember(room, {"doll": doll_id, "name": self.name(doll_id), "text": text})
            await self.broadcast({"type": "segmento", "doll": doll_id, "origen": modo, "text": text, "req": None})
        corr = (daily_life.run(agent, None, on_segment, stop, min_gap=45, max_gap=100) if modo == "vida"
                else sleep_companion.run(agent, None, on_segment, stop) if modo == "sleep" else None)
        if corr is None:
            return {"type": "error", "error": f"modo de autonomía desconocido: {modo} (vida, sleep, off)"}
        self.loops[doll_id] = (modo, asyncio.create_task(corr, name=f"autonomia-{doll_id}"), stop)
        return {"type": "autonomia", "doll": doll_id, "modo": modo}

    async def impulso(self, doll_id: str, impulso: str) -> dict:
        if impulso == "research":  # desde la consola también va a la biblioteca compartida
            ev = await self.biblioteca.investigar(doll_id, recent=self.recientes())
            return {"type": "impulso", "doll": doll_id, "impulso": "research", "resultado": ev.get("consulta", ""),
                    "text": ev.get("texto", ""), "error": ev.get("error")}
        from .inner_life import Heartbeat
        hb = self.hbs.setdefault(doll_id, Heartbeat(self.dolls[doll_id], None))
        r = await hb.tick_once(impulso, force=True)
        return {"type": "impulso", "doll": doll_id, "impulso": impulso, "resultado": r,
                "text": (hb.last_result or {}).get("text", "")}

    async def espontaneo(self, msg: dict, send) -> None:
        doll_id = str(msg.get("doll") or self.main)
        agent, room = self.dolls[doll_id], str(msg.get("room") or "default")
        otras = [d for d in self.dolls if d != doll_id]
        try:
            async for ev in agent.spontaneous_stream(str(msg["espontaneo"]), str(msg.get("user_name") or "you"),
                                                     self.view(room, doll_id), voice=msg.get("voice"),
                                                     other=self.name(otras[0]) if otras else "",
                                                     topic=str(msg.get("tema") or ""), vr=msg.get("vr")):
                await send({**ev, "doll": doll_id})
                if ev["type"] == "done":
                    self._remember(room, {"doll": doll_id, "name": self.name(doll_id), "text": ev["clean"]})
        except LLMError as e:
            await send({"type": "error", "doll": doll_id, "error": str(e), "sleeping": True})

    def name(self, doll_id: str) -> str:
        return self.dolls[doll_id].cfg.persona_name

    def view(self, room: str, doll_id: str) -> list[dict[str, str]]:
        """Historial de la sala visto por una doll."""
        out = []
        # con chat público en la sala, cada mensaje va firmado: si no, el modelo le atribuye a la streamer lo que
        # escribió un espectador (sus mensajes y el actual llegaban sin nombre)
        stream = any(e.get("publico") for e in self.rooms[room])
        for e in self.rooms[room]:
            if e.get("doll") == doll_id:
                out.append({"role": "assistant", "content": e["text"]})
            elif e.get("publico"):
                out.append({"role": "user", "content": f"[{e['name']} · chat] {e['text']}"})
            elif e.get("doll"):
                out.append({"role": "user", "content": f"[{e['name']}] {e['text']}"})
            elif stream:
                out.append({"role": "user", "content": f"[{e['name']} · streamer] {e['text']}"})
            else:
                out.append({"role": "user", "content": e["text"]})
        return out

    def _remember(self, room: str, entry: dict) -> None:
        self.rooms[room].append(entry)
        del self.rooms[room][:-ROOM_LIMIT]

    async def turn(self, msg: dict, send) -> None:
        doll_id = str(msg.get("doll") or self.main)
        if doll_id not in self.dolls:
            await send({"type": "error", "error": f"doll desconocida: {doll_id}; hay: {', '.join(self.dolls)}"})
            return
        agent, room = self.dolls[doll_id], str(msg.get("room") or "default")
        user_id = msg["user_id"] if msg.get("user_id") is not None else "doll_user"  # 0 = la operadora (dueña)
        user_name = str(msg.get("user_name") or "you")
        history = self.view(room, doll_id)
        friend, publico = False, bool(msg.get("publico"))
        if msg.get("chime_in"):
            last = next((e for e in reversed(self.rooms[room]) if e.get("doll") and e["doll"] != doll_id), None)
            if not last:
                await send({"type": "error", "error": "no hay nada de otra doll a lo que opinar"})
                return
            if self.rooms[room][-1] is last:
                history = history[:-1]  # la frase de la otra doll pasa a ser "el mensaje" de este turno
            # quien habla es la OTRA doll (no la persona): así se guarda y cada una va conociendo a la otra
            # firmado: sin la firma, el 4B supone que el mensaje es de la persona con la que habla siempre
            user_id, user_name, friend = f"doll:{last['doll']}", last["name"], True
            text = f"[{last['name']}] {last['text']}"
        else:
            text = str(msg.get("text") or "").strip()
            if not text:
                await send({"type": "error", "error": "falta text"})
                return
            if not msg.get("tambien"):  # "las dos": la segunda contesta el mismo mensaje (ya está en la sala)
                self._remember(room, {"name": user_name, "text": text, "publico": publico})
            else:
                idx = max((i for i, h in enumerate(history) if h["role"] == "user" and h["content"] == text), default=None)
                if idx is not None:  # queda: ...[Otra] su respuesta → tu mensaje (el turno), sin duplicarlo
                    history = history[:idx] + history[idx + 1:]
            self.last_user = time.monotonic()
        try:
            async for ev in agent.reply_stream(user_id, user_name, text, history, voice=msg.get("voice"),
                                               fast=bool(msg.get("fast")), friend=friend, public=publico and not friend,
                                               tema=str(msg.get("tema") or "") if friend else "",
                                               postura=str(msg.get("postura") or "") if friend else "",
                                               vr=msg.get("vr")):
                await send({**ev, "doll": doll_id})
                if ev["type"] == "done":
                    self._remember(room, {"doll": doll_id, "name": self.name(doll_id), "text": ev["clean"]})
        except LLMError as e:
            log.warning("Doll %s sin LLM: %s", doll_id, e)
            await send({"type": "error", "doll": doll_id, "error": str(e), "sleeping": True})

    def state(self, doll_id: str) -> dict:
        a = self.dolls[doll_id]
        base, mood, emotion = a.state.layers()
        s = a.state.s
        return {"type": "state", "doll": doll_id, "name": a.cfg.persona_name, "base": base, "mood": mood,
                "emotion": emotion, "need": a.state.dominant_need(), "energy": round(s.energy),
                "connection": round(s.connection), "curiosity": round(s.curiosity), "validation": round(s.validation)}

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        lock = asyncio.Lock()
        tasks: set[asyncio.Task] = set()

        async def run(msg: dict) -> None:
            req = msg.get("req")

            async def send(obj: dict) -> None:
                if not ws.closed:
                    async with lock:
                        await ws.send_str(json.dumps({**obj, "req": req}, ensure_ascii=False))
            try:
                cmd = msg.get("cmd")
                if cmd == "dolls":
                    cfg = self.dolls[self.main].cfg  # el director en modo SFW se niega a usar un pack adulto
                    await send({"type": "dolls", "main": self.main, "pack": cfg.persona_pack, "sfw": not cfg.adult,
                                "dolls": [{"id": d, "name": self.name(d)} for d in self.dolls]})
                elif cmd == "state":
                    d = str(msg.get("doll") or self.main)
                    await send(self.state(d) if d in self.dolls else {"type": "error", "error": f"doll desconocida: {d}"})
                elif cmd == "health":
                    await send({"type": "health", "llm": await self.dolls[self.main].llm.healthy()})
                elif cmd == "forget_room":
                    self.rooms.pop(str(msg.get("room") or "default"), None)
                    await send({"type": "ok"})
                elif cmd == "autonomia":
                    await send(await self.autonomia(str(msg.get("doll") or self.main), msg.get("modo"),
                                                    str(msg.get("room") or "default")))
                elif cmd == "investigar":  # biblioteca: el tema tal cual, o un ángulo propio de la doll sobre el tema
                    d, tema = str(msg.get("doll") or self.main), str(msg.get("tema") or "").strip()
                    if msg.get("angulo") and tema:
                        ev = await self.biblioteca.investigar(d, recent=[f"We are discussing: {tema}", *self.recientes()])
                    else:
                        ev = await self.biblioteca.investigar(d, tema=tema or None, recent=self.recientes())
                    await send(ev)
                elif cmd == "reflexionar":
                    d, tema = str(msg.get("doll") or self.main), str(msg.get("tema") or "").strip()
                    otras = [x for x in self.dolls if x != d]
                    from .inner_life import Heartbeat
                    hb = self.hbs.setdefault(d, Heartbeat(self.dolls[d], None))
                    q = self.dolls[d].P.REFLECT_TOPIC.format(other=self.name(otras[0]) if otras else "the others", tema=tema)
                    r = await hb.tick_once("reflect", arg=q, force=True)
                    await send({"type": "reflexion", "doll": d, "tema": tema, "resultado": r,
                                "text": (hb.last_result or {}).get("text", "")})
                elif cmd == "impulso":
                    await send(await self.impulso(str(msg.get("doll") or self.main), str(msg.get("impulso"))))
                elif cmd == "modo":
                    d = str(msg.get("doll") or self.main)
                    uid = str(msg["user_id"] if msg.get("user_id") is not None else "doll_user")
                    modo = str(msg.get("modo") or "chat")
                    if modo == "chat":
                        self.dolls[d].mode.pop(uid, None)
                    elif modo in self.dolls[d].modes_avail:
                        self.dolls[d].mode[uid] = modo
                    else:
                        await send({"type": "error", "error": f"modo desconocido: {modo}; hay: chat, "
                                                              f"{', '.join(self.dolls[d].modes_avail)}"})
                        return
                    await send({"type": "modo", "doll": d, "modo": modo})
                elif cmd == "modos":
                    d = str(msg.get("doll") or self.main)
                    await send({"type": "modos", "doll": d, "modos": ["chat", *self.dolls[d].modes_avail],
                                "autonomia": self.loops[d][0] if d in self.loops else "off",
                                "autonomias": list(self.dolls[d].P.DOLL_AUTONOMY),
                                "impulsos": ["reflect", "research", "monologue", *(["lore"] if self.dolls[d].lore else [])]})
                elif msg.get("espontaneo"):
                    await self.espontaneo(msg, send)
                else:
                    await self.turn(msg, send)
            except Exception as e:  # noqa: BLE001  (un pedido roto no tumba la conexión)
                log.exception("Pedido de doll falló")
                await send({"type": "error", "error": f"{type(e).__name__}: {e}"})

        async def send_libre(obj: dict) -> None:
            if not ws.closed:
                async with lock:
                    await ws.send_str(json.dumps(obj, ensure_ascii=False))
        self.clients.add(send_libre)
        async for m in ws:
            if m.type != WSMsgType.TEXT:
                continue
            try:
                msg = json.loads(m.data)
            except json.JSONDecodeError:
                await ws.send_str(json.dumps({"type": "error", "error": "JSON inválido"}))
                continue
            t = asyncio.create_task(run(msg))  # varias en paralelo: el semáforo del LLM las encola
            tasks.add(t)
            t.add_done_callback(tasks.discard)
        self.clients.discard(send_libre)
        for t in tasks:
            t.cancel()
        return ws


async def start(dolls: dict[str, Agent], main: str, port: int, host: str = "127.0.0.1",
                research_minutes: float = 0) -> web.AppRunner:
    server = DollServer(dolls, main)
    if research_minutes > 0 and len(dolls) and dolls[main].tools.has("web_search"):
        asyncio.create_task(server.biblioteca.loop(research_minutes, server.recientes, server.broadcast,
                                                   server.persona_charlando), name="biblioteca")
    app = web.Application()
    app.router.add_get("/", server.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    log.info("Dolls por WebSocket en ws://%s:%s (%s)", host, port,
             ", ".join(f"{d}={a.cfg.persona_name}" for d, a in dolls.items()))
    return runner


def start_heartbeats(dolls: dict[str, Agent], skip: str | None, minutes: int) -> list[asyncio.Task]:
    """Latido autorreflexivo de cada doll (sin Discord: no manda mensajes espontáneos). Desfasados para no pisarse
    en el LLM. `skip`: la doll cuyo latido ya corre en otro lado (el bot de Discord)."""
    from .inner_life import Heartbeat
    tasks, ids = [], [d for d in dolls if d != skip]

    async def delayed(hb: Heartbeat, delay: float) -> None:
        await asyncio.sleep(delay)
        await hb.run()
    for i, d in enumerate(ids):
        hb = Heartbeat(dolls[d], None, notify=lambda t, d=d: log.info("Latido %s: %s", d, t))
        tasks.append(asyncio.create_task(delayed(hb, (i + 1) * max(1, minutes) * 60 / (len(ids) + 1)),
                                         name=f"heartbeat-{d}"))
    return tasks
