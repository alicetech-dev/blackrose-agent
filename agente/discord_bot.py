"""Interfaz de Discord.

Responde a: menciones, respuestas al bot, DMs (si ALLOW_DMS) y a todo mensaje en canales de ALLOWED_CHANNEL_IDS
(si RESPOND_TO_ALL_IN_ALLOWED). Con la lista de canales vacía NO responde en servidores (seguro por defecto).
Comandos: {prefix}ayuda · estado · image "prompt" · leer <url> · olvidame · voice on|off · sleep on|off
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
from collections import defaultdict, deque
from pathlib import Path

import discord

from . import daily_life
from . import modes as M
from . import sleep_companion
from .config import Config
from .inner_life import Heartbeat
from .imagegen import IMAGE_GATE, ImageError
from .llm import LLMError, collapse_loops
from .memory.vault import Vault
from .pipeline import Agent
from .tools import fetch_text
from .tts import TTS, TTSError
from .voice import VoiceManager

log = logging.getLogger("agente.discord")
MAX_LEN = 1900


def split_message(text: str, limit: int = MAX_LEN) -> list[str]:
    out, text = [], text.strip()
    while len(text) > limit:
        cut = max(text.rfind("\n", 0, limit), text.rfind(". ", 0, limit), text.rfind(" ", 0, limit))
        cut = cut if cut > limit // 2 else limit
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    return out + ([text] if text else [])


class AgentBot(discord.Client):
    def __init__(self, cfg: Config, agent: Agent):
        intents = discord.Intents.default()
        intents.message_content = True  # activar "Message Content Intent" en el portal de desarrolladores
        super().__init__(intents=intents)
        self.cfg, self.agent = cfg, agent
        self._hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg.history_limit))
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._hb_task: asyncio.Task | None = None
        self.hb: Heartbeat | None = None
        self.tts = TTS(cfg) if cfg.tts_enabled else None
        self._voice_channels: dict[int, bool] = {}  # channel_id -> voz activada (toggle con {prefix}voice)
        self._sleep: dict[int, tuple[asyncio.Task, asyncio.Event]] = {}  # channel_id -> loop de charla autónoma
        self._daily: dict[int, tuple[asyncio.Task, asyncio.Event]] = {}  # channel_id -> loop de "vida diaria"
        self._img_busy: set[int] = set()  # usuarios con una imagen en curso (tarda ~2 min: una a la vez por persona)
        self.voice = VoiceManager()  # conexión a canal de voz (habla sola, no escucha)
        self._voice_text_link: dict[int, int] = {}  # guild_id -> channel_id de texto que se lee en voz
        self._voice_link_path = cfg.data_dir / "state" / "voice_link.json"
        self._voice_recovered: set[int] = set()  # guild_ids ya procesados en este proceso (evita reintentar en cada on_ready)

    def _save_voice_link(self) -> None:
        self._voice_link_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._voice_link_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({str(g): c for g, c in self._voice_text_link.items()}), encoding="utf-8")
        tmp.replace(self._voice_link_path)

    def _load_voice_link(self) -> dict[int, int]:
        try:
            raw = json.loads(self._voice_link_path.read_text(encoding="utf-8"))
            return {int(g): int(c) for g, c in raw.items()}
        except (OSError, json.JSONDecodeError, ValueError):
            return {}

    async def setup_hook(self) -> None:
        self.hb = Heartbeat(self.agent, self.send_spontaneous, notify=lambda t: log.info("Latido: %s", t))
        self._hb_task = self.loop.create_task(self.hb.run(), name="heartbeat")

    async def on_ready(self) -> None:
        """Tras reconectar (o reiniciar el proceso), Discord puede seguir mostrándome en un canal de voz aunque
        perdí el VoiceClient interno (queda en memoria, no sobrevive un reinicio). Si el vínculo persistido dice
        que estaba leyendo un canal de texto ahí, me reconecto sola en vez de quedar "hablando" por adjuntos."""
        links = self._load_voice_link()
        for guild in self.guilds:
            if guild.id in self._voice_recovered or self.voice.connected(guild.id):
                continue
            self._voice_recovered.add(guild.id)
            channel_id = links.get(guild.id)
            ghost_channel = guild.me.voice.channel if guild.me and guild.me.voice else None
            if channel_id and ghost_channel:
                try:
                    await self.voice.join(ghost_channel)
                except Exception:  # noqa: BLE001
                    log.exception("[voz] no pude reconectarme sola a %s", ghost_channel)
                    continue
                self._voice_text_link[guild.id] = channel_id
                log.info("[voz] reconectada sola a %s (guild %s) tras reinicio", ghost_channel.name, guild.id)
                text_ch = self.get_channel(channel_id)
                if text_ch:
                    await text_ch.send("🎙️ me reconecté sola a la voz, seguimos ✨")
            elif channel_id and not ghost_channel:
                links.pop(guild.id, None)
                self._voice_link_path.parent.mkdir(parents=True, exist_ok=True)
                self._voice_link_path.write_text(json.dumps({str(g): c for g, c in links.items()}), encoding="utf-8")

    async def close(self) -> None:
        if self._hb_task:
            self._hb_task.cancel()
        for _, stop in self._sleep.values():
            stop.set()
        for _, stop in self._daily.values():
            stop.set()
        await self.voice.leave_all()
        await self.agent.drain()
        self.agent.state.save()
        await self.agent.llm.aclose()
        await super().close()

    async def on_ready(self) -> None:
        log.info("Conectado como %s | canales permitidos: %s", self.user, sorted(self.cfg.allowed_channels) or "ninguno")
        if not self.cfg.allowed_channels:
            log.warning("ALLOWED_CHANNEL_IDS vacío: solo responderé en DMs")

    # --- filtros ---------------------------------------------------------------
    def _wanted(self, m: discord.Message) -> bool:
        if m.author.bot or m.author == self.user:
            return False
        c = self.cfg
        if c.allowed_users and m.author.id not in c.allowed_users:
            return False
        if m.guild is None:
            # pack adulto: los DMs no se pueden verificar -> solo usuarios de la lista blanca
            return c.allow_dms and (not c.adult or m.author.id in c.allowed_users)
        if m.channel.id not in c.allowed_channels:
            return False
        if c.require_nsfw_channel and not getattr(m.channel, "is_nsfw", lambda: False)():
            return False
        mentioned = self.user in m.mentions
        replied = bool(m.reference and isinstance(m.reference.resolved, discord.Message)
                       and m.reference.resolved.author == self.user)
        return c.respond_to_all_in_allowed or mentioned or replied or m.content.lstrip().startswith(c.command_prefix)

    def _clean(self, m: discord.Message) -> str:
        t = m.content
        if self.user:
            t = t.replace(f"<@{self.user.id}>", "").replace(f"<@!{self.user.id}>", "")
        for u in m.mentions:  # resuelve menciones a otras personas a su nombre visible (si no, le llega el id crudo)
            if u == self.user:
                continue
            name = getattr(u, "display_name", None) or u.name
            t = t.replace(f"<@{u.id}>", name).replace(f"<@!{u.id}>", name)
        return t.strip()

    # --- contexto del canal --------------------------------------------------------
    async def _channel_history(self, m: discord.Message) -> list[dict[str, str]]:
        """Últimos mensajes del canal leídos de Discord (de todos, no solo los dirigidos al bot; sobrevive a
        reinicios). Los del bot van como 'assistant' —sin bucles ni acotaciones larguísimas, para que no se
        imiten a sí mismos— y el resto como 'user' con el nombre de quien habló."""
        out: list[dict[str, str]] = []
        try:
            async for h in m.channel.history(limit=self.cfg.history_limit, before=m):
                mine = h.author == self.user
                if h.author.bot and not mine:
                    continue
                text = self._clean(h)
                if not text or text.startswith(self.cfg.command_prefix):
                    continue
                if mine:
                    out.append({"role": "assistant", "content": collapse_loops(text)[:500]})
                else:
                    out.append({"role": "user", "content": f"[{h.author.display_name}] {text}"[:500]})
        except discord.HTTPException as e:
            log.warning("No pude leer el historial del canal %s (%s): uso el de memoria", m.channel.id, e)
            return list(self._hist[m.channel.id])
        out.reverse()  # history() entrega del más nuevo al más viejo
        return out

    # --- mensajes ----------------------------------------------------------------
    async def on_message(self, m: discord.Message) -> None:
        if not self._wanted(m):
            return
        text = self._clean(m)
        if not text:
            return
        if text.startswith(self.cfg.command_prefix):
            await self._command(m, text[len(self.cfg.command_prefix):].strip())
            return
        if m.channel.id in self._sleep and M.is_exit(text):
            await self._stop_sleep(m.channel.id)
            await self._send(m.channel, "mmh? ah, perdón, me quedé hablando sola... ¿todo bien? ✨", reply_to=m)
            return
        key = m.channel.id
        if IMAGE_GATE.busy:  # hay una imagen en la GPU: esperar a que termine en vez de pedirle el LLM al orquestador
            async with m.channel.typing():
                if not await IMAGE_GATE.wait_idle(self.cfg.image_wait_seconds):
                    log.warning("imagen en curso tras %ss: sigo con la charla igual", self.cfg.image_wait_seconds)
        async with self._locks[key]:  # un turno a la vez por canal
            real_image = None
            async with m.channel.typing():
                try:
                    hist = await self._channel_history(m)
                    content = f"[{m.author.display_name}] {text}" if m.guild else text
                    mentioned = {u.id: (getattr(u, "display_name", None) or u.name)
                                for u in m.mentions if u != self.user}
                    answer = await self.agent.reply(m.author.id, m.author.display_name, content, hist,
                                                    m.channel.id, mentioned=mentioned)
                    real_image = self.agent.last_trace.get("image")  # sin await entre medio: no hay carrera con otro canal
                except LLMError as e:
                    log.warning("LLM no disponible: %s", e)
                    answer = "Uf, me quedé sin cabeza un momento 😵‍💫 (el modelo no responde). Probá de nuevo en un rato."
                except Exception:  # noqa: BLE001
                    log.exception("Error en el turno")
                    answer = "Algo se me trabó por dentro. Probá otra vez, por favor."
                # Sintetiza ANTES de mandar el texto: si no, el texto (LLM rápido) sale mucho antes que el audio
                # (GPU/XTTS más lenta, a veces con arranque en frío del orquestador) y llegan desincronizados.
                audio_bytes = None
                want_audio = self.tts and (self._voice_channels.get(key) or self._voice_linked(m))
                if want_audio:
                    try:
                        audio_bytes = await self.tts.synthesize(answer)
                    except TTSError as e:
                        log.warning("[TTS] %s", e)
            self._hist[key].append({"role": "user", "content": content})
            self._hist[key].append({"role": "assistant", "content": answer})
        await self._send(m.channel, answer, reply_to=m)
        if real_image:
            await m.channel.send(file=discord.File(io.BytesIO(real_image), filename="blackrose.png"))
        if audio_bytes:
            if self._voice_linked(m):
                await self.voice.say(m.guild.id, audio_bytes)
            else:
                await m.channel.send(file=discord.File(io.BytesIO(audio_bytes), filename="blackrose_voice.wav"))

    async def _ensure_voice(self, m: discord.Message) -> str:
        """Si no estoy conectada a voz en este guild y el autor sí lo está, me uno sola. Devuelve una nota
        para el mensaje de confirmación (vacía si no hizo falta o no se pudo)."""
        if not (m.guild and self.tts) or self.voice.connected(m.guild.id):
            return ""
        vs = getattr(m.author, "voice", None)
        if not vs or not vs.channel:
            return ""
        try:
            await self.voice.join(vs.channel)
        except Exception:  # noqa: BLE001
            log.exception("[voz] no pude unirme a la voz")
            return ""
        self._voice_text_link[m.guild.id] = m.channel.id
        self._save_voice_link()
        return f" (me uní a **{vs.channel.name}**, hablo ahí)"

    async def _voice_or_text(self, m: discord.Message, text: str, filename: str) -> None:
        """Si la voz está pedida para este canal (toggle o vínculo activo), sintetiza y habla en el canal de
        voz conectado, o adjunta el .wav si no hay voz enlazada. No hace nada si TTS está apagado o no se pidió."""
        if not self.tts or not (self._voice_channels.get(m.channel.id) or self._voice_linked(m)):
            return
        try:
            audio = await self.tts.synthesize(text)
        except TTSError as e:
            log.warning("[TTS] %s", e)
            return
        if self._voice_linked(m):
            await self.voice.say(m.guild.id, audio)
        else:
            await m.channel.send(file=discord.File(io.BytesIO(audio), filename=filename))

    def _voice_linked(self, m: discord.Message) -> bool:
        """True si este mensaje llegó por el canal de texto que se está leyendo en un canal de voz conectado."""
        return bool(m.guild and self.voice.connected(m.guild.id) and self._voice_text_link.get(m.guild.id) == m.channel.id)

    async def _send(self, ch, text: str, reply_to: discord.Message | None = None) -> None:
        for i, part in enumerate(split_message(text)):
            if i == 0 and reply_to is not None:
                await reply_to.reply(part, mention_author=False)
            else:
                await ch.send(part)

    async def send_spontaneous(self, channel_id: int, text: str) -> None:
        ch = self.get_channel(channel_id) or await self.fetch_channel(channel_id)
        await self._send(ch, text)
        guild = getattr(ch, "guild", None)
        if self.tts and guild and self.voice.connected(guild.id) and self._voice_text_link.get(guild.id) == channel_id:
            try:
                audio_bytes = await self.tts.synthesize(text)
            except TTSError as e:
                log.warning("[TTS] %s", e)
            else:
                await self.voice.say(guild.id, audio_bytes)

    # --- sleep companion (charla autónoma en loop, pensada para escuchar con audífonos) ------
    def _start_sleep(self, channel: discord.abc.Messageable, channel_id: int, guild_id: int | None) -> None:
        async def on_segment(text: str, audio: bytes | None) -> None:
            if audio and guild_id is not None and self.voice.connected(guild_id) and self._voice_text_link.get(guild_id) == channel_id:
                await self.voice.say(guild_id, audio)
                await channel.send(text)
            elif audio:
                await channel.send(file=discord.File(io.BytesIO(audio), filename="blackrose_sleep.wav"))
            else:
                await channel.send(text)  # sin audio (TTS off o falló): que no se pierda el hilo

        stop = asyncio.Event()

        async def loop() -> None:
            try:
                await sleep_companion.run(self.agent, self.tts, on_segment, stop)
            finally:
                self._sleep.pop(channel_id, None)

        self._sleep[channel_id] = (self.loop.create_task(loop(), name=f"sleep-{channel_id}"), stop)

    async def _stop_sleep(self, channel_id: int) -> bool:
        entry = self._sleep.get(channel_id)
        if not entry:
            return False
        entry[1].set()  # deja terminar el segmento en curso en vez de cortarlo a mitad de frase
        return True

    # --- vida diaria (narración ambiental autónoma, persiste en la bóveda) -------------------
    def _start_daily(self, channel: discord.abc.Messageable, channel_id: int, guild_id: int | None) -> None:
        async def on_segment(text: str, audio: bytes | None) -> None:
            if audio and guild_id is not None and self.voice.connected(guild_id):
                await self.voice.say(guild_id, audio)
                await channel.send(text)
            elif audio:
                await channel.send(text, file=discord.File(io.BytesIO(audio), filename="blackrose_vida.wav"))
            else:
                await channel.send(text)

        stop = asyncio.Event()

        async def loop() -> None:
            try:
                await daily_life.run(self.agent, self.tts, on_segment, stop)
            finally:
                self._daily.pop(channel_id, None)

        self._daily[channel_id] = (self.loop.create_task(loop(), name=f"daily-{channel_id}"), stop)

    async def _stop_daily(self, channel_id: int) -> bool:
        entry = self._daily.get(channel_id)
        if not entry:
            return False
        entry[1].set()
        return True

    # --- comandos ------------------------------------------------------------------
    async def _command(self, m: discord.Message, body: str) -> None:
        cmd, _, arg = body.partition(" ")
        cmd, arg, a = cmd.lower(), arg.strip(), self.agent
        if cmd == "blackrose" and arg:  # acepta "!blackrose voice on" además de "!voice on"
            cmd, _, arg = arg.partition(" ")
            cmd, arg = cmd.lower(), arg.strip()
        p = self.cfg.command_prefix
        if cmd == "ayuda":
            msg = (f"**Comandos**\n`{p}estado` mi estado interior\n`{p}leer <url>` leo y recuerdo una página\n"
                   f"`{p}voice on|off` activa/desactiva mis respuestas de voz (adjunto) en este canal\n"
                   f"`{p}rpg` [`<número>`|`status`|`reset`] — RPG de tu día a día: "
                   f"nivel, exp, dinero, amistades\n"
                   f"📸 Pedime una foto o selfie en la charla (ej. «mandame una foto tuya en la piscina») y te la genero: "
                   f"describí la escena con detalle (ropa, pose, lugar, luz). Tarda ~2 min si la GPU estaba ocupada\n"
                   f"`{p}blackrose image \"prompt\"` genero una imagen directo con tu prompt (también podés pedírmela en la charla)\n"
                   f"`{p}olvidame` borro tu perfil y tus recuerdos de mi memoria\n"
                   f"(operador) `{p}dream [idea]` · `{p}think` · `{p}research [tema]` · `{p}monologue [tema]` · `{p}lore` · "
                   f"`{p}sleep on|off` (charla continua para dormir" +
                   (f", se corta sola a los {int(self.cfg.sleep_max_minutes)} min) · "
                    if self.cfg.sleep_max_minutes > 0 else ", sin límite hasta que le decís) · ") +
                   f"`{p}vida on|off` (narra su día sola cada 1-2 min, sin límite, queda en su diario) · "
                   f"`{p}voz on|off` (me uno a tu canal de voz y hablo ahí sola, no escucho micrófono)")
        elif cmd == "voice":
            if not self.cfg.tts_enabled:
                msg = "La voz está apagada globalmente (TTS_ENABLED=false en .env)."
            elif arg == "on":
                self._voice_channels[m.channel.id] = True
                msg = "🎤 Voz activada para este canal ✨"
            elif arg == "off":
                self._voice_channels[m.channel.id] = False
                msg = "🔇 Voz desactivada en este canal 💅"
            else:
                msg = f"Uso: `{p}voice on|off` (o `{p}blackrose voice on|off`) ✨"
        elif cmd == "voz":
            if m.author.id not in self.cfg.operator_ids:
                msg = "Eso solo puede pedírmelo mi operador."
            elif not m.guild:
                msg = "Los canales de voz son de servidor, no de DM."
            elif not self.tts:
                msg = "La voz está apagada globalmente (TTS_ENABLED=false en .env)."
            elif arg == "on":
                vs = getattr(m.author, "voice", None)
                if not vs or not vs.channel:
                    msg = "Primero conectate vos a un canal de voz, así sé a cuál unirme."
                else:
                    try:
                        await self.voice.join(vs.channel)
                    except Exception as e:  # noqa: BLE001
                        log.exception("[voz] no pude unirme")
                        msg = f"No pude unirme al canal de voz: {e}"
                    else:
                        self._voice_text_link[m.guild.id] = m.channel.id
                        self._save_voice_link()
                        msg = (f"🎙️ Ahí estoy, en **{vs.channel.name}**. Voy a hablar sola (latido, monólogos) y a leer en "
                               f"voz alta lo que se hable en este canal de texto. No escucho el micrófono, ojo.")
            elif arg == "off":
                if self.voice.connected(m.guild.id):
                    await self.voice.leave(m.guild.id)
                    self._voice_text_link.pop(m.guild.id, None)
                    self._save_voice_link()
                    msg = "listo, me fui del canal de voz ✨"
                else:
                    msg = "no estaba en ningún canal de voz."
            else:
                msg = f"Uso: `{p}voz on|off` (o `{p}blackrose voz on|off`), conectate vos primero a un canal de voz"
        elif cmd == "sleep":
            if m.author.id not in self.cfg.operator_ids:
                msg = "Eso solo puede pedírmelo mi operador."
            elif arg == "on":
                if m.channel.id in self._sleep:
                    msg = "Ya te estoy hablando para dormir en este canal 😴"
                else:
                    voice_note = await self._ensure_voice(m)
                    self._voice_channels[m.channel.id] = True  # sin esto no tendría sentido: es para escuchar
                    self._start_sleep(m.channel, m.channel.id, m.guild.id if m.guild else None)
                    warn = "" if self.tts else " (ojo: TTS_ENABLED=false, te va a llegar solo texto)"
                    msg = f"mmh, ponete los audífonos... ya te empiezo a hablar bajito 🎧💤{warn}{voice_note} (`{p}sleep off` para que pare)"
            elif arg == "off":
                if await self._stop_sleep(m.channel.id):
                    msg = "listo, corto la vocecita... que descanses ✨"
                else:
                    msg = "no te estaba hablando para dormir en este canal."
            else:
                msg = f"Uso: `{p}sleep on|off` (o `{p}blackrose sleep on|off`) 😴"
        elif cmd == "vida":
            if m.author.id not in self.cfg.operator_ids:
                msg = "Eso solo puede pedírmelo mi operador."
            elif arg == "on":
                if m.channel.id in self._daily:
                    msg = "Ya te estoy contando mi día en este canal 📓"
                else:
                    voice_note = await self._ensure_voice(m)
                    self._start_daily(m.channel, m.channel.id, m.guild.id if m.guild else None)
                    msg = (f"listo, te voy a ir contando mi día acá cada rato, como se me dé 📓✨{voice_note} "
                           f"(`{p}vida off` para que pare — queda guardado en mi diario)")
            elif arg == "off":
                if await self._stop_daily(m.channel.id):
                    msg = "ok, corto el relato por ahora ✨"
                else:
                    msg = "no te estaba contando mi día en este canal."
            else:
                msg = f"Uso: `{p}vida on|off` (o `{p}blackrose vida on|off`) — narra su día sola, sin límite de tiempo"
        elif cmd == "rpg":
            if arg == "status":
                st = a.rpg.load(m.author.id)
                msg = (f"**RPG — nivel {st.level}** ({st.exp} exp) · $ {st.money} · día {st.day}\n"
                       f"Amistades: {', '.join(st.friends) or 'ninguna todavía'}")
            elif arg == "reset":
                a.rpg.reset(m.author.id)
                msg = "Listo, arrancamos de cero 🎮"
            elif arg in ("", "start"):
                st = a.rpg.load(m.author.id)
                if not st.active:
                    async with m.channel.typing():
                        try:
                            st = await a.rpg.start(m.author.id, m.author.display_name)
                        except LLMError as e:
                            await self._send(m.channel, f"No pude arrancar la escena: {e}", reply_to=m)
                            return
                opts = "\n".join(f"**{i}.** {c}" for i, c in enumerate(st.choices, 1))
                msg = f"**Día {st.day} · nivel {st.level}**\n\n{st.scene}\n\n{opts}\n\n(`{p}rpg <número>` para elegir)"
            elif arg.isdigit():
                async with m.channel.typing():
                    try:
                        st, summary = await a.rpg.choose(m.author.id, m.author.display_name, int(arg))
                    except ValueError as e:
                        await self._send(m.channel, str(e), reply_to=m)
                        return
                    except LLMError as e:
                        await self._send(m.channel, f"No pude resolver esa elección: {e}", reply_to=m)
                        return
                opts = "\n".join(f"**{i}.** {c}" for i, c in enumerate(st.choices, 1))
                msg = f"{st.scene}\n\n*({summary})*\n\n{opts}\n\n(`{p}rpg <número>` para elegir)"
            else:
                msg = f"Uso: `{p}rpg` (ver/empezar) · `{p}rpg <número>` (elegir) · `{p}rpg status` · `{p}rpg reset`"
        elif cmd == "estado":
            base, mood, emo = a.state.layers()
            s = a.state.s
            msg = (f"**Necesidad:** {a.state.dominant_need()} · conexión {s.connection:.0f} · curiosidad {s.curiosity:.0f} "
                   f"· validación {s.validation:.0f} · energía {s.energy:.0f}\n**Base:** {base}\n**Ánimo:** {mood}\n"
                   f"**Ahora:** {emo}\n**Memoria:** {await a.memory.count()} fragmentos")
        elif cmd == "leer":
            if not arg:
                msg = f"Uso: `{p}leer <url>`"
            else:
                async with m.channel.typing():
                    text = await fetch_text(arg, max_chars=8000)
                    if text.startswith(("URL inválida", "Esa dirección", "No ", "Demasiadas")):
                        msg = text
                    else:
                        path = a.vault.write_event("doc", f"Fuente: {arg}\n\n{text}", title=arg[-30:], meta={"source": arg})
                        n = await a.memory.add(text, type="doc", vault_path=path, source=arg)
                        msg = f"Listo, leí y guardé {n} fragmento(s) de esa página."
        elif cmd in ("image", "imagen"):
            arg = arg.strip("\"'“”").strip()
            if not a.images:
                msg = "Las imágenes están desactivadas."
            elif not arg:
                msg = (f"Uso: `{p}blackrose image \"tu prompt\"` — en inglés, con etiquetas y frases cortas (ropa, pose, lugar, luz). "
                       f"Mi look de siempre y la calidad se agregan solos; si mencionás peinado o encuadre, se respeta. "
                       f"Tarda ~2 min si la GPU estaba ocupada.")
            elif m.author.id in self._img_busy:
                msg = "Todavía estoy con tu imagen anterior, esperá a que termine ✨"
            else:
                self._img_busy.add(m.author.id)
                try:
                    async with m.channel.typing():
                        image = await a.draw(arg)
                except ImageError as e:
                    log.warning("comando image falló: %s", e)
                    msg = f"No pude generar la imagen: {e}"
                else:
                    await m.reply(file=discord.File(io.BytesIO(image), filename="blackrose.png"), mention_author=False)
                    return
                finally:
                    self._img_busy.discard(m.author.id)
        elif cmd in ("dream", "think", "research", "monologue", "lore"):
            if m.author.id not in self.cfg.operator_ids:
                msg = "Eso solo puede pedírmelo mi operador."
            else:
                impulse = "reflect" if cmd == "think" else cmd
                async with m.channel.typing():
                    out = await self.hb.tick_once(impulse, arg or None, force=True)
                r = self.hb.last_result
                if out.split(":", 1)[1].startswith("skip") or not r:
                    msg = f"No pude: {out}"
                else:
                    text = (r.get("text") or out)[:1500]
                    await self._ensure_voice(m)
                    await self._send(m.channel, text, reply_to=m)
                    if r.get("image"):
                        await m.channel.send(file=discord.File(r["image"]))
                    await self._voice_or_text(m, text, f"blackrose_{cmd}.wav")
                    return
        elif cmd == "olvidame":
            await a.memory.forget_user(m.author.id)
            a.profiles.forget(m.author.id)
            msg = "Hecho: borré tu perfil y tus recuerdos de mi memoria."
        else:
            msg = f"No conozco ese comando. Probá `{p}ayuda`."
        await self._send(m.channel, msg, reply_to=m)
