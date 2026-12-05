"""Terminal interactiva (Textual): chat con burbujas, barra lateral de estado y traza plegable por respuesta.

Teclas: F3 (o Ctrl+T) despliega/pliega todas las trazas · F2 barra lateral · Ctrl+L limpia · Ctrl+R borra el
historial corto · Ctrl+Q sale. (Ctrl+E y Ctrl+D los usa el campo de texto.)  Comandos: /help /state /facts /reset /clear /debug /quit
"""
from __future__ import annotations

import asyncio
import getpass

from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Collapsible, Footer, Header, Input, LoadingIndicator, Markdown, Static

from . import audio
from . import lore as L
from . import modes as M
from . import sleep_companion
from . import trace
from .config import Config
from .inner_life import Heartbeat
from .llm import LLMError
from .pipeline import Agent
from .tts import TTS

BAR = 10


def bar(v: float) -> str:
    n = round(v / 100 * BAR)
    return "▰" * n + "▱" * (BAR - n)


class AgentTUI(App):
    TITLE = "Agente"
    CSS = """
    Screen { background: #12001c; }
    Header { background: #ff4fa3; color: #12001c; }
    Footer { background: #2a0a3d; }
    #main { height: 1fr; }
    #chat { width: 1fr; padding: 0 1; scrollbar-color: #ff4fa3; scrollbar-background: #12001c; }
    #side { width: 38; padding: 0 1; border-left: tall #ff4fa3; background: #1b0029; }
    .msg { height: auto; padding: 0 1; margin: 1 0 0 0; }
    .user { margin-left: 14; border: round #b388ff; background: #2a1245; color: #ecdcff; }
    .bot { margin-right: 14; border: round #ff4fa3; background: #240038; color: #ffe3f1; }
    .bot Markdown { margin: 0; padding: 0; }
    .sys { color: #c9a7e8; margin: 1 4 0 4; height: auto; }
    .err { color: #ff8a8a; margin: 1 4 0 4; height: auto; }
    Collapsible { margin: 0 14 0 2; padding: 0; background: transparent; border-top: none; height: auto; }
    CollapsibleTitle { color: #8a6aa8; padding: 0 1; background: transparent; }
    CollapsibleTitle:hover { color: #ff4fa3; background: transparent; }
    Collapsible Static { color: #b9a0d4; padding: 0 1; }
    LoadingIndicator { height: 1; color: #ff4fa3; margin: 1 0 0 4; }
    #prompt { border: tall #ff4fa3; background: #1b0029; }
    #prompt:focus { border: tall #ffd0ea; }
    """
    BINDINGS = [
        Binding("f3,ctrl+t", "toggle_debug", "Traces"),
        Binding("f2", "toggle_side", "Panel"),
        Binding("ctrl+l", "clear", "Clear"),
        Binding("ctrl+r", "reset", "Reset"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self, cfg: Config, agent: Agent | None = None, expand_debug: bool = False):
        super().__init__()
        self.cfg, self.agent = cfg, agent
        self.me = getpass.getuser().capitalize()
        self.hist: list[dict[str, str]] = []
        self.expand = expand_debug
        self._thinking: LoadingIndicator | None = None
        self.hb: Heartbeat | None = None
        self.tts: TTS | None = None
        self._sleep: tuple[asyncio.Task, asyncio.Event] | None = None

    # --- composición ------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main"):
            yield VerticalScroll(id="chat")
            yield Static(id="side")
        yield Input(placeholder="Say something...  (/help)", id="prompt")
        yield Footer()

    async def on_mount(self) -> None:
        self.title = f"{self.cfg.persona_name}"
        self.query_one("#prompt", Input).disabled = True
        self._say("sys", "✦ waking up…")
        if self.agent is None:
            from .app import build_agent
            self.agent = await build_agent(self.cfg)
        self.tts = TTS(self.cfg) if self.cfg.tts_enabled else None
        ok = await self.agent.llm.healthy()
        n = await self.agent.memory.count()
        self._clear_chat()
        self._say("sys", f"✦ {self.cfg.persona_name} [{self.cfg.language}] · model {'online' if ok else 'OFFLINE'} · "
                         f"{n} memory fragments · /help for commands")
        if not ok:
            self._say("err", f"No answer from {self.cfg.llm_url}. Start it with ./deploy/llama-server.sh")
        if self.cfg.heartbeat_minutes > 0:  # vida interior: sueños, investigación, pensamientos mientras la TUI está abierta
            self.hb = Heartbeat(self.agent, None, notify=self._on_heartbeat)
            self.run_worker(self.hb.run(), exclusive=False, name="heartbeat")
        else:
            self.hb = Heartbeat(self.agent, None, notify=self._on_heartbeat)  # solo para los comandos manuales
        await self._refresh_side()
        inp = self.query_one("#prompt", Input)
        inp.disabled = False
        inp.focus()

    async def on_unmount(self) -> None:
        if self._sleep:
            self._sleep[1].set()
        if self.agent:
            await self.agent.drain()
            self.agent.state.save()
            await self.agent.llm.aclose()

    # --- utilidades de UI -------------------------------------------------
    @property
    def chat(self) -> VerticalScroll:
        return self.query_one("#chat", VerticalScroll)

    def _clear_chat(self) -> None:
        self.chat.remove_children()

    def _say(self, kind: str, text: str) -> Static:
        w = Static(Text(text), classes=kind)
        self.chat.mount(w)
        self.chat.scroll_end(animate=False)
        return w

    def _bubble_user(self, text: str) -> None:
        w = Static(Text(text), classes="msg user")
        w.border_title = self.me
        self.chat.mount(w)
        self.chat.scroll_end(animate=False)

    async def _bubble_bot(self, text: str, t: dict | None) -> None:
        md = Markdown(text, classes="msg bot")
        md.border_title = f"{self.cfg.persona_name} 💋"
        await self.chat.mount(md)
        if t:
            grid = Table.grid(padding=(0, 2))
            grid.add_column(style="#8a6aa8", no_wrap=True)
            grid.add_column()
            for k, v in trace.rows(t):
                grid.add_row(k, Text(v))
            await self.chat.mount(Collapsible(Static(grid), title=trace.summary(t), collapsed=not self.expand))
        self.chat.scroll_end(animate=False)

    async def _refresh_side(self) -> None:
        a = self.agent
        s = a.state.s
        base, mood, emo = a.state.layers()
        mode = a.mode.get("0", "chat")
        self.sub_title = f"mode: {mode} · need: {a.state.dominant_need().lower()}"
        t = Text()
        t.append("STATE\n", style="bold #ff4fa3")
        for name, v in (("connection", s.connection), ("curiosity", s.curiosity),
                        ("validation", s.validation), ("energy", s.energy)):
            t.append(f"{name:<11}", style="#b9a0d4")
            t.append(f"{bar(v)} {v:>3.0f}\n", style="#ff8cc6")
        t.append(f"\nmode   ", style="#b9a0d4")
        t.append(f"{mode}\n", style="bold #ffd0ea")
        t.append("need   ", style="#b9a0d4")
        t.append(f"{a.state.dominant_need().lower()}\n\n", style="#ffd0ea")
        for label, val in (("base", base), ("mood", mood), ("now", emo)):
            t.append(f"{label}\n", style="#b9a0d4")
            t.append(f"{val}\n", style="#ffe3f1")
        if a.lore:
            picks = L.daily(a.lore)
            t.append("\nTODAY\n", style="bold #ff4fa3")
            for k in ("outfit", "footwear"):
                if k in picks:
                    t.append(f"{picks[k]}\n", style="#ffe3f1")
        t.append("\nMEMORY\n", style="bold #ff4fa3")
        t.append(f"{await a.memory.count()} fragments\n", style="#ffe3f1")
        t.append(f"{sum(len(v) for v in a.profiles.load(0).values())} facts about you", style="#ffe3f1")
        self.query_one("#side", Static).update(t)

    def _on_heartbeat(self, text: str) -> None:
        r = self.hb.last_result if self.hb else {}
        icon = {"dream": "🌙", "research": "🌐", "monologue": "🎤", "reflect": "💭", "lore": "🎓"}.get(r.get("impulse", ""), "✦")
        self._say("sys", f"{icon} {text}" + (f"\n   “{r['text'][:160]}”" if r.get("text") else ""))
        self.run_worker(self._refresh_side(), exclusive=False)

    # --- acciones ---------------------------------------------------------
    def action_toggle_debug(self) -> None:
        self.expand = not self.expand
        for c in self.query(Collapsible):
            c.collapsed = not self.expand

    def action_toggle_side(self) -> None:
        side = self.query_one("#side")
        side.display = not side.display

    def action_clear(self) -> None:
        self._clear_chat()

    def action_reset(self) -> None:
        self.hist.clear()
        self._say("sys", "✦ short-term history cleared (long-term memory is kept)")

    # --- entrada ----------------------------------------------------------
    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        if text.startswith("/"):
            await self._command(text)
            return
        if self._sleep:
            if M.is_exit(text):
                await self._stop_sleep()
                self._say("sys", "mmh? ah, perdón, me quedé hablando sola... ¿todo bien? 💋")
            else:
                self._say("sys", "(te estoy hablando para dormir — decí /sleep off o 'stop' antes de charlar)")
            return
        self._bubble_user(text)
        event.input.disabled = True
        self._thinking = LoadingIndicator()
        await self.chat.mount(self._thinking)
        self.chat.scroll_end(animate=False)
        self.ask(text)

    @work(exclusive=True)
    async def ask(self, text: str) -> None:
        try:
            ans = await self.agent.reply(0, self.me, text, self.hist)
        except LLMError as e:
            await self._done()
            self._say("err", f"✗ {e}")
            return
        except Exception as e:  # noqa: BLE001
            await self._done()
            self._say("err", f"✗ unexpected error: {type(e).__name__}: {e}")
            return
        self.hist += [{"role": "user", "content": text}, {"role": "assistant", "content": ans}]
        await self._done()
        await self._bubble_bot(ans, self.agent.last_trace)
        await self._refresh_side()

    async def _manual(self, impulse: str, arg: str | None) -> None:
        out = await self.hb.tick_once(impulse, arg, force=True)
        if out.split(":", 1)[1].startswith("skip"):
            self._say("err", f"✗ {out}")

    # --- sleep companion (charla autónoma en loop; el audio suena por tus parlantes/audífonos) ---
    def _start_sleep(self) -> None:
        async def on_segment(text: str, wav: bytes | None) -> None:
            self._say("sys", f"🎧 {text}")
            if wav:
                try:
                    await audio.play(wav)
                except audio.AudioError as e:
                    self._say("err", f"✗ {e}")

        stop = asyncio.Event()

        async def loop() -> None:
            try:
                await sleep_companion.run(self.agent, self.tts, on_segment, stop)
            finally:
                self._sleep = None

        self._sleep = (asyncio.create_task(loop(), name="sleep"), stop)

    async def _stop_sleep(self) -> None:
        if self._sleep:
            self._sleep[1].set()  # deja terminar el segmento en curso en vez de cortarlo a mitad de frase

    async def _done(self) -> None:
        if self._thinking is not None:
            await self._thinking.remove()
            self._thinking = None
        inp = self.query_one("#prompt", Input)
        inp.disabled = False
        inp.focus()

    async def _command(self, text: str) -> None:
        cmd = text.split()[0].lower()
        a = self.agent
        if cmd in ("/help", "/?"):
            self._say("sys", "/state  inner state · /facts  what she knows about you · /reset  clear short history · "
                             "/clear  clear screen · /debug  fold/unfold all traces · /system  dump last full system prompt · "
                             "/raw  dump last UNCLEANED model output · /quit\n"
                             "her own life: /dream [idea] · /think · /research [topic] · /monologue [topic] · /lore\n"
                             "/sleep on|off  continuous voice ramble to fall asleep to (say 'stop' to cut it early)\n"
                             "keys: F3/Ctrl+T traces · F2 side panel · Ctrl+L clear · Ctrl+R reset · Ctrl+Q quit")
        elif cmd == "/sleep":
            arg = text[len(cmd):].strip().lower()
            if arg == "on":
                if self._sleep:
                    self._say("sys", "✦ already talking you to sleep")
                else:
                    self._start_sleep()
                    warn = "" if self.tts else " (TTS_ENABLED is false: text only, no voice)"
                    self._say("sys", f"✦ put your headphones on... {warn}")
            elif arg == "off":
                if self._sleep:
                    await self._stop_sleep()
                    self._say("sys", "✦ cut it, sweet dreams 💋")
                else:
                    self._say("err", "not talking you to sleep right now")
            else:
                self._say("err", "usage: /sleep on|off")
        elif cmd == "/state":
            s = a.state.s
            self._say("sys", f"connection {s.connection:.0f} · curiosity {s.curiosity:.0f} · validation {s.validation:.0f} · "
                             f"energy {s.energy:.0f} · need {a.state.dominant_need()} · mode {a.mode.get('0', 'chat')}")
        elif cmd == "/facts":
            self._say("sys", a.profiles.facts_text(0) or "(no facts yet)")
        elif cmd == "/reset":
            self.action_reset()
        elif cmd == "/clear":
            self.action_clear()
        elif cmd == "/debug":
            self.action_toggle_debug()
        elif cmd == "/system":
            sysprompt = a.last_trace.get("system")
            if not sysprompt:
                self._say("err", "no system prompt yet: send a message first")
            else:
                path = a.cfg.data_dir / "last_system_prompt.txt"
                path.write_text(sysprompt, encoding="utf-8")
                self._say("sys", f"✦ full system prompt ({len(sysprompt)} chars) written to {path}")
        elif cmd == "/raw":
            raw = a.llm.last_raw
            if not raw:
                self._say("err", "no response yet: send a message first")
            else:
                path = a.cfg.data_dir / "last_raw_response.txt"
                path.write_text(raw, encoding="utf-8")
                self._say("sys", f"✦ UNCLEANED model output ({len(raw)} chars, before strip_think/artifact filter) written to {path}")
        elif cmd in ("/dream", "/think", "/research", "/monologue", "/lore"):
            impulse = {"/think": "reflect"}.get(cmd, cmd[1:])
            arg = text[len(cmd):].strip() or None
            self._say("sys", f"✦ {impulse}… (puede tardar: si hay imagen, el orquestador cambia la GPU a ComfyUI)")
            self.run_worker(self._manual(impulse, arg), exclusive=False)
        elif cmd in ("/quit", "/exit"):
            self.exit()
        else:
            self._say("err", f"unknown command {cmd} (try /help)")
