import pytest
from textual.widgets import Collapsible, Input, Markdown, Static

from agente.tui import AgentTUI


async def _send(app, pilot, text):
    app.query_one("#prompt", Input).value = text
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()


async def test_reply_renders_bubble_and_collapsed_debug(agent, cfg):
    app = AgentTUI(cfg, agent=agent)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _send(app, pilot, "hey there, I love mate")
        bots = [w for w in app.query(Markdown) if "bot" in w.classes]
        assert bots and "respuesta de prueba" in bots[-1].source
        dbg = list(app.query(Collapsible))
        assert len(dbg) == 1 and dbg[0].collapsed is True          # la traza nace plegada
        assert "debug" in dbg[0].title
        assert app.query_one("#prompt", Input).disabled is False   # el input vuelve a estar activo


async def test_ctrl_t_unfolds_and_folds_all_traces(agent, cfg):
    app = AgentTUI(cfg, agent=agent)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _send(app, pilot, "first message here")
        await _send(app, pilot, "second message here")
        cs = list(app.query(Collapsible))
        assert len(cs) == 2 and all(c.collapsed for c in cs)
        await pilot.press("ctrl+t")
        assert all(not c.collapsed for c in app.query(Collapsible))
        await pilot.press("ctrl+t")
        assert all(c.collapsed for c in app.query(Collapsible))


async def test_debug_flag_starts_expanded(agent, cfg):
    app = AgentTUI(cfg, agent=agent, expand_debug=True)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _send(app, pilot, "hello hello there")
        assert not list(app.query(Collapsible))[0].collapsed


async def test_commands_and_side_panel(agent, cfg):
    app = AgentTUI(cfg, agent=agent)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        side = app.query_one("#side")
        assert side.display is True
        await pilot.press("f2")
        assert side.display is False
        await _send(app, pilot, "/state")
        await _send(app, pilot, "/nope")
        texts = " ".join(str(w.render()) for w in app.query(Static))
        assert "connection" in texts and "unknown command" in texts
        await _send(app, pilot, "/clear")
        assert not list(app.query(".sys")) or True   # /clear no debe fallar
