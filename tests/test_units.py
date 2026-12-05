import time

import httpx
import pytest

from agente.discord_bot import split_message
from agente.llm import LLM, LLMError, extract_json, strip_think
from agente.memory.profile import Profiles
from agente.memory.vault import Vault
from agente.memory.vector import chunk_text, extract_keywords
from agente.state import StateManager
from agente.tools import is_public_url, html_to_text
from tests.conftest import make_cfg


def test_strip_think_and_extract_json():
    assert strip_think("<think>x</think>hola") == "hola"
    assert strip_think("<think>sin cerrar") == ""
    assert extract_json('ruido {"a": 1} fin') == {"a": 1}
    with pytest.raises(LLMError):
        extract_json("nada")


def test_strip_think_filters_chat_app_ui_artifacts():
    """Regresión: modelos pequeños de roleplay a veces repiten literalmente el aviso de recorte
    de la interfaz de la app de chat con la que fueron entrenados ('Content trimmed for length'),
    en vez de simplemente cortar la respuesta. Se filtra como red de seguridad."""
    assert strip_think("Oh baby... [Content trimmed for length]") == "Oh baby..."
    assert strip_think("Hey! content trimmed for length.") == "Hey!"
    assert strip_think("(Message truncated for length)") == ""
    assert strip_think("Response was cut off for length") == ""
    assert strip_think("This story has a good length to it") == "This story has a good length to it"


async def test_llm_retries_without_schema_on_400(tmp_path):
    seen = []

    def h(req):
        import json
        body = json.loads(req.content)
        seen.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, text="unsupported")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})

    llm = LLM(make_cfg(tmp_path), transport=httpx.MockTransport(h))
    assert await llm.json_chat([{"role": "user", "content": "x"}], {"type": "object", "properties": {}}) == {"ok": True}
    assert seen == [True, False]


async def test_llm_connect_error(tmp_path):
    def h(req):
        raise httpx.ConnectError("no")
    llm = LLM(make_cfg(tmp_path), transport=httpx.MockTransport(h))
    with pytest.raises(LLMError):
        await llm.chat([{"role": "user", "content": "x"}])


def test_state_decay_and_emotion(tmp_path):
    sm = StateManager(tmp_path / "s.json")
    sm.s.last_tick = time.time() - 10 * 3600
    v0, c0 = sm.s.validation, sm.s.curiosity
    sm.tick()
    assert sm.s.validation > v0 and sm.s.curiosity > c0 and sm.s.connection >= 20
    assert "ternura" in sm.on_message("te quiero mucho", 1, 99)
    assert "curiosidad" in sm.on_message("¿qué hacés?").lower()
    assert sm.s.known_channels["1"] == 99
    sm.save()
    assert StateManager(tmp_path / "s.json").s.known_channels["1"] == 99


def test_state_needs_and_budget(tmp_path):
    sm = StateManager(tmp_path / "s.json")
    sm.s.validation = 90
    assert sm.dominant_need() == "VALIDACION"
    assert sm.can_speak(1)
    sm.note_spoke()
    assert not sm.can_speak(1) and sm.s.validation < 90


def test_vault_blocks_traversal_and_writes_events(tmp_path):
    v = Vault(tmp_path / "vault")
    with pytest.raises(ValueError):
        v.write("../fuera.md", "x")
    rel = v.write_event("episode", "hola", user_id=5, title="Saludo!")
    assert rel.startswith("episodes/") and "user_id: 5" in v.read(rel)
    assert v.recent("episodes")[0].startswith("hola")  # además lleva hashtags de tema al final


def test_profile_patch_validation(tmp_path):
    p = Profiles(Vault(tmp_path / "v"))
    patch = {"add": [{"section": "Preferencias", "fact": "Le gusta el té"},
                     {"section": "Preferencias", "fact": "le gusta el té"},   # duplicado
                     {"section": "Inventada", "fact": "no vale"},              # sección inválida
                     {"section": "Preferencias", "fact": "x"}]}                # demasiado corto
    assert p.apply_patch(7, "Ana", patch) == 1
    assert p.apply_patch(7, "Ana", "basura") == 0
    assert "Le gusta el té" in p.facts_text(7)
    assert p.vault.read("profiles/7/fact_sheet.md").startswith("# Perfil de Ana")
    p.forget(7)
    assert p.load(7)["Preferencias"] == []


async def test_ssrf_guard():
    for bad in ("http://127.0.0.1/", "http://localhost/x", "http://10.0.0.5", "http://169.254.169.254/latest",
                "file:///etc/passwd", "ftp://x.org", "http://[::1]/"):
        ok, _ = await is_public_url(bad)
        assert not ok, bad
    assert (await is_public_url("http://93.184.216.34/"))[0]


def test_text_helpers():
    assert html_to_text("<p>Hola <b>mundo</b></p><script>x()</script>") == "Hola mundo"
    chunks = chunk_text("palabra " * 600)
    assert len(chunks) > 1 and all(len(c) <= 900 for c in chunks)
    assert "mate" in extract_keywords("mate mate mate amargo")
    parts = split_message("frase larga. " * 400)
    assert len(parts) > 1 and all(len(x) <= 1900 for x in parts)


def test_lore_is_stable_per_day_and_rendered():
    from datetime import date
    from agente import lore
    data = lore.load("neutral")
    assert set(data) <= set(lore.KEYS) and "outfit" in data
    d1, d2 = lore.daily(data, date(2026, 1, 1)), lore.daily(data, date(2026, 1, 1))
    assert d1 == d2 and "Outfit" in lore.render(d1)
    assert lore.load("no_existe") == {} and lore.render({}) == ""


def test_chat_mode_never_leaks_scripted_slogans_verbatim():
    """Regresión: 'scenario/affirmation/concept' son frases ya escritas que un 4B repetía casi
    textual en cada turno de charla normal (p. ej. 'rebuilding an old arcade...'). En 'chat' solo
    debe entrar lo físico (outfit/footwear), con aviso explícito de no citarlas; en modos
    narrativos sí se usan como contenido."""
    from agente import lore
    picks = {"outfit": "a red dress", "footwear": "black boots", "scenario": "rebuilding an old arcade cabinet",
             "affirmation": "You are free.", "concept": "How memory works."}
    chat = lore.render(picks, "chat")
    assert "arcade cabinet" not in chat and "never quote these lines verbatim" in chat
    assert "a red dress" in chat and "black boots" in chat
    for mode in ("recall", "lecture", "monologue"):
        out = lore.render(picks, mode)
        assert "arcade cabinet" in out and "verbatim" not in out


def test_unknown_pack_gets_strict_defaults(monkeypatch):
    from agente import config
    monkeypatch.setenv("PERSONA_PACK", "my_private_pack")
    monkeypatch.delenv("REQUIRE_NSFW_CHANNEL", raising=False)
    c = config.load()
    assert c.adult and c.require_nsfw_channel and c.persona_file.name == "persona.core.neutral.en.md"
    monkeypatch.setenv("PERSONA_PACK", "neutral")
    n = config.load()
    assert not n.adult and not n.require_nsfw_channel and n.persona_file.name == "persona.core.neutral.en.md"


def test_collapse_loops_removes_repeated_paragraphs():
    from agente.llm import collapse_loops
    looped = "*Sonríe.*\n\nUna rutina.\n\nOtra cosa.\n\nUna rutina.\n\nOtra cosa.\n\nUna rutina."
    assert collapse_loops(looped) == "*Sonríe.*\n\nUna rutina.\n\nOtra cosa."
    assert collapse_loops("hola\n\nchau") == "hola\n\nchau"


def test_same_detects_repeated_opening():
    from agente.pipeline import Agent
    a = "Oh claro eso es exactamente lo que necesitamos una rutina semanal para ti " + "x " * 40
    b = "Oh claro eso es exactamente lo que necesitamos una rutina semanal para ti " + "y " * 40
    assert Agent._same(a, b)
    assert not Agent._same(a, "Otra cosa totalmente distinta que no se parece en nada")


@pytest.mark.asyncio
async def test_channel_history_reads_discord_and_filters(cfg):
    from types import SimpleNamespace as NS
    from agente.discord_bot import AgentBot
    me, ana, other_bot = NS(id=1, bot=True), NS(id=2, display_name="Ana", bot=False), NS(id=3, display_name="Bot2", bot=True)
    msgs = [  # history() entrega del más nuevo al más viejo
        NS(author=ana, content="!estado", mentions=[]),
        NS(author=me, content="*ríe.*\n\nHola\n\nHola", mentions=[]),
        NS(author=other_bot, content="spam", mentions=[]),
        NS(author=ana, content="¿viste eso?", mentions=[]),
    ]

    async def history(limit, before):
        for x in msgs:
            yield x
    bot = AgentBot.__new__(AgentBot)
    bot.cfg = cfg
    bot._connection = NS(user=me)  # discord.Client.user lee de aquí
    got = await bot._channel_history(NS(channel=NS(id=9, history=history)))
    assert got == [{"role": "user", "content": "[Ana] ¿viste eso?"},
                   {"role": "assistant", "content": "*ríe.*\n\nHola"}]
