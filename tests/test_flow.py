import time
from datetime import datetime

from agente.inner_life import Heartbeat
from agente.llm import LLMError


async def test_reply_full_turn(agent, calls):
    ans = await agent.reply(1, "Ana", "Hola, me gusta mucho el mate y voy a viajar a Salta", [], channel_id=42)
    await agent.drain()
    assert ans == "respuesta de prueba"                       # <think> eliminado
    humanize = [c for c in calls if "response_format" not in c][-1]
    assert humanize["messages"][0]["role"] == "system" and "Test" in humanize["messages"][0]["content"]
    assert humanize["chat_template_kwargs"] == {"enable_thinking": False}
    assert agent.vault.list("episodes") and agent.vault.list("thoughts")
    assert "mate" in agent.profiles.facts_text(1).lower()
    assert agent.state.s.known_channels["1"] == 42
    assert await agent.memory.count() >= 1


async def test_user_isolation_and_shared_docs(agent):
    await agent.memory.add("Ana adora el mate amargo", type="episode", user_id=1)
    await agent.memory.add("Bruno detesta el mate amargo", type="episode", user_id=2)
    await agent.memory.add("El mate es una infusión sudamericana", type="doc")
    texts = [h.text for h in await agent.memory.search("mate amargo", 1)]
    assert any("Ana" in t for t in texts) and any("infusión" in t for t in texts)
    assert not any("Bruno" in t for t in texts)
    await agent.memory.forget_user(1)
    assert not any("Ana" in h.text for h in await agent.memory.search("mate amargo", 1))


async def test_llm_down_degrades(agent, monkeypatch):
    calls = {"n": 0}
    orig = agent.llm.chat

    async def flaky(messages, **kw):
        calls["n"] += 1
        if kw.get("max_tokens") == 220:      # etapa 'pensar' falla → se responde igual
            raise LLMError("caído")
        return await orig(messages, **kw)
    monkeypatch.setattr(agent.llm, "chat", flaky)
    assert await agent.reply(1, "Ana", "hola qué tal todo", []) == "respuesta de prueba"


async def test_heartbeat_reflect_and_privacy(agent):
    agent.vault.write_event("episode", "El operador habló de mate", user_id=0)
    agent.vault.write_event("episode", "Ana habló de sus secretos", user_id=1)
    agent.state.s.last_interaction = 0
    hb = Heartbeat(agent, send=None)
    assert "Ana" not in " ".join(hb._operator_episodes())        # solo episodios del operador inspiran sus notas
    out = await hb.tick_once("reflect")
    assert out.startswith("reflect:thoughts/")
    assert "Preguntar antes de asumir" in agent.vault.read("self/learnings.md")
    # el pensamiento es privado: no aparece en búsquedas de un usuario
    assert not [h for h in await agent.memory.search("respuesta de prueba", ["1"]) if h.type == "thought"]
    assert [h for h in await agent.memory.search("respuesta de prueba", ["operator"]) if h.type == "thought"]


async def test_heartbeat_skips_when_user_active(agent):
    agent.state.s.last_interaction = time.time()
    assert (await Heartbeat(agent, None).tick_once("reflect")).startswith("skip:")


async def test_heartbeat_engage_respects_budget(agent):
    sent = []

    async def send(ch, txt):
        sent.append((ch, txt))
    for f in ("Le gusta el mate", "Vive en Salta", "Estudia música"):
        agent.profiles.apply_patch(1, "Ana", {"add": [{"section": "Preferencias", "fact": f}]})
    agent.state.s.known_channels["1"] = 42
    agent.state.s.last_interaction = 0
    hb = Heartbeat(agent, send)
    assert (await hb.tick_once("engage")).endswith("enviado") and sent[0][0] == 42
    agent.cfg = __import__("dataclasses").replace(agent.cfg, spontaneous_per_day=1)
    assert (await hb.tick_once("engage")).endswith("sin_presupuesto")


def test_quiet_hours(agent):
    hb = Heartbeat(agent, None)
    agent.cfg = __import__("dataclasses").replace(agent.cfg, quiet_hours=(23, 7))
    assert hb.in_quiet_hours(2) and hb.in_quiet_hours(23) and not hb.in_quiet_hours(12)
    assert hb.choose(datetime(2026, 1, 1, 4, 0)) == "digest"


async def test_router_tool_without_argument_falls_back(agent, monkeypatch):
    async def bad_router(messages, schema, **kw):
        return {"tool": "search_memory", "argument": ""}
    monkeypatch.setattr(agent.llm, "json_chat", bad_router)
    assert await agent._route("Hi, I have an exam tomorrow", []) == ("conversation", "", "keep")


def _system_of_last_reply(calls):
    return [c for c in calls if "response_format" not in c][-1]["messages"][0]["content"]


async def test_mode_switch_persists_and_pop_exits(agent, calls, router):
    router["mode"] = "lecture"
    await agent.reply(1, "Ana", "give me a class about how game engines draw a frame", [])
    assert agent.mode["1"] == "lecture" and "MODE: Lecture" in _system_of_last_reply(calls)
    router["mode"] = "keep"
    await agent.reply(1, "Ana", "and then?", [])
    assert agent.mode["1"] == "lecture"                              # persiste
    await agent.reply(1, "Ana", "pop", [])
    assert "1" not in agent.mode and "MODE: Lecture" not in _system_of_last_reply(calls)


async def test_distress_drops_monologue(agent, calls, router):
    router["mode"] = "monologue"
    await agent.reply(1, "Ana", "talk to me about retro consoles for a while", [])
    assert agent.mode["1"] == "monologue"
    router["mode"] = "keep"
    await agent.reply(1, "Ana", "actually I feel really anxious and sad right now", [])
    assert "1" not in agent.mode and "MODE: Monologue" not in _system_of_last_reply(calls)


async def test_canon_is_ingested_once_and_retrieved(agent, calls):
    from agente import canon
    assert await agent.memory.count() > 0
    assert await canon.ingest(agent.memory, agent.cfg.persona_pack, agent.cfg.data_dir) == 0   # idempotente
    hits = await agent.memory.search("pink elevator admission", None, limit=3, types=["lore"])
    assert hits and all(h.type == "lore" for h in hits)
    await agent.reply(1, "Ana", "tell me about the pink elevator in your building", [])
    assert agent.last_trace["canon"]


def test_phrasebook_filters_and_samples(tmp_path):
    from agente import phrasebook
    (tmp_path / "phrasebook.neutral.txt").write_text(
        "good line one here\nyou like me being a little girl\nanother fine line\n", encoding="utf-8")
    lines = phrasebook.load(tmp_path, "neutral")
    assert lines == ["good line one here", "another fine line"]
    assert len(phrasebook.sample(lines, 5)) == 2
    assert phrasebook.load(tmp_path, "otro") == []


async def test_distress_exits_any_mode_and_support_note(agent, calls, router):
    router["mode"] = "recall"
    await agent.reply(1, "Ana", "tell me a memory from your childhood", [])
    assert agent.mode["1"] == "recall"
    router["mode"] = "keep"
    await agent.reply(1, "Ana", "I feel really anxious and sad tonight", [])
    assert "1" not in agent.mode
    assert "genuinely down" in _system_of_last_reply(calls)


async def test_pop_gets_exit_note(agent, calls, router):
    router["mode"] = "recall"
    await agent.reply(1, "Ana", "tell me a memory from your past", [])
    router["mode"] = "keep"
    await agent.reply(1, "Ana", "pop", [])
    assert "activity is OVER" in _system_of_last_reply(calls)


async def test_remember_needs_explicit_request(agent, monkeypatch):
    async def bad(messages, schema, **kw):
        return {"tool": "remember", "argument": "x", "mode": "keep"}
    monkeypatch.setattr(agent.llm, "json_chat", bad)
    assert (await agent._route("I feel sad tonight", []))[0] == "conversation"
    assert (await agent._route("please remember my exam is tomorrow", []))[0] == "remember"


async def test_profile_ignores_messages_without_first_person(agent):
    assert await agent.profiles.learn(agent.llm, 1, "Ana", "How did the city turn you into who you are?") == 0


async def test_pop_is_honored_even_without_active_mode(agent, calls):
    await agent.reply(1, "Ana", "pop", [])
    assert "activity is OVER" in _system_of_last_reply(calls)


async def test_profile_ignores_imperatives_with_me(agent):
    assert await agent.profiles.learn(agent.llm, 1, "Ana", "Tell me a memory from your past, please") == 0
    assert await agent.profiles.learn(agent.llm, 1, "Ana", "I love mate and I have an exam tomorrow") == 1


async def test_repeated_reply_is_regenerated_once(agent, calls):
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "respuesta de prueba"}]
    await agent.reply(1, "Ana", "tell me something else", hist)
    plain = [c for c in calls if "response_format" not in c]
    assert "do NOT repeat your previous reply" in plain[-1]["messages"][0]["content"]
    assert plain[-1]["temperature"] == 1.0


async def test_think_stage_receives_the_pack_canon(agent, calls):
    await agent.reply(1, "Ana", "what do you remember about the pink elevator in your building?", [])
    think = [c for c in calls if "response_format" not in c and c["max_tokens"] == 220][-1]
    assert "Canon de tu mundo" in think["messages"][0]["content"] and "pink elevator" in think["messages"][0]["content"]
