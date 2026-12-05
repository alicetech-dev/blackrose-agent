import importlib.util
from pathlib import Path

from agente import reindex as R


def _load_importer():
    spec = importlib.util.spec_from_file_location(
        "import_qdrant", Path(__file__).resolve().parent.parent / "migrate" / "import_qdrant.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


async def test_add_many_is_idempotent_and_counts_only_new(agent):
    items = [{"text": f"fragmento numero {i} sobre redes y protocolos", "type": "doc"} for i in range(5)]
    before = await agent.memory.count()
    assert await agent.memory.add_many(items, batch=2) == 5
    assert await agent.memory.add_many(items, batch=2) == 0          # reanudable: no vuelve a embeber
    assert await agent.memory.count() == before + 5


def test_classify_maps_old_payloads():
    imp = _load_importer()
    chat = {"text": "User asked: something long enough\nI replied: fine", "source": "chat_conversation"}
    book = {"text": "TCP uses a three-way handshake to open a connection.", "source": "TCP/IP Guide", "page_number": 12}
    auto = {"text": "A long introspective research text goes here.", "source": "autonomous_research_on_How can I"}
    assert imp.classify(chat, None, False) is None                        # sin --user-id no se importan chats
    assert imp.classify(chat, 7, False)["type"] == "episode"
    d = imp.classify(book, None, False)
    assert d["type"] == "doc" and d["user_id"] is None and "p.12" in d["source"]
    assert imp.classify(auto, None, False) is None
    assert imp.classify(auto, None, True)["type"] == "thought"
    assert imp.classify({"text": "corto"}, 1, True) is None


async def test_reindex_builds_items_from_vault_and_skips_traces(agent):
    await agent.reply(1, "Ana", "I love mate and I have an exam tomorrow", [])
    await agent.drain()
    items = R.build_items(agent.vault)
    eps = [i for i in items if i["type"] == "episode"]
    assert eps and eps[0]["text"].startswith("Ana dijo:") and eps[0]["user_id"] == "1"
    assert not [i for i in items if i["type"] == "thought"]              # las trazas de 'pensar' no son memoria
    assert await R.reindex(agent.memory, agent.vault) == 0               # ya estaba indexado: idempotente


async def test_min_sim_drops_unrelated_memories(agent):
    await agent.memory.add("quantum chromodynamics lattice gauge theory", type="episode", user_id=1)
    await agent.reply(1, "Ana", "tell me something about my favorite mate flavors", [])
    assert agent.last_trace["memories"] == []


async def test_operator_memory_visible_only_to_operator(agent):
    await agent.memory.add("recuerdo de la operadora sobre muñecas de porcelana", type="thought", user_id="operator")
    assert await agent.reply(0, "Yo", "cuéntame lo de las muñecas de porcelana", []) and agent.last_trace["memories"]
    await agent.reply(5, "Otro", "cuéntame lo de las muñecas de porcelana", [])
    assert agent.last_trace["memories"] == []


def test_minor_filter_has_no_false_positive_on_numbers_but_catches_real_cases():
    from agente import phrasebook as PB
    for ok in ("Method Thirteen: Maintain a Healthy Lifestyle", "I'm 19 and a woman", "nineteen candles"):
        assert not PB.BLOCK.search(ok), ok
    for bad in ("a pre-teen anime girl", "she is a teenager", "sixteen years old", "seventeen-year-old", "little girl", "schoolgirl outfit"):
        assert PB.BLOCK.search(bad), bad


def _library(tmp_path):
    import json
    from agente import lore_docs as LD
    (tmp_path / LD.MANIFEST).write_text(json.dumps({
        "canon": ["world.md"], "scripts": ["style/monologue_01.txt"], "phrases": ["style/phrases.txt"],
        "opt_in": {"big": ["dump/everything.txt"]}}), encoding="utf-8")
    return LD


def test_lore_docs_classification_and_fragment_level_filter(tmp_path, monkeypatch):
    LD = _library(tmp_path)
    m = LD.load_manifest(tmp_path)
    assert LD.classify("world.md", m) == "lore"
    assert LD.classify("style/monologue_01.txt", m) == "script"
    assert LD.classify("dump/everything.txt", m) is None                                    # opt-in
    assert LD.classify("dump/everything.txt", m, ("big",)) == "lore"
    assert LD.classify("notes/random.txt", m) is None                                       # lo no curado no entra
    monkeypatch.setattr(LD, "REAL_PERSON", __import__("re").compile("real_person", __import__("re").I))
    assert LD.classify("real_person_diary.md", {**m, "canon": {"real_person_diary.md"}}) is None  # persona real: nunca
    (tmp_path / "world.md").write_text(
        "The city has a neon arcade run by an old robot who repairs cabinets. " * 24 + "\n\n" +
        "Squeals mimicking pre-teen anime characters while playing. " * 6, encoding="utf-8")
    items, st = LD.build_items(tmp_path)
    assert items and all("pre-teen" not in i["text"] for i in items)                        # el fragmento malo se descarta, el resto entra
    assert st["dropped"] >= 1 and items[0]["type"] == "lore" and items[0]["user_id"] is None


def test_phrase_extraction_filters_minor_terms(tmp_path):
    LD = _library(tmp_path)
    d = tmp_path / "style"
    d.mkdir(parents=True)
    (d / "phrases.txt").write_text("**Frases**\n* I love learning something new every day\n* I'm your naughty little girl tonight\n"
                                   "- {template} not a phrase\n", encoding="utf-8")
    assert LD.extract_phrases(tmp_path) == ["I love learning something new every day"]


async def test_canon_retrieval_uses_scripts_only_in_script_modes(agent, router):
    await agent.memory.add_many([{"text": "Retro consoles, let me tell you, are tiny time machines full of stories.", "type": "script"},
                                 {"text": "The arcade downstairs is run by an old robot called Pixel.", "type": "lore"}])
    await agent.reply(1, "Ana", "tell me about retro consoles as time machines", [])
    assert not any("tiny time machines" in c for c in agent.last_trace["canon"])            # en chat normal no se cuelan
    router["mode"] = "monologue"
    await agent.reply(1, "Ana", "talk about retro consoles as time machines please", [])
    assert any("tiny time machines" in c for c in agent.last_trace["canon"])                # en monólogo sí


async def test_reindex_restores_lore_library_with_types(agent):
    import json
    from agente import lore_docs as LD, reindex as R
    agent.vault.write(f"{LD.LIBRARY_DIR}/{LD.MANIFEST}", json.dumps({"canon": ["world.md"], "scripts": ["style/monologue_01.txt"]}))
    agent.vault.write(f"{LD.LIBRARY_DIR}/world.md", "The city has a neon arcade run by an old robot. " * 6)
    agent.vault.write(f"{LD.LIBRARY_DIR}/style/monologue_01.txt", "Retro consoles are tiny time machines full of stories. " * 6)
    items = R.build_items(agent.vault)
    kinds = {i["type"] for i in items if i["source"].startswith("lore_docs:")}
    assert kinds == {"lore", "script"}
    assert not [i for i in items if i["type"] == "lore" and i["vault_path"].startswith(LD.LIBRARY_DIR) and not i["source"].startswith("lore_docs:")]
