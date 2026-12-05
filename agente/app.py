"""Ensamblado de componentes."""
from __future__ import annotations

from dataclasses import replace

from . import canon
from .config import ROOT, Config
from .llm import LLM
from .memory.embed import Embedder
from .memory.profile import Profiles
from .memory.vault import Vault
from .memory.vector import VectorMemory
from .pipeline import ASPECT_PATH, Agent
from .state import StateManager
from .tools import Tools


async def build_agent(cfg: Config, *, llm: LLM | None = None, memory: VectorMemory | None = None) -> Agent:
    vault = Vault(cfg.data_dir / "vault")
    memory = memory or VectorMemory(cfg, Embedder(cfg))
    await memory.init()
    await canon.ingest(memory, cfg.persona_pack, cfg.data_dir)
    return Agent(cfg, llm or LLM(cfg), vault, memory, Profiles(vault),
                 StateManager(cfg.data_dir / "state" / "inner.json"), Tools(cfg, memory))


def doll_config(cfg: Config, doll_id: str, name: str) -> Config:
    """Config de una doll extra: mismo SO (persona, canon, modos, LLM), experiencia propia (data/, colección).
    Sin imágenes: con Warudo + 4B + XTTS la GPU no da para SDXL (el latido deja fuera `dream`); el resto del latido
    (reflect, research en la web, monologue, lore) sí, porque es su autonomía."""
    # persona propia si el pack la trae (p. ej. persona.core.t800.joy.en.md): si no, la del pack con otro nombre
    propia = cfg.persona_file.with_name(cfg.persona_file.name.replace(".en.md", f".{doll_id}.en.md"))
    return replace(cfg, persona_name=name, data_dir=cfg.data_dir / "dolls" / doll_id,
                   persona_file=propia if propia.is_file() else cfg.persona_file,
                   collection=f"{cfg.collection}_{doll_id}", images_enabled=False,
                   deep_thinking=False)  # el razonamiento largo en CPU pasa el timeout del LLM (reflexiones vacías)


def seed_aspect(agent: Agent, doll_id: str) -> None:
    """Si el pack trae un aspecto para esta doll (prompts/aspecto/<pack>/<id>.md) y su bóveda todavía no tiene uno,
    se lo copia: es su punto de partida (después se edita en la bóveda, como siempre). Cada doll de un pack puede
    así ser un personaje distinto sobre el mismo SO."""
    seed = ROOT / "prompts" / "aspecto" / agent.cfg.persona_pack / f"{doll_id}.md"
    if seed.is_file() and not (agent.vault.read(ASPECT_PATH) or "").strip():
        agent.vault.write(ASPECT_PATH, seed.read_text(encoding="utf-8"))


async def build_dolls(cfg: Config, main: Agent | None = None) -> dict[str, Agent]:
    """{id: Agent}. La principal es el agente de siempre (su data/). Las extra comparten con ella el LLM (un solo
    semáforo: se turnan en la GPU), el embedder y el cliente de Qdrant (el embebido solo admite un cliente por
    proceso); cada una tiene su colección, su bóveda, su estado y sus aprendizajes."""
    main = main or await build_agent(cfg)
    seed_aspect(main, cfg.main_doll)
    dolls = {cfg.main_doll: main}
    for doll_id, name in cfg.extra_dolls:
        dcfg = doll_config(cfg, doll_id, name)
        memory = VectorMemory(dcfg, main.memory.embedder, client=main.memory.client)
        agent = await build_agent(dcfg, llm=main.llm, memory=memory)
        agent.lore_salt = doll_id
        agent.slot = len(dolls)  # principal 0, extras 1, 2...: cada doll con su prompt cacheado
        seed_aspect(agent, doll_id)
        dolls[doll_id] = agent
    return dolls
