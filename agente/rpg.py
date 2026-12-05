"""RPG de 'vida diaria': turnos con elecciones que ella resuelve y convierte en
progreso (nivel, exp, dinero, amistades). Estado persistente por usuario en la bóveda
(profiles/<uid>/rpg.json); cada escena/turno narrado queda además como episodio (memoria + vault).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field

from . import linking
from . import prompts as P
from .llm import LLM
from .memory.vector import VectorMemory
from .memory.vault import Vault

log = logging.getLogger("agente.rpg")
EXP_PER_LEVEL = 100
MAX_CHOICES = 4
MAX_EXP_PER_TURN = 60


@dataclass
class RPGState:
    level: int = 1
    exp: int = 0
    money: int = 0
    day: int = 1
    friends: list[str] = field(default_factory=list)
    scene: str = ""
    choices: list[str] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return bool(self.choices)


class RPG:
    def __init__(self, vault: Vault, llm: LLM, memory: VectorMemory | None = None):
        self.vault, self.llm, self.memory = vault, llm, memory

    def _path(self, uid: int | str) -> str:
        return f"profiles/{uid}/rpg.json"

    def load(self, uid: int | str) -> RPGState:
        raw = self.vault.read(self._path(uid))
        defaults = asdict(RPGState())
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = {}
        return RPGState(**{k: data.get(k, v) for k, v in defaults.items()})

    def _save(self, uid: int | str, st: RPGState) -> None:
        self.vault.write(self._path(uid), json.dumps(asdict(st), ensure_ascii=False, indent=2))

    def reset(self, uid: int | str) -> None:
        self._save(uid, RPGState())

    @staticmethod
    def _choices(data: dict) -> list[str]:
        out = []
        for i in range(1, MAX_CHOICES + 1):
            c = str(data.get(f"choice_{i}", "") or "").strip()
            if c:
                out.append(c[:150])
        return out[:MAX_CHOICES]

    async def _log(self, uid: int | str, day: int, text: str, title: str) -> None:
        path = self.vault.write_event("episode", text, user_id=uid, title=title, meta={"kind": "rpg", "day": day})
        if self.memory:
            await self.memory.add(text[:600], type="episode", user_id=uid, vault_path=path, source="rpg")
            await linking.link_related(self.vault, self.memory, path, text[:600], [str(uid)])

    async def start(self, uid: int | str, name: str) -> RPGState:
        st = self.load(uid)
        prompt = P.RPG_START.format(name=name, level=st.level, exp=st.exp, money=st.money, day=st.day,
                                    friends=", ".join(st.friends) or "none yet")
        data = await self.llm.json_chat([{"role": "user", "content": prompt}], P.RPG_SCHEMA,
                                        max_tokens=300, temperature=0.9)
        st.scene = str(data.get("narrative", "")).strip() or "..."
        st.choices = self._choices(data) or ["Seguir el día como venga"]
        self._save(uid, st)
        await self._log(uid, st.day, f"[RPG · día {st.day}]\n\n{st.scene}", "rpg_scene")
        return st

    async def choose(self, uid: int | str, name: str, index: int) -> tuple[RPGState, str]:
        st = self.load(uid)
        if not st.choices or not (1 <= index <= len(st.choices)):
            raise ValueError("No hay una elección válida pendiente; usá !rpg para empezar o ver las opciones.")
        choice = st.choices[index - 1]
        prompt = P.RPG_CONTINUE.format(name=name, level=st.level, exp=st.exp, money=st.money, day=st.day,
                                       friends=", ".join(st.friends) or "none yet", scene=st.scene, choice=choice)
        data = await self.llm.json_chat([{"role": "user", "content": prompt}], P.RPG_SCHEMA,
                                        max_tokens=350, temperature=0.9)
        narrative = str(data.get("narrative", "")).strip() or "..."
        exp_gained = max(0, min(int(data.get("exp_gained", 0) or 0), MAX_EXP_PER_TURN))
        money_gained = int(data.get("money_gained", 0) or 0)
        friend = str(data.get("friend_met", "")).strip()[:60]

        prev_level = st.level
        st.exp += exp_gained
        st.money = max(0, st.money + money_gained)
        st.level = 1 + st.exp // EXP_PER_LEVEL
        st.day += 1
        leveled_up = st.level > prev_level
        if friend and friend.lower() not in (a.lower() for a in st.friends):
            st.friends.append(friend)
        st.scene = narrative
        st.choices = self._choices(data) or ["Seguir el día como venga"]
        self._save(uid, st)

        parts = [f"exp +{exp_gained}"]
        if money_gained:
            parts.append(f"$ {money_gained:+d}")
        if leveled_up:
            parts.append(f"¡subió a nivel {st.level}!")
        if friend:
            parts.append(f"conoció a {friend}")
        summary = " · ".join(parts)
        await self._log(uid, st.day, f"[RPG · día {st.day}] Eligió: {choice}\n\n{narrative}\n\n({summary})", "rpg_turn")
        return st, summary
