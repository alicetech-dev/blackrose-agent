"""Perfil de usuario vivo: el LLM propone un PARCHE estructurado, el código lo valida y lo aplica.

(La v1 pedía al LLM reescribir el archivo entero; un 4B lo corrompe. Aquí el LLM solo añade hechos.)
"""
from __future__ import annotations

import json
import logging
import re

from ..llm import LLM, LLMError
from .vault import Vault

log = logging.getLogger("agente.profile")

SECTIONS = ["Datos personales", "Preferencias", "Proyectos y metas", "Personas y lugares", "Estado reciente"]
PATCH_SCHEMA = {
    "type": "object",
    "properties": {"add": {"type": "array", "items": {
        "type": "object",
        "properties": {"section": {"type": "string", "enum": SECTIONS}, "fact": {"type": "string"}},
        "required": ["section", "fact"], "additionalProperties": False}}},
    "required": ["add"], "additionalProperties": False,
}
PATCH_PROMPT = (
    "Extract ONLY facts the person states about themselves in their message (name, tastes, studies, plans, dates, "
    "people, places, feelings). Greetings, pleasantries and questions are NOT facts. "
    "Each fact: one short third-person sentence naming the person ({name}) if known, WRITTEN IN {fact_lang}. "
    "Do not invent or infer. If there are no new facts, return add=[].\n\n"
    "Example 1 · Message: 'Hi, how are you?' -> add=[]\n"
    "Example 2 · Message: 'I am Ana, I study medicine and tomorrow I have an anatomy exam' -> add=["
    "{{Datos personales: Ana studies medicine}}, {{Proyectos y metas: Ana has an anatomy exam tomorrow}}]\n"
    "(For Spanish output the same facts would read: 'Ana estudia medicina', 'Ana rinde anatomía mañana'.)\n\n"
    "Known facts:\n{known}\n\nPerson's message:\n{text}"
)
MAX_PER_SECTION = 40
_FIRST_PERSON = re.compile(r"\b(i|i'm|i've|i'll|i'd|my|mine|we|our|yo|mi|mis|soy|estoy|tengo|voy|quiero)\b|\bme (gusta|encanta|llamo|siento)", re.I)


class Profiles:
    def __init__(self, vault: Vault):
        self.vault = vault

    def _base(self, uid: int | str) -> str:
        return f"profiles/{uid}"

    def load(self, uid: int | str) -> dict[str, list[str]]:
        raw = self.vault.read(f"{self._base(uid)}/facts.json")
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = {}
        return {s: [str(f) for f in data.get(s, [])] for s in SECTIONS}

    def _save(self, uid: int | str, name: str, facts: dict[str, list[str]]) -> None:
        self.vault.write(f"{self._base(uid)}/facts.json", json.dumps(facts, ensure_ascii=False, indent=2))
        md = [f"# Perfil de {name}\n"]
        for s in SECTIONS:
            if facts[s]:
                md.append(f"## {s}\n" + "\n".join(f"- {f}" for f in facts[s]) + "\n")
        self.vault.write(f"{self._base(uid)}/fact_sheet.md", "\n".join(md))

    def facts_text(self, uid: int | str, max_chars: int = 900) -> str:
        facts = self.load(uid)
        lines = [f"- ({s}) {f}" for s in SECTIONS for f in facts[s][-8:]]
        return "\n".join(lines)[-max_chars:]

    def apply_patch(self, uid: int | str, name: str, patch: object) -> int:
        if not isinstance(patch, dict) or not isinstance(patch.get("add"), list):
            return 0
        facts, added = self.load(uid), 0
        for item in patch["add"]:
            if not isinstance(item, dict):
                continue
            sec, fact = item.get("section"), str(item.get("fact", "")).strip()
            if sec not in SECTIONS or not (3 <= len(fact) <= 200):
                continue
            if fact.lower() in (f.lower() for f in facts[sec]):
                continue
            facts[sec] = (facts[sec] + [fact])[-MAX_PER_SECTION:]
            added += 1
        if added:
            self._save(uid, name, facts)
        return added

    async def learn(self, llm: LLM, uid: int | str, name: str, text: str, fact_lang: str = "el idioma del mensaje") -> int:
        if len(text.strip()) < 25 or not _FIRST_PERSON.search(text):
            return 0  # sin primera persona no hay hechos propios (evita atribuirle a la persona lo que dice del personaje)
        prompt = PATCH_PROMPT.format(fact_lang=fact_lang, name=name, known=self.facts_text(uid) or "(ninguno)", text=text[:1500])
        try:
            patch = await llm.json_chat([{"role": "user", "content": prompt}], PATCH_SCHEMA, max_tokens=250)
        except LLMError as e:
            log.info("Perfil: sin parche (%s)", e)
            return 0
        return self.apply_patch(uid, name, patch)

    def known_users(self, min_facts: int = 1) -> list[str]:
        out = []
        for rel in self.vault.list("profiles", suffix="facts.json"):
            uid = rel.split("/")[1]
            if sum(len(v) for v in self.load(uid).values()) >= min_facts:
                out.append(uid)
        return out

    def forget(self, uid: int | str) -> None:
        self.vault.delete_tree(self._base(uid))
