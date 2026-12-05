import dataclasses
import json

import httpx
import pytest
from qdrant_client import QdrantClient

from agente import config
from agente.app import build_agent
from agente.llm import LLM
from agente.memory.embed import Embedder
from agente.memory.vector import VectorMemory


def make_cfg(tmp_path, **over):
    base = dataclasses.replace(config.load(), data_dir=tmp_path, embed_backend="hash", searxng_url="", web_search=False, images_enabled=False, heartbeat_minutes=0,
                               quiet_hours=(0, 0), allowed_users=frozenset(), persona_name="Test")
    return dataclasses.replace(base, **over)


def fake_transport(calls, router=None):
    router = router if router is not None else {}
    def handler(request):
        if request.method == "GET":  # /health
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content)
        calls.append(body)
        rf = body.get("response_format")
        if rf:
            props = rf["json_schema"]["schema"]["properties"]
            if "tool" in props:
                out = {"tool": "conversation", "argument": ""}
                if "mode" in props:
                    out["mode"] = router.get("mode", "keep")
            elif "add" in props:
                out = {"add": [{"section": "Preferencias", "fact": "Le gusta el mate"}]}
            elif "image_prompt" in props:
                out = {"title": "Neon Doll", "image_prompt": "1girl, neon lights, dreamy", "caption": "I wove this for you."}
            elif "learning" in props:
                out = {"learning": "Preguntar antes de asumir gustos."}
            else:
                out = {"decision": "SPEAK"}
            content = json.dumps(out)
        else:
            content = "<think>hmm</think>respuesta de prueba"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return httpx.MockTransport(handler)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


@pytest.fixture
def calls():
    return []


@pytest.fixture
def router():
    return {}


@pytest.fixture
async def agent(cfg, calls, router):
    mem = VectorMemory(cfg, Embedder(cfg), client=QdrantClient(":memory:"))
    a = await build_agent(cfg, llm=LLM(cfg, transport=fake_transport(calls, router)), memory=mem)
    yield a
    await a.drain()
    await a.llm.aclose()
