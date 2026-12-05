from agente.grok_shim import MODELO, limpiar


def test_limpiar_quita_extras_de_llama_cpp():
    body = {"model": "local", "messages": [{"role": "user", "content": "hola"}], "temperature": 0.7,
            "max_tokens": 64, "stream": True, "id_slot": 1, "cache_prompt": True, "dry_multiplier": 0.8,
            "chat_template_kwargs": {"enable_thinking": False}, "repeat_last_n": 512}
    p = limpiar(body, MODELO)
    assert p == {"model": MODELO, "messages": body["messages"], "temperature": 0.7, "max_tokens": 64, "stream": True}


def test_limpiar_conserva_response_format():
    p = limpiar({"messages": [], "response_format": {"type": "json_object"}}, "grok-x")
    assert p["response_format"] == {"type": "json_object"} and p["model"] == "grok-x"
