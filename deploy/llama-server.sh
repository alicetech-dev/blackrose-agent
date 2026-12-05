#!/usr/bin/env bash
# Servidor LLM local. Un solo modelo residente (roles fast y deep comparten servidor).
# Ajusta MODEL a tu GGUF. Contexto 8k: suficiente para el pipeline por etapas y libera VRAM.
set -euo pipefail
MODEL="${MODEL:-$HOME/models/your-model.gguf}"   # cualquier GGUF instruct (probado con 4B y 9B en 6 GB de VRAM)
exec "$HOME/llama.cpp/build/bin/llama-server" \
  -m "$MODEL" --jinja \
  -np 1 -ngl 99 --flash-attn on \
  --ctx-size 8192 --cache-type-k q8_0 --cache-type-v q8_0 \
  --repeat-penalty 1.15 --top-k 20 --min-p 0.05 \
  --host 127.0.0.1 --port "${PORT:-8081}"
