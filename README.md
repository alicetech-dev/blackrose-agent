<img src=".github/brand/header.svg" width="100%" alt="Blackrose Agent: unified conversational agent · a Blackrose Corporation product" />

# Blackrose Agent: unified conversational agent

**Blackrose** is a conversational agent with a **persistent personality, long-term memory and an inner life**, running on
**Grok (xAI API)** or on a **local LLM (llama.cpp) on a 6 GB laptop GPU**. She talks on **Discord**, in a terminal UI, and **out loud through an
animated VRM avatar** (live voice, gestures and emotions), and two or more avatars can talk to each other and to a
stream chat.

Version 6.0 is the latest generation of a line of personal agents, including a cybersecurity mentor
([morpheus-agent](https://github.com/alicetech-dev/morpheus-agent)), rebuilt as one unified system. About 5,500 lines of
Python, **104 tests**.

**Grok as the brain.** For live use (Discord voice, streams with avatars) Blackrose ran on **Grok**
(`grok-4.20-0309-non-reasoning` through the xAI API): fast replies, and the laptop GPU stays free for the VRM avatars,
OBS and image generation. `agente/grok_shim.py` is a tiny llama-server look-alike that forwards to xAI and strips the
llama.cpp extras the agent uses (slots, prompt cache, DRY), so the same code runs on Grok or fully offline.
The rest of the stack is a mix of local models and Claude.

## How a turn works

```
message → emotional state (sentiment) → router (constrained JSON: tool + mode) → retrieve (this user's memory + profile + pack canon)
        → think (private note, no persona) → humanize (persona + active mode + today's lore) → reply / stream
        → [background] episode in the vault + vector index + thought trace + profile patch
```

- **Stage pipeline for small models:** every stage is a short, single-purpose prompt. The router and the profile use
  `json_schema`-constrained output, and the client falls back to plain extraction if the server doesn't support it.
- **Emotional state** with decay in three layers (base feeling, mood, momentary reaction) and needs that drive behavior.
- **Memory:** an Obsidian-compatible **vault** is the source of truth (episodes, thoughts, dreams, docs). A **Qdrant**
  index with local `bge-m3` embeddings does hybrid retrieval, and `python -m agente reindex` rebuilds it from the vault.
- **Per-user profile** learned by small patches, only from first-person statements.
- **Privacy by design:** each person only retrieves **their own** memories plus shared documents. Private thoughts are
  never shared. `!olvidame` deletes that person's profile and memories. Stream viewers cannot trigger URL reads (that
  would leak the host's IP) and never get a profile.

## Inner life (heartbeat)

Between conversations a single heartbeat picks an impulse from the dominant need and writes a note to the vault:

| Impulse | What it does |
|---|---|
| `reflect` | question → memories → a thought → one bounded learning |
| `research` | searches the web, reads the best pages, summarizes with sources into shared memory |
| `engage` | a spontaneous message to someone, with a daily budget and quiet hours |
| `dream` | a dream → image prompt → ComfyUI / Qwen-Image → note with the embedded image |
| `monologue` / `digest` / `lore` | a monologue on a topic, a daily summary, a memory consistent with the pack canon |

## Avatars, voice and streams

- `python -m agente serve` exposes a **WebSocket for VRM avatars**: an external director sends text and receives the
  reply as a stream, with body tags (`[emocion:x][gesto:y][mirar:z]`) that drive the avatar and are stripped before TTS
  and memory.
- **Several avatars share one "OS"** (same LLM, same GPU, one Qdrant) but each has its **own experience**: its own vault,
  collection, emotional state and character sheet. They can debate a topic, contradict each other, or chime in on
  silences, and a shared library lets one tell the other what she read.
- **Public stream chat** messages are signed (`[name · chat]`) so the model never confuses a viewer with the streamer.
- Voice through an XTTS server. On Discord, `!voz on` joins a voice channel and talks there.

## Persona packs

| Pack | What it is |
|---|---|
| `neutral` (default) | a warm, curious companion (Blackrose), with an example canon, daily lore and modes (`recall`, `lecture`, `monologue`, `therapy`) |
| `neko` | cat-girl co-hosts for a public PG-13 stream (Blackrose, Joy and Kuroki) |
| `t800` | a friendly, reprogrammed T-800 |

A pack is a persona file plus optional `prompts_<pack>.py` overrides, modes, canon and daily lore. Any pack not in
the list is treated as adult and gets strict access gates (NSFW channel only, DMs only from an allow-list).
Image prompts and lore pass through a filter that blocks any term related to minors.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install sentence-transformers           # bge-m3 embeddings on CPU (or EMBED_BACKEND=hash to try it)
cp .env.example .env                                  # DISCORD_BOT_TOKEN, ALLOWED_CHANNEL_IDS, PERSONA_PACK...
# brain, option A: Grok (XAI_API_KEY in .env, LLM_URL=http://127.0.0.1:8087)
.venv/bin/python -m agente.grok_shim                  # in another terminal
# brain, option B: local model (LLM_URL=http://127.0.0.1:8081)
MODEL=~/models/your-model.gguf ./deploy/llama-server.sh   # in another terminal
.venv/bin/python -m agente check                      # diagnostics, without loading models
.venv/bin/python -m agente cli                        # Textual TUI with a state panel and collapsible traces
.venv/bin/python -m agente run                        # Discord bot
.venv/bin/python -m agente serve                      # WebSocket for avatars
.venv/bin/python -m pytest -q                         # 104 tests, with a fake LLM
```

**Discord commands:** `!ayuda` · `!estado` · `!leer <url>` · `!olvidame` · `!voice on|off` · `!voz on|off` ·
`!rpg` (a "day in the life" RPG with persistent level, money and friends) · `!sleep` · `!vida`, plus `!think`,
`!dream`, `!research`, `!monologue` for the operator.

**VRAM budget (RTX 4050, 6 GB), local option:** a 4B Q4 model with 8k context uses about 3.5 GB, while embeddings and XTTS run on CPU.
The LLM and image generation take turns on the GPU.

---
<sub>Code comments are in Spanish.</sub>

<div align="center">

<img src=".github/brand/logo.svg" width="380" alt="Blackrose Corporation" />

**A Blackrose Corporation product** · founded and led by **Blackrose**, founder &amp; CEO · [github.com/alicetech-dev](https://github.com/alicetech-dev)<br>
<sub>Un producto de Blackrose Corporation · fundada y dirigida por Blackrose, fundadora y CEO</sub>

</div>
