"""Configuración por variables de entorno (.env). Ningún secreto va en el código."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _ids(value: str) -> frozenset[int]:
    return frozenset(int(x) for x in value.replace(" ", "").split(",") if x.strip().isdigit())


def _b(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "si", "sí")


def _hours(value: str) -> tuple[int, int]:
    """'1-9' -> (1, 9). Vacío/ inválido -> sin horas de silencio."""
    try:
        a, b = value.split("-")
        return int(a), int(b)
    except ValueError:
        return (0, 0)


def _dolls(value: str) -> tuple[tuple[str, str], ...]:
    """EXTRA_DOLLS="joy:Joy,otra:Otra" -> (("joy", "Joy"), ...). Sin ":" el nombre es el id con mayúscula."""
    out = []
    for item in value.split(","):
        did, _, name = item.strip().partition(":")
        if did.strip():
            out.append((did.strip().lower(), name.strip() or did.strip().capitalize()))
    return tuple(out)


# Packs incluidos: `neutral` (compañera conversacional), `neko` (dos co-conductoras gato para stream: prompts_neko.py)
# y `t800` (un T-800 amigable: prompts_t800.py). Un pack que no está en esta lista se trata como adulto
# (adult=True): exige canal NSFW y DMs solo de ALLOWED_USER_IDS.
SFW_PACKS = frozenset({"neutral", "neko", "t800"})


def _image_backend() -> str:
    return os.getenv("IMAGE_BACKEND", "comfy").strip().lower() or "comfy"


# Prefijo de estilo de las imágenes. Qwen-Image 2.1 UC rinde bien con etiquetas de calidad + BREAK (probado con los qwen21_*).
_IMAGE_STYLE_TAGS = ("masterpiece, best quality, dreamlike, synthwave aesthetic, "
                     "neon pink and purple lighting")
_IMAGE_STYLE_QWEN = ("Smooth_quality, masterpiece, best quality, intricate detailed, 8K, highres image, ultra detailed, epic composition, "
                     "pleasant atmosphere, natural lighting, beautiful, realism shadows and light, cinematic lighting, specular lighting, "
                     "source_realistic")
# Pelo por defecto: solo se agrega si la escena no dice nada del pelo (así puede variar de peinado o color).
_IMAGE_HAIR_QWEN = ""


@dataclass(frozen=True)
class Config:
    # Discord
    discord_token: str
    allowed_channels: frozenset[int]
    allowed_users: frozenset[int]
    operator_ids: frozenset[int]  # dueños del 'cerebro original' (memoria con owner 'operator'); 0 = terminal local
    allow_dms: bool
    require_nsfw_channel: bool
    respond_to_all_in_allowed: bool
    command_prefix: str
    history_limit: int
    # LLM (llama-server, API compatible OpenAI)
    llm_url: str
    llm_deep_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout: float
    deep_thinking: bool
    # Memoria
    data_dir: Path
    qdrant_url: str
    collection: str
    embed_backend: str  # st | http | hash
    embed_model: str
    embed_url: str
    min_sim: float  # descarta recuerdos con similitud coseno menor (evita ruido con memorias grandes)
    # Persona
    language: str  # en | es
    persona_pack: str  # neutral | neko (stream) | t800
    adult: bool  # el pack contiene contenido para adultos -> puertas de acceso más estrictas
    persona_name: str
    persona_file: Path
    # Vida interior
    heartbeat_minutes: int
    spontaneous_per_day: int
    quiet_hours: tuple[int, int]
    # Herramientas
    searxng_url: str
    web_search: bool
    # Imágenes (ComfyUI, normalmente vía el proxy del orquestador que enciende/apaga la GPU bajo demanda)
    images_enabled: bool
    comfy_url: str
    comfy_workflow: Path
    comfy_timeout: float
    comfy_output_dir: Path | None  # salida de ComfyUI: permite recoger la imagen del disco si el orquestador ya lo apagó
    image_style: str
    image_negative: str
    image_wait_seconds: float  # cuánto espera una charla a que termine una imagen en curso
    image_hair: str  # pelo por defecto si la escena no lo menciona (vacío = ninguno)
    image_backend: str  # comfy | qwen (qwen = qwen_imgd headless vía el orquestador, sin ComfyUI)
    qwen_url: str
    qwen_width: int
    qwen_height: int
    # Voz (xtts-voice-service; toggle por canal con {prefix}voice on|off en Discord)
    tts_enabled: bool
    tts_url: str
    tts_language: str
    # Sleep companion (charla autónoma en loop por voz; {prefix}sleep on|off)
    sleep_max_minutes: float
    sleep_pause_seconds: float
    # Dolls (avatares VRM por voz, manejados por un director externo): todas corren el mismo SO (esta persona) y cada una tiene su experiencia.
    # main_doll = este agente (su data/ de siempre); extra_dolls = (id, nombre) con data/dolls/<id> y colección propia.
    main_doll: str = "rose"
    extra_dolls: tuple[tuple[str, str], ...] = ()
    doll_serve_port: int = 0  # 0 = sin WebSocket de dolls dentro de `run`


def load() -> Config:
    llm_url = os.getenv("LLM_URL", "http://127.0.0.1:8081").rstrip("/")
    data_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    language = os.getenv("AGENT_LANGUAGE", "en").strip().lower()[:2]
    pack = os.getenv("PERSONA_PACK", "neutral").strip().lower()
    adult = pack not in SFW_PACKS
    default_persona = next((c for c in (ROOT / "prompts" / f"persona.core.{pack}.{language}.md",
                                        ROOT / "prompts" / f"persona.core.{pack}.en.md") if c.exists()),
                           ROOT / "prompts" / "persona.core.neutral.en.md")
    return Config(
        discord_token=os.getenv("DISCORD_BOT_TOKEN", ""),
        allowed_channels=_ids(os.getenv("ALLOWED_CHANNEL_IDS", "")),
        allowed_users=_ids(os.getenv("ALLOWED_USER_IDS", "")),
        operator_ids=_ids(os.getenv("OPERATOR_IDS", "0")) | {0},
        allow_dms=_b("ALLOW_DMS", True),
        require_nsfw_channel=_b("REQUIRE_NSFW_CHANNEL", adult),
        respond_to_all_in_allowed=_b("RESPOND_TO_ALL_IN_ALLOWED", True),
        command_prefix=os.getenv("COMMAND_PREFIX", "!"),
        history_limit=int(os.getenv("HISTORY_LIMIT", "12")),
        llm_url=llm_url,
        llm_deep_url=(os.getenv("LLM_DEEP_URL") or llm_url).rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "local"),
        llm_timeout=float(os.getenv("LLM_TIMEOUT", "180")),
        deep_thinking=_b("DEEP_THINKING", True),
        data_dir=data_dir,
        qdrant_url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
        collection=os.getenv("QDRANT_COLLECTION", "agent_memory"),
        embed_backend=os.getenv("EMBED_BACKEND", "st").lower(),
        embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-m3"),
        embed_url=os.getenv("EMBED_URL", "").rstrip("/"),
        min_sim=float(os.getenv("MIN_SIM", "0.25")),
        language=language,
        persona_pack=pack,
        adult=adult,
        persona_name=os.getenv("PERSONA_NAME", "Blackrose"),
        persona_file=Path(os.getenv("PERSONA_FILE") or str(default_persona)),
        heartbeat_minutes=int(os.getenv("HEARTBEAT_MINUTES", "20")),
        spontaneous_per_day=int(os.getenv("SPONTANEOUS_PER_DAY", "3")),
        quiet_hours=_hours(os.getenv("QUIET_HOURS", "1-9")),
        searxng_url=os.getenv("SEARXNG_URL", "").rstrip("/"),
        web_search=_b("WEB_SEARCH", True),
        images_enabled=_b("IMAGES", True),
        comfy_url=os.getenv("COMFYUI_URL", "http://127.0.0.1:9188").rstrip("/"),
        comfy_workflow=Path(os.getenv("COMFYUI_WORKFLOW") or str(ROOT / "workflows" / "dream_sdxl.json")),
        comfy_timeout=float(os.getenv("COMFYUI_TIMEOUT", "420")),
        comfy_output_dir=Path(os.environ["COMFYUI_OUTPUT_DIR"]) if os.getenv("COMFYUI_OUTPUT_DIR") else None,
        image_style=os.getenv("IMAGE_STYLE_PREFIX") or (_IMAGE_STYLE_QWEN if _image_backend() == "qwen" else _IMAGE_STYLE_TAGS),
        image_negative=os.getenv("IMAGE_NEGATIVE", "lowres, worst quality, low quality, blurry, bad anatomy, deformed, extra limbs, "
                                 "watermark, text, signature, child, loli, young, teen, celebrity"),
        image_wait_seconds=float(os.getenv("IMAGE_WAIT_SECONDS") or "600"),
        image_hair=os.getenv("IMAGE_DEFAULT_HAIR", _IMAGE_HAIR_QWEN if _image_backend() == "qwen" else ""),
        image_backend=_image_backend(),
        qwen_url=(os.getenv("QWEN_IMAGE_URL") or "http://127.0.0.1:9190").rstrip("/"),
        qwen_width=int(os.getenv("QWEN_IMAGE_WIDTH") or "0"),    # 0 = automático según el encuadre
        qwen_height=int(os.getenv("QWEN_IMAGE_HEIGHT") or "0"),
        tts_enabled=_b("TTS_ENABLED", False),
        tts_url=os.getenv("TTS_URL", "http://127.0.0.1:8020/tts").rstrip("/"),
        tts_language=os.getenv("TTS_LANGUAGE") or language,  # "" (vacío en .env, no solo ausente) también cae al default
        sleep_max_minutes=float(os.getenv("SLEEP_MAX_MINUTES", "45")),
        sleep_pause_seconds=float(os.getenv("SLEEP_PAUSE_SECONDS", "6")),
        main_doll=os.getenv("MAIN_DOLL") or "rose",
        extra_dolls=_dolls(os.getenv("EXTRA_DOLLS", "")),
        doll_serve_port=int(os.getenv("DOLL_SERVE_PORT") or "0"),
    )
