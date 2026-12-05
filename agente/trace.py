"""Formato común de la traza de un turno (`Agent.last_trace`) para la TUI y el CLI plano."""
from __future__ import annotations


def _one(text: str, n: int = 150) -> str:
    """Una sola línea, recortada."""
    t = " ".join(str(text).split())
    return t if len(t) <= n else t[: n - 1] + "…"


def total_secs(t: dict) -> float:
    return sum(t["secs"].values())


def summary(t: dict) -> str:
    """Título corto del bloque desplegable."""
    tool = t["router"][0]
    return f"debug · {t['mode']} · {tool} · {total_secs(t):.1f}s"


def rows(t: dict) -> list[tuple[str, str]]:
    s = t["secs"]
    out = [
        ("mode", t["mode"]),
        ("need", t["need"]),
        ("emotion", t["emotion"]),
        ("layers", " | ".join(t["layers"])),
        ("router", f"{t['router'][0]} {t['router'][1]!r}" + (f" → {t['tool_out']!r}" if t["tool_out"] else "")),
        ("profile", _one(t["facts"].replace("\n", " ; ") or "(empty)", 220)),
    ]
    out += [("memory", _one(f"[{typ} {score}] {text}")) for score, typ, text in t["memories"]] or [("memory", "(none)")]
    out += [("canon", _one(c, 110)) for c in t.get("canon", [])]
    out.append(("note", _one(t["note"] or "(none)", 400)))
    out.append(("timing", f"router {s['router']:.1f}s · think {s['retrieve+think']:.1f}s · "
                          f"answer {s['answer']:.1f}s · system {t['system_chars']} chars"))
    return out
