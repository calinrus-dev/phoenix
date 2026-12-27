#!/usr/bin/env python3
"""Static architecture, layering, FFI boundary, and documentation hygiene gate for Phoenix."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LAYER_ALLOWED_DEPS: dict[str, frozenset[str]] = {
    "phx_audio": frozenset({"phx_audio"}),
    "phx_core": frozenset({"phx_core"}),
    "phx_io": frozenset({"phx_audio", "phx_core", "phx_io"}),
    "phx_dsp": frozenset({"phx_audio", "phx_core", "phx_dsp"}),
    "phx_codec": frozenset({"phx_core", "phx_codec"}),
    "phx_graph": frozenset({"phx_audio", "phx_core", "phx_dsp", "phx_graph"}),
    "phx_cli": frozenset({"phx_audio", "phx_core", "phx_io", "phx_dsp", "phx_codec", "phx_graph", "phx_cli"}),
}

HARD_LINE_CAP = 800

# Written by scripts/compile_shaders.py.
GENERATED_PAL_HEADERS = frozenset({"phx_vk_spv.h", "phx_vk_fdtd_spv.h"})

IMPORT_FROM_RE = re.compile(r"^\s*from\s+(\.+[A-Za-z0-9_.]*|[A-Za-z_][A-Za-z0-9_.]*)\s+import\b")
IMPORT_PLAIN_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.]*)")
PYTHON_IMPORT_RE = re.compile(r"(?:^|\s)(?:from|import)\s+(?:std\.)?python\b")
EXTERNAL_CALL_RE = re.compile(r"\bexternal_call\b")
LIBAV_RE = re.compile(r"\b(?:libavcodec|libavformat|libavutil|libavfilter|libswscale|libswresample)\b")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def check_mojo_sources(errors: list[str]) -> int:
    src_dir = ROOT / "src"
    if not src_dir.exists():
        return 0
    count = 0
    for path in sorted(src_dir.rglob("*.mojo")):
        count += 1
        rel = path.relative_to(ROOT).as_posix()
        parts = path.relative_to(src_dir).parts
        pkg = parts[0]
        if pkg not in LAYER_ALLOWED_DEPS:
            errors.append(f"{rel}: unknown top-level package '{pkg}'")
            continue

        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if len(lines) > HARD_LINE_CAP:
            errors.append(f"{rel}: {len(lines)} lines exceeds hard cap ({HARD_LINE_CAP})")

        allowed = LAYER_ALLOWED_DEPS[pkg]
        for lineno, line in enumerate(lines, start=1):
            stripped = line.split("#", 1)[0]
            if PYTHON_IMPORT_RE.search(stripped):
                errors.append(f"{rel}:{lineno}: Python interop is forbidden in src/")
            if EXTERNAL_CALL_RE.search(stripped) and not (
                rel.startswith("src/phx_core/pal") and rel.endswith(".mojo")
            ):
                errors.append(f"{rel}:{lineno}: external_call is only permitted in src/phx_core/pal*.mojo")
            if LIBAV_RE.search(stripped):
                errors.append(f"{rel}:{lineno}: libav* reference forbidden in clean-room core")

            m_from = IMPORT_FROM_RE.match(stripped)
            m_imp = IMPORT_PLAIN_RE.match(stripped)
            target = m_from.group(1) if m_from else (m_imp.group(1) if m_imp else None)
            if target and not target.startswith("."):
                top = target.split(".", 1)[0]
                if top in LAYER_ALLOWED_DEPS and top not in allowed:
                    errors.append(
                        f"{rel}:{lineno}: forbidden layer import '{top}' from '{pkg}' "
                        f"(allowed: {sorted(allowed)})"
                    )
    return count


def check_pal_sources(errors: list[str]) -> int:
    count = 0
    for path in sorted((ROOT / "pal").glob("*.[ch]")):
        if path.name in GENERATED_PAL_HEADERS:
            continue
        count += 1
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) > HARD_LINE_CAP:
            errors.append(f"pal/{path.name}: {len(lines)} lines exceeds hard cap ({HARD_LINE_CAP})")
    return count


def check_markdown_links(errors: list[str]) -> int:
    md_files = [
        p for p in sorted(ROOT.rglob("*.md"))
        if ".pixi" not in p.parts and "build" not in p.parts and "deps" not in p.parts
    ]
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        for m in MD_LINK_RE.finditer(text):
            raw = m.group(1).strip()
            if not raw or raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_part = raw.split("#", 1)[0]
            if not target_part:
                continue
            resolved = (path.parent / target_part).resolve()
            if not resolved.exists():
                errors.append(f"{path.relative_to(ROOT).as_posix()}: broken link '{raw}'")
    return len(md_files)


def main() -> int:
    errors: list[str] = []
    mojo_count = check_mojo_sources(errors)
    pal_count = check_pal_sources(errors)
    md_count = check_markdown_links(errors)

    if errors:
        for err in errors:
            print("HYGIENE ERROR:", err, file=sys.stderr)
        return 1

    print(
        f"PASS hygiene | {mojo_count} Mojo sources checked, {pal_count} handwritten PAL sources checked, "
        f"{md_count} Markdown files checked, 0 size/layering/FFI/link violations"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
