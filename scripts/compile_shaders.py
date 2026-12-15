#!/usr/bin/env python3
"""Compiles pal/shaders/*.comp GLSL 450 Vulkan Compute shaders into embedded SPIR-V C header pal/phx_vk_spv.h."""

from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER_DIR = ROOT / "pal" / "shaders"
OUT_HDR = ROOT / "pal" / "phx_vk_spv.h"

SHADERS = (
    ("phx_spv_noscale", SHADER_DIR / "yuv420_fused_noscale.comp"),
    ("phx_spv_h_scale", SHADER_DIR / "yuv420_h_scale.comp"),
    ("phx_spv_v_scale", SHADER_DIR / "yuv420_v_scale.comp"),
)
FDTD_HDR = ROOT / "pal" / "phx_vk_fdtd_spv.h"
FDTD_SHADERS = (
    ("phx_spv_fdtd_wave", SHADER_DIR / "fdtd_wave.comp"),
)


def _emit_header(glslc: str, out_hdr: Path, guard: str, shaders: tuple[tuple[str, Path], ...]) -> None:
    lines = [
        "/* Auto-generated embedded SPIR-V 1.3 Vulkan Compute shaders (scripts/compile_shaders.py). */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
    ]
    with tempfile.TemporaryDirectory(prefix="phx_spv_") as td:
        for sym, src in shaders:
            spv_out = Path(td) / f"{sym}.spv"
            subprocess.run(
                [glslc, "--target-env=vulkan1.1", "-O", str(src), "-o", str(spv_out)],
                check=True,
            )
            data = spv_out.read_bytes()
            assert len(data) % 4 == 0
            words = struct.unpack(f"<{len(data) // 4}I", data)
            lines.append(f"static const uint32_t {sym}[{len(words)}] = {{")
            for i in range(0, len(words), 8):
                chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")
    lines.append(f"#endif /* {guard} */")
    out_hdr.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"GENERATED {out_hdr.relative_to(ROOT)} ({out_hdr.stat().st_size} bytes)")


def main() -> int:
    glslc = shutil.which("glslc")
    if not glslc:
        print("ERROR: glslc not found on PATH", file=sys.stderr)
        return 1
    _emit_header(glslc, OUT_HDR, "PHOENIX_VK_SPV_H", SHADERS)
    _emit_header(glslc, FDTD_HDR, "PHOENIX_VK_FDTD_SPV_H", FDTD_SHADERS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
