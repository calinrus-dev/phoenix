#!/usr/bin/env python3
"""Build orchestrator for Phoenix C11 PAL and Mojo 1.2 native binaries."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
PAL_SRC = ROOT / "pal" / "phx_pal.c"
PAL_OBJ = BUILD_DIR / "pal" / "phx_pal.o"
PAL_LIB = BUILD_DIR / "libphoenix_pal.a"
CLI_BIN = BUILD_DIR / "phoenix"


def _find_tool(candidates: tuple[str, ...]) -> str:
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError(f"Required tool not found on PATH: {', '.join(candidates)}")


def _mojo_env() -> dict[str, str]:
    """Ensure host /usr/bin precedes conda binutils ld to avoid glibc/sysroot mismatch."""
    env = os.environ.copy()
    if Path("/usr/bin/ld").exists():
        env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    return env


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def build_pal() -> Path:
    cc = _find_tool(("clang", "cc", "gcc"))
    ar = _find_tool(("llvm-ar", "ar"))
    PAL_OBJ.parent.mkdir(parents=True, exist_ok=True)
    _run([
        cc,
        "-std=c11",
        "-O3",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        "-c",
        str(PAL_SRC),
        "-o",
        str(PAL_OBJ),
    ])
    _run([ar, "rcs", str(PAL_LIB), str(PAL_OBJ)])
    return PAL_LIB


def test_pal() -> None:
    cc = _find_tool(("clang", "gcc"))
    out_bin = BUILD_DIR / "tests" / "test_pal_asan"
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        cc,
        "-std=c11",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-pthread",
        str(PAL_SRC),
        str(ROOT / "tests" / "test_pal.c"),
        "-o",
        str(out_bin),
    ]
    _run(cmd)
    env = os.environ.copy()
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    print("+", str(out_bin), flush=True)
    subprocess.run([str(out_bin)], cwd=ROOT, env=env, check=True)


def build_cli(opt_level: str = "3", bitexact: bool = False) -> Path:
    build_pal()
    mojo = _find_tool(("mojo",))
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        mojo,
        "build",
        f"-O{opt_level}",
        "--Werror",
        "-I",
        str(ROOT / "src"),
    ]
    if bitexact:
        cmd.extend(["--fp-mode", "contract=off"])
    cmd.extend([
        str(ROOT / "src" / "phx_cli" / "main.mojo"),
        "-o",
        str(CLI_BIN),
        "-Xlinker",
        str(PAL_LIB),
        "-Xlinker",
        "-lpthread",
    ])
    _run(cmd, env=_mojo_env())
    return CLI_BIN


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phoenix C11 PAL and CLI binary")
    parser.add_argument("--pal-only", action="store_true", help="Build only libphoenix_pal.a")
    parser.add_argument("--test-pal", action="store_true", help="Run C11 PAL ASan/UBSan test gate")
    parser.add_argument("--opt", default="3", choices=("0", "1", "2", "3"))
    parser.add_argument("--bitexact", action="store_true", help="Disable FP contraction (--fp-mode contract=off)")
    args = parser.parse_args()

    if args.test_pal:
        test_pal()
        return 0
    if args.pal_only:
        build_pal()
        return 0
    build_cli(opt_level=args.opt, bitexact=args.bitexact)
    return 0


if __name__ == "__main__":
    sys.exit(main())
