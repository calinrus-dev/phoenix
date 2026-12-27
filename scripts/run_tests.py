#!/usr/bin/env python3
"""Compiles and runs Phoenix Mojo 1.2 test suites with --Werror and static C11 PAL linkage."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build import mojo_linker_args  # noqa: E402

BUILD_TESTS = ROOT / "build" / "tests"
PAL_LIB = ROOT / "build" / "libphoenix_pal.a"

SUITES: dict[str, str] = {
    "audio": "tests/test_audio.mojo",
    "clips": "tests/test_audio_clips.mojo",
    "core": "tests/test_core.mojo",
    "io": "tests/test_io.mojo",
    "dsp": "tests/test_dsp.mojo",
    "codec": "tests/test_codec.mojo",
    "graph": "tests/test_graph.mojo",
    "cli": "tests/test_cli.py",
    "fuzz": "tests/test_fuzz.py",
    "interop": "tests/test_interop.py",
    "external": "tests/test_external_consumer.py",
}

NO_PAL_SUITES: frozenset[str] = frozenset({"audio", "clips"})


def run_mojo_suite(name: str, rel_path: str) -> None:
    mojo = shutil.which("mojo")
    if not mojo:
        raise RuntimeError("mojo not found on PATH")
    if not PAL_LIB.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build.py"), "--pal-only"], cwd=ROOT, check=True)
    BUILD_TESTS.mkdir(parents=True, exist_ok=True)
    out_bin = BUILD_TESTS / f"test_{name}"
    link_args = [] if name in NO_PAL_SUITES else mojo_linker_args()
    cmd = [
        mojo,
        "build",
        "-O3",
        "--Werror",
        "-I",
        str(ROOT / "src"),
        str(ROOT / rel_path),
        "-o",
        str(out_bin),
        *link_args,
    ]
    print("+", " ".join(cmd), flush=True)
    env = os.environ.copy()
    if Path("/usr/bin/ld").exists():
        env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    subprocess.run([str(out_bin)], cwd=ROOT, check=True)


def run_cli_suite(name: str, rel_path: str) -> None:
    if name != "external":
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build.py")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / rel_path)], cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phoenix test suites")
    parser.add_argument("--suite", required=True, choices=tuple(SUITES.keys()))
    args = parser.parse_args()
    rel = SUITES[args.suite]
    if rel.endswith(".py"):
        run_cli_suite(args.suite, rel)
    else:
        run_mojo_suite(args.suite, rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
