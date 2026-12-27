#!/usr/bin/env python3
"""Verifies each standalone Phoenix Mojo package compiles and passes tests in an isolated include tree."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build import mojo_linker_args  # noqa: E402

STANDALONE_PACKAGES: dict[str, tuple[str, ...]] = {
    "phx_audio": ("phx_audio",),
    "phx_core": ("phx_core",),
    "phx_io": ("phx_audio", "phx_core", "phx_io"),
    "phx_dsp": ("phx_audio", "phx_core", "phx_dsp"),
    "phx_codec": ("phx_core", "phx_codec"),
    "phx_graph": ("phx_audio", "phx_core", "phx_dsp", "phx_graph"),
}

NO_PAL_PACKAGES: frozenset[str] = frozenset({"phx_audio"})

SMOKE_TESTS: dict[str, tuple[str, ...]] = {
    "phx_audio": ("tests/test_audio.mojo", "tests/test_audio_clips.mojo"),
    "phx_core": ("tests/test_core.mojo",),
    "phx_io": ("tests/test_io.mojo",),
    "phx_dsp": ("tests/test_dsp.mojo",),
    "phx_codec": ("tests/test_codec.mojo",),
    "phx_graph": ("tests/test_graph.mojo",),
}


def main() -> int:
    mojo = shutil.which("mojo")
    if not mojo:
        print("ERROR: mojo not found on PATH", file=sys.stderr)
        return 1

    subprocess.run([sys.executable, str(ROOT / "scripts" / "build.py"), "--pal-only"], cwd=ROOT, check=True)

    link_args = mojo_linker_args()
    for pkg, allowed in STANDALONE_PACKAGES.items():
        test_files = [ROOT / rel for rel in SMOKE_TESTS[pkg]]
        for test_file in test_files:
            if not test_file.exists():
                print(f"ERROR: missing standalone test {test_file}", file=sys.stderr)
                return 1
        with tempfile.TemporaryDirectory(prefix=f"phx_iso_{pkg}_") as tmp:
            iso_src = Path(tmp) / "src"
            iso_src.mkdir()
            for dep in allowed:
                shutil.copytree(ROOT / "src" / dep, iso_src / dep)
            pkg_link_args = [] if pkg in NO_PAL_PACKAGES else link_args
            env = os.environ.copy()
            if Path("/usr/bin/ld").exists():
                env["PATH"] = "/usr/bin:" + env.get("PATH", "")
            for test_file in test_files:
                out_bin = Path(tmp) / test_file.stem
                cmd = [
                    mojo,
                    "build",
                    "-O2",
                    "--Werror",
                    "-I",
                    str(iso_src),
                    str(test_file),
                    "-o",
                    str(out_bin),
                    *pkg_link_args,
                ]
                subprocess.run(cmd, cwd=ROOT, env=env, check=True)
                subprocess.run([str(out_bin)], cwd=ROOT, check=True)
            mode = "freestanding/zero-PAL" if pkg in NO_PAL_PACKAGES else "PAL-linked"
            print(f"PASS standalone | {pkg} ({mode}; allowed deps: {', '.join(allowed)})", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
