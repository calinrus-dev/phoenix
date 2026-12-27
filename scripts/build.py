#!/usr/bin/env python3
"""Build orchestrator for Phoenix C11 PAL (core + GPU + clean-room codecs) and Mojo 1.2 binaries."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
PAL_DIR = ROOT / "pal"
STOLAS_PAL_DIR = ROOT / "deps" / "stolas" / "pal"
PAL_SOURCES = (
    STOLAS_PAL_DIR / "stolas_os.c",
    STOLAS_PAL_DIR / "stolas_jobs.c",
    PAL_DIR / "phx_gpu.c",
    PAL_DIR / "phx_vk.c",
    PAL_DIR / "phx_vk_fdtd.c",
    PAL_DIR / "phx_codecs.c",
    PAL_DIR / "phx_codecs_av1.c",
    PAL_DIR / "phx_codecs_h264.c",
    PAL_DIR / "phx_codecs_audio.c",
    PAL_DIR / "phx_nvcodec.c",
    PAL_DIR / "phx_audio_io.c",
    PAL_DIR / "phx_audio_backends.c",
    PAL_DIR / "phx_audio_stream.c",
)
PAL_LIB = BUILD_DIR / "libphoenix_pal.a"
CLI_BIN = BUILD_DIR / "phoenix"

OPTIONAL_CODECS: tuple[tuple[str, str], ...] = (
    ("dav1d", "PHX_HAVE_DAV1D"),
    ("SvtAv1Enc", "PHX_HAVE_SVTAV1"),
    ("openh264", "PHX_HAVE_OPENH264"),
    ("opus", "PHX_HAVE_OPUS"),
    ("flac", "PHX_HAVE_FLAC"),
)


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


def _find_host_cc() -> str:
    """Prefer system C compiler when linking host libraries to avoid conda sysroot glibc mismatch."""
    for path in ("/usr/bin/clang", "/usr/bin/gcc", "/usr/bin/cc"):
        if Path(path).exists():
            return path
    return _find_tool(("clang", "gcc", "cc"))


def detect_codec_flags() -> tuple[list[str], list[str]]:
    """Queries pkg-config for clean-room BSD codec libraries and returns (cflags, ldflags)."""
    cflags: list[str] = []
    ldflags: list[str] = []
    pkg_cfg = shutil.which("pkg-config")
    if not pkg_cfg:
        return cflags, ldflags

    seen_inc: set[str] = set()
    for pkg_name, macro in OPTIONAL_CODECS:
        chk = subprocess.run([pkg_cfg, "--exists", pkg_name], capture_output=True)
        if chk.returncode != 0:
            continue
        cflags.append(f"-D{macro}=1")
        incdir = subprocess.check_output([pkg_cfg, "--variable=includedir", pkg_name], text=True).strip()
        if incdir and incdir not in seen_inc and Path(incdir).exists():
            seen_inc.add(incdir)
            cflags.extend(["-isystem", incdir])
        cf = subprocess.check_output([pkg_cfg, "--cflags", pkg_name], text=True).strip()
        lf = subprocess.check_output([pkg_cfg, "--libs", pkg_name], text=True).strip()
        if cf:
            cflags.extend(shlex.split(cf))
        libdir = subprocess.check_output([pkg_cfg, "--variable=libdir", pkg_name], text=True).strip()
        for tok in shlex.split(lf):
            if tok.startswith("-l") and libdir:
                so_path = Path(libdir) / f"lib{tok[2:]}.so"
                if so_path.exists():
                    ldflags.append(str(so_path))
                    continue
            ldflags.append(tok)
    return cflags, ldflags


def mojo_linker_args() -> list[str]:
    """Returns `-Xlinker` argument list to link libphoenix_pal.a, POSIX libs, and detected codecs."""
    _, codec_ld = detect_codec_flags()
    args = [
        "-Xlinker",
        str(PAL_LIB),
        "-Xlinker",
        "-lpthread",
        "-Xlinker",
        "-ldl",
    ]
    for flag in codec_ld:
        args.extend(["-Xlinker", flag])
    return args


def build_pal() -> Path:
    cc = _find_host_cc()
    ar = _find_tool(("llvm-ar", "ar"))
    obj_dir = BUILD_DIR / "pal"
    obj_dir.mkdir(parents=True, exist_ok=True)
    codec_cf, _ = detect_codec_flags()

    expected_objs = {src.stem + ".o" for src in PAL_SOURCES}
    for stale in obj_dir.glob("*.o"):
        if stale.name not in expected_objs:
            stale.unlink()

    objs: list[str] = []
    for src in PAL_SOURCES:
        obj = obj_dir / (src.stem + ".o")
        cmd = [
            cc,
            "-std=c11",
            "-O3",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            "-I",
            str(PAL_DIR),
            "-I",
            str(STOLAS_PAL_DIR),
        ]
        if src.name.startswith("phx_codecs"):
            cmd.extend(codec_cf)
        elif src.name == "phx_nvcodec.c":
            cmd.append("-Wno-unused-const-variable")
        cmd.extend(["-c", str(src), "-o", str(obj)])
        _run(cmd, env=_mojo_env())
        objs.append(str(obj))

    if PAL_LIB.exists():
        PAL_LIB.unlink()
    _run([ar, "rcs", str(PAL_LIB), *objs])
    return PAL_LIB


def test_pal() -> None:
    cc = _find_host_cc()
    out_bin = BUILD_DIR / "tests" / "test_pal_asan"
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    codec_cf, codec_ld = detect_codec_flags()
    cmd = [
        cc,
        "-std=c11",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-const-variable",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-pthread",
        "-I",
        str(PAL_DIR),
        "-I",
        str(STOLAS_PAL_DIR),
        *codec_cf,
        *[str(s) for s in PAL_SOURCES],
        str(ROOT / "tests" / "test_pal.c"),
        "-o",
        str(out_bin),
        "-ldl",
        *codec_ld,
    ]
    _run(cmd, env=_mojo_env())
    env = os.environ.copy()
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    print("+", str(out_bin), flush=True)
    subprocess.run([str(out_bin)], cwd=ROOT, env=env, check=True)

    tsan_bin = BUILD_DIR / "tests" / "test_audio_tsan"
    tsan_base = [
        cc,
        "-std=c11",
        "-O2",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=thread",
        "-fno-omit-frame-pointer",
        "-pthread",
        "-I",
        str(PAL_DIR),
        "-I",
        str(STOLAS_PAL_DIR),
        str(STOLAS_PAL_DIR / "stolas_os.c"),
        str(STOLAS_PAL_DIR / "stolas_jobs.c"),
    ]
    tsan_cmd = [
        *tsan_base,
        str(PAL_DIR / "phx_audio_io.c"),
        str(PAL_DIR / "phx_audio_backends.c"),
        str(PAL_DIR / "phx_audio_stream.c"),
        str(ROOT / "tests" / "test_audio_tsan.c"),
        "-o",
        str(tsan_bin),
        "-ldl",
    ]
    _run(tsan_cmd, env=_mojo_env())
    tsan_env = os.environ.copy()
    tsan_env["TSAN_OPTIONS"] = "halt_on_error=1:second_deadlock_stack=1"
    print("+", str(tsan_bin), flush=True)
    subprocess.run([str(tsan_bin)], cwd=ROOT, env=tsan_env, check=True)

    if sys.platform == "linux":
        for sanitizer, run_env in (("address,undefined", env), ("thread", tsan_env)):
            recovery = out_bin.parent / f"test_audio_recovery_{sanitizer.split(',')[0]}"
            flags = [f"-fsanitize={sanitizer}" if arg == "-fsanitize=thread" else arg for arg in tsan_base]
            _run([*flags, str(ROOT / "tests" / "test_audio_recovery.c"), "-o", str(recovery), "-ldl"], env=_mojo_env())
            subprocess.run([str(recovery)], cwd=ROOT, env=run_env, check=True, timeout=60)

    dispatch = out_bin.parent / "test_dispatch_tsan"
    _run([*tsan_base, str(ROOT / "tests" / "test_dispatch.c"), "-o", str(dispatch), "-ldl"], env=_mojo_env())
    subprocess.run([str(dispatch)], cwd=ROOT, env=tsan_env, check=True, timeout=30)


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
        *mojo_linker_args(),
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
