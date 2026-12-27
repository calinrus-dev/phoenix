#!/usr/bin/env python3
"""Builds consumable Phoenix artifacts: standalone `.mojoc` packages, source tarball, relocatable bundle, SHA256SUMS."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
PKG_DIR = DIST_DIR / "packages"
VERSION = "0.4.0"

sys.path.insert(0, str(ROOT / "scripts"))
from build import _find_host_cc, build_cli, detect_codec_flags  # noqa: E402

# Ordered by DAG topological dependency so each `.mojoc` resolves only already-built `.mojoc` deps.
PACKAGE_DAG: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("phx_audio", ()),
    ("phx_core", ()),
    ("phx_io", ("phx_audio", "phx_core")),
    ("phx_dsp", ("phx_audio", "phx_core")),
    ("phx_codec", ("phx_core",)),
    ("phx_graph", ("phx_audio", "phx_core", "phx_dsp")),
)

# Each belongs to one PAL source, and the archive already contains what it defines.
PRIVATE_PAL_HEADERS = frozenset({
    "phx_audio_aaudio.h",
    "phx_audio_alsa.h",
    "phx_audio_coreaudio.h",
    "phx_audio_wasapi.h",
    "phx_gpu_kernels.h",
    "phx_gpu_runtime.h",
    "phx_vk_abi.h",
    "phx_vk_runtime.h",
})


def _mojo_env() -> dict[str, str]:
    env = os.environ.copy()
    if Path("/usr/bin/ld").exists():
        env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    return env


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def build_packages() -> list[Path]:
    """Precompiles standalone `.mojoc` packages into `dist/packages/` with strict DAG isolation."""
    mojo = shutil.which("mojo")
    if not mojo:
        raise RuntimeError("mojo not found on PATH")
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    for pkg, deps in PACKAGE_DAG:
        out_mojoc = PKG_DIR / f"{pkg}.mojoc"
        cmd = [mojo, "precompile", "--Werror"]
        if deps:
            cmd.extend(["-I", str(PKG_DIR)])
        cmd.extend([str(ROOT / "src" / pkg), "-o", str(out_mojoc)])
        _run(cmd, env=_mojo_env())
        built.append(out_mojoc)
    return built


def _add_dir_to_tar(tf: tarfile.TarFile, src_dir: Path, arc_prefix: str) -> None:
    for p in sorted(src_dir.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".o"):
            continue
        rel = p.relative_to(src_dir).as_posix()
        tf.add(p, arcname=f"{arc_prefix}/{rel}", recursive=False)


def build_source_tarball() -> Path:
    """Creates a Mojo-compiler-version-independent source tarball of standalone Phoenix libraries + PAL."""
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"phoenix-libs-src-{VERSION}"
    tar_path = DIST_DIR / f"{stem}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for pkg, _ in PACKAGE_DAG:
            _add_dir_to_tar(tf, ROOT / "src" / pkg, f"{stem}/src/{pkg}")
        _add_dir_to_tar(tf, ROOT / "pal", f"{stem}/pal")
        stolas_pal = ROOT / "deps" / "stolas" / "pal"
        for sf in ("stolas_abi.h", "stolas_os.h", "stolas_os.c", "stolas_jobs.h", "stolas_jobs.c"):
            tf.add(stolas_pal / sf, arcname=f"{stem}/deps/stolas/pal/{sf}", recursive=False)
        for doc_file in ("LICENSE-MIT", "LICENSE-APACHE", "README.md"):
            fp = ROOT / doc_file
            if fp.exists():
                tf.add(fp, arcname=f"{stem}/{doc_file}")
    print(f"PACKAGED {tar_path.relative_to(ROOT)} ({tar_path.stat().st_size} bytes)", flush=True)
    return tar_path


def build_relocatable_bundle() -> Path:
    """Builds relocatable CLI + C11 PAL static archive + headers + relocatable pkg-config bundle."""
    build_cli(opt_level="3", bitexact=False)
    arch = platform.machine().lower()
    sys_name = platform.system().lower()
    stem = f"phoenix-{VERSION}-{sys_name}-{arch}"
    bundle_dir = DIST_DIR / stem
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)

    bin_dir = bundle_dir / "bin"
    lib_dir = bundle_dir / "lib"
    inc_dir = bundle_dir / "include" / "phoenix"
    pc_dir = lib_dir / "pkgconfig"
    lic_dir = bundle_dir / "licenses"
    for d in (bin_dir, lib_dir, inc_dir, pc_dir, lic_dir):
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ROOT / "build" / "phoenix", bin_dir / "phoenix")
    shutil.copy2(ROOT / "build" / "libphoenix_pal.a", lib_dir / "libphoenix_pal.a")
    for hdr in sorted((ROOT / "pal").glob("phx_*.h")):
        if hdr.name not in PRIVATE_PAL_HEADERS:
            shutil.copy2(hdr, inc_dir / hdr.name)
    stolas_pal = ROOT / "deps" / "stolas" / "pal"
    for shdr in ("stolas_abi.h", "stolas_os.h", "stolas_jobs.h"):
        shutil.copy2(stolas_pal / shdr, inc_dir / shdr)

    # Exercise the staged headers and archive without any checkout include paths.
    consumer = ROOT / "build" / "test_dispatch_bundle"
    _run([_find_host_cc(), "-std=c11", "-O2", "-I", str(inc_dir), str(ROOT / "tests" / "test_dispatch.c"),
          str(lib_dir / "libphoenix_pal.a"), "-pthread", "-o", str(consumer)])
    subprocess.run([str(consumer)], check=True, timeout=30)

    for lic in ("LICENSE-MIT", "LICENSE-APACHE"):
        fp = ROOT / lic
        if fp.exists():
            shutil.copy2(fp, lic_dir / lic)

    _, codec_ld = detect_codec_flags()
    extra_priv = " ".join(codec_ld)
    pc_text = "\n".join([
        "prefix=${pcfiledir}/../..",
        "exec_prefix=${prefix}",
        "libdir=${exec_prefix}/lib",
        "includedir=${prefix}/include",
        "",
        "Name: phoenix-pal",
        "Description: Phoenix clean-room C11 multimedia platform abstraction layer (MIT OR Apache-2.0)",
        f"Version: {VERSION}",
        "Libs: -L${libdir} -lphoenix_pal",
        f"Libs.private: -lpthread -ldl {extra_priv}".rstrip(),
        "Cflags: -I${includedir} -I${includedir}/phoenix",
        "",
    ])
    (pc_dir / "phoenix-pal.pc").write_text(pc_text, encoding="utf-8")

    audio_pc_text = "\n".join([
        "prefix=${pcfiledir}/../..",
        "exec_prefix=${prefix}",
        "libdir=${exec_prefix}/lib",
        "includedir=${prefix}/include",
        "",
        "Name: phoenix-audio",
        "Description: Phoenix freestanding C11 real-time audio I/O & lock-free SPSC ABI (MIT OR Apache-2.0)",
        f"Version: {VERSION}",
        "Libs: -L${libdir} -lphoenix_pal",
        "Libs.private: -lpthread -ldl",
        "Cflags: -I${includedir} -I${includedir}/phoenix",
        "",
    ])
    (pc_dir / "phoenix-audio.pc").write_text(audio_pc_text, encoding="utf-8")

    tar_path = DIST_DIR / f"{stem}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        _add_dir_to_tar(tf, bundle_dir, stem)
    print(f"PACKAGED {tar_path.relative_to(ROOT)} ({tar_path.stat().st_size} bytes)", flush=True)
    return tar_path


def write_sha256sums(files: list[Path]) -> Path:
    sums_path = DIST_DIR / "SHA256SUMS"
    lines: list[str] = []
    for f in sorted(files):
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        rel = f.relative_to(DIST_DIR).as_posix()
        lines.append(f"{h}  {rel}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {sums_path.relative_to(ROOT)} ({len(lines)} entries)", flush=True)
    return sums_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Package Phoenix standalone libs and release bundles")
    parser.add_argument("--packages-only", action="store_true", help="Precompile standalone .mojoc packages only")
    parser.add_argument("--dist", action="store_true", help="Build .mojoc packages, source tarball, CLI+PAL bundle, and SHA256SUMS")
    args = parser.parse_args()

    if args.packages_only and not args.dist:
        built = build_packages()
        print(f"PASS build-packages | {len(built)} standalone .mojoc packages in dist/packages/")
        return 0

    built_pkgs = build_packages()
    src_tar = build_source_tarball()
    bundle_tar = build_relocatable_bundle()
    write_sha256sums([*built_pkgs, src_tar, bundle_tar])
    print("PASS dist | .mojoc packages + source tarball + relocatable bundle + pkg-config + SHA256SUMS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
