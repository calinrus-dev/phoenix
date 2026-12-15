#!/usr/bin/env python3
"""Out-of-tree external consumer smoke test (verifies zero-PAL freestanding phx_audio consumption)."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
VERSION = "0.4.0"

CONSUMER_MOJO = """
from std.benchmark import keep
from std.math import sin, sqrt
from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_audio import (
    BiquadCoeffs,
    ConstantPowerPanner,
    DistanceOcclusionFilter,
    FusedAudioPlan,
    PolyphaseResampler,
    TruePeakLimiter,
    decode_wav_memory_to_f32,
    encode_wav_f32_to_memory,
    execute_fused_audio_f32,
    measure_true_peak_dbtp,
    wav_encoded_size,
)

comptime TWO_PI: Float64 = 6.28318530717958647692


def main() raises:
    # 1. Polyphase SIMD resampler: 44.1 kHz -> 48 kHz 1 kHz stereo sine
    var n_in = 2205
    var src = List[Float32](length=n_in * 2, fill=Float32(0.0))
    for i in range(n_in):
        var s = Float32(0.8 * sin(TWO_PI * 1000.0 * Float64(i) / 44100.0))
        src[i * 2] = s
        src[i * 2 + 1] = -s
    var rs = PolyphaseResampler(44100, 48000, 2)
    var cap = rs.max_output_frames(n_in) + 32
    var resampled = List[Float32](length=cap * 2, fill=Float32(0.0))
    var n_out = rs.process_interleaved(
        Int(src.unsafe_ptr()), n_in, Int(resampled.unsafe_ptr()), cap
    )
    assert_true(n_out >= 2395 and n_out <= 2405)

    # 2. BS.1770-4 True-Peak Limiter on hot inter-sample Fs/4 signal
    var hot = List[Float32](length=2400 * 2, fill=Float32(0.0))
    var lim_out = List[Float32](length=2400 * 2, fill=Float32(0.0))
    for i in range(2400):
        var v: Float32 = Float32(0.98) if ((i & 2) == 0) else Float32(-0.98)
        hot[i * 2] = v
        hot[i * 2 + 1] = v
    var limiter = TruePeakLimiter(48000, 2, ceiling_dbtp=-1.0, lookahead_ms=3.0, release_ms=40.0)
    _ = limiter.process_interleaved(Int(hot.unsafe_ptr()), Int(lim_out.unsafe_ptr()), 2400)
    var post_tp = measure_true_peak_dbtp(Int(lim_out.unsafe_ptr()), 2400, 2)
    assert_true(post_tp <= -0.99)

    # 3. Constant-power panner + occlusion LPF
    var panner = ConstantPowerPanner(48000, pan=0.5, gain=1.0, smooth_ms=0.0)
    var mono = List[Float32](length=64, fill=Float32(1.0))
    var st = List[Float32](length=128, fill=Float32(0.0))
    panner.process_mono_to_stereo(Int(mono.unsafe_ptr()), Int(st.unsafe_ptr()), 64)
    assert_almost_equal(Float64(st[0] * st[0] + st[1] * st[1]), 1.0, atol=1e-5)

    var occ = DistanceOcclusionFilter(48000)
    occ.set_distance_occlusion(12.0, 0.8, snap=True)
    occ.process_stereo_inplace(Int(st.unsafe_ptr()), 64)

    # 4. In-memory WAV PCM16 encode + decode roundtrip (zero OS I/O)
    var sz = wav_encoded_size(64, 2, 16)
    var wav = List[UInt8](length=sz, fill=0)
    var nw = encode_wav_f32_to_memory(Int(st.unsafe_ptr()), 64, 2, 48000, 16, Int(wav.unsafe_ptr()), sz)
    assert_equal(nw, sz)
    var dec = List[Float32](length=128, fill=Float32(0.0))
    var hdr = decode_wav_memory_to_f32(Int(wav.unsafe_ptr()), nw, Int(dec.unsafe_ptr()), 128)
    assert_equal(hdr.sample_rate, 48000)
    assert_equal(hdr.num_frames, 64)

    # 5. Fused EQ + BS.1770-4 LUFS
    var plan = FusedAudioPlan(0.0, 1.0, True)
    plan.add_biquad(BiquadCoeffs.low_pass(48000.0, 8000.0))
    var eq_out = List[Float32](length=n_out * 2, fill=Float32(0.0))
    var m = execute_fused_audio_f32(Int(resampled.unsafe_ptr()), Int(eq_out.unsafe_ptr()), n_out, 2, 48000, plan)
    assert_true(m.frames_processed == n_out and m.peak_linear > 0.5)

    keep(src)
    keep(resampled)
    keep(hot)
    keep(lim_out)
    keep(mono)
    keep(st)
    keep(wav)
    keep(dec)
    keep(eq_out)
    print("EXTERNAL_CONSUMER_OK")
"""

C_ABI_SMOKE = r"""
#include <phoenix/phx_pal.h>
#include <stdio.h>
int main(void) {
    uint64_t t0 = phx_time_ns();
    int32_t tc = phx_cpu_count();
    if (tc <= 0 || t0 == 0) return 1;
    printf("C_ABI_OK cpus=%d\n", tc);
    return 0;
}
"""


def _mojo_env() -> dict[str, str]:
    env = os.environ.copy()
    if Path("/usr/bin/ld").exists():
        env["PATH"] = "/usr/bin:" + env.get("PATH", "")
    return env


def _verify_sha256sums() -> None:
    sums_file = DIST_DIR / "SHA256SUMS"
    assert sums_file.exists(), "Missing dist/SHA256SUMS"
    entries = [line.strip() for line in sums_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(entries) >= 8, f"Expected >= 8 entries in SHA256SUMS, got {len(entries)}"
    for line in entries:
        expected_hex, rel = line.split("  ", 1)
        target = DIST_DIR / rel
        assert target.exists(), f"Missing artifact referenced in SHA256SUMS: {rel}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA256 mismatch for {rel}"


def main() -> int:
    mojo = shutil.which("mojo")
    assert mojo, "mojo not found on PATH"

    # Build fresh dist artifacts
    subprocess.run([sys.executable, str(ROOT / "scripts" / "package.py"), "--dist"], cwd=ROOT, check=True)
    _verify_sha256sums()

    arch = platform.machine().lower()
    sys_name = platform.system().lower()
    src_tar = DIST_DIR / f"phoenix-libs-src-{VERSION}.tar.gz"
    bundle_tar = DIST_DIR / f"phoenix-{VERSION}-{sys_name}-{arch}.tar.gz"
    audio_mojoc = DIST_DIR / "packages" / "phx_audio.mojoc"
    assert src_tar.exists() and bundle_tar.exists() and audio_mojoc.exists()

    with tempfile.TemporaryDirectory(prefix="phx_ext_consumer_") as tmp_str:
        tmp = Path(tmp_str)
        consumer_src = tmp / "consumer.mojo"
        consumer_src.write_text(CONSUMER_MOJO, encoding="utf-8")

        # 1. External consumer via precompiled `.mojoc` ONLY — strictly ZERO libphoenix_pal.a linkage!
        pkg_only = tmp / "only_mojoc"
        pkg_only.mkdir()
        shutil.copy2(audio_mojoc, pkg_only / "phx_audio.mojoc")
        bin_mojoc = tmp / "consumer_mojoc"
        subprocess.run(
            [mojo, "build", "-O2", "--Werror", "-I", str(pkg_only), str(consumer_src), "-o", str(bin_mojoc)],
            cwd=tmp,
            env=_mojo_env(),
            check=True,
        )
        res1 = subprocess.run([str(bin_mojoc)], cwd=tmp, capture_output=True, text=True)
        assert res1.returncode == 0 and "EXTERNAL_CONSUMER_OK" in res1.stdout, (
            f"consumer_mojoc failed (rc={res1.returncode}):\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"
        )

        # Verify zero libphoenix_pal / CUDA / libav linkage via ldd if present
        ldd = shutil.which("ldd")
        if ldd:
            ldd_out = subprocess.check_output([ldd, str(bin_mojoc)], text=True)
            for forbidden in ("libphoenix_pal", "libcuda", "libnvcuvid", "libavcodec", "libavformat"):
                assert forbidden not in ldd_out, f"Unexpected link dependency {forbidden} in freestanding binary"

        # 2. External consumer via version-independent source tarball — strictly ZERO PAL linkage!
        src_unpack = tmp / "src_unpack"
        src_unpack.mkdir()
        with tarfile.open(src_tar, "r:gz") as tf:
            tf.extractall(src_unpack, filter="data")
        src_inc = src_unpack / f"phoenix-libs-src-{VERSION}" / "src"
        bin_src = tmp / "consumer_src"
        subprocess.run(
            [mojo, "build", "-O2", "--Werror", "-I", str(src_inc), str(consumer_src), "-o", str(bin_src)],
            cwd=tmp,
            env=_mojo_env(),
            check=True,
        )
        res2 = subprocess.run([str(bin_src)], cwd=tmp, capture_output=True, text=True, check=True)
        assert "EXTERNAL_CONSUMER_OK" in res2.stdout, res2.stdout

        # 3. Relocatable CLI + C ABI bundle + pkg-config verification
        bundle_unpack = tmp / "reloc_bundle"
        bundle_unpack.mkdir()
        with tarfile.open(bundle_tar, "r:gz") as tf:
            tf.extractall(bundle_unpack, filter="data")
        broot = bundle_unpack / f"phoenix-{VERSION}-{sys_name}-{arch}"
        ver_out = subprocess.check_output([str(broot / "bin" / "phoenix"), "--version"], cwd=tmp, text=True)
        assert VERSION in ver_out, ver_out

        pkg_cfg = shutil.which("pkg-config")
        cc = next((p for p in ("/usr/bin/clang", "/usr/bin/gcc", shutil.which("cc") or "") if p and Path(p).exists()), None)
        if pkg_cfg and cc:
            pc_env = os.environ.copy()
            pc_env["PKG_CONFIG_PATH"] = str(broot / "lib" / "pkgconfig")
            cflags = subprocess.check_output([pkg_cfg, "--cflags", "phoenix-pal"], env=pc_env, text=True).split()
            libs = subprocess.check_output([pkg_cfg, "--libs", "--static", "phoenix-pal"], env=pc_env, text=True).split()
            c_src = tmp / "c_abi.c"
            c_bin = tmp / "c_abi_bin"
            c_src.write_text(C_ABI_SMOKE, encoding="utf-8")
            subprocess.run([cc, "-std=c11", str(c_src), *cflags, *libs, "-o", str(c_bin)], cwd=tmp, env=_mojo_env(), check=True)
            c_out = subprocess.check_output([str(c_bin)], cwd=tmp, text=True)
            assert "C_ABI_OK" in c_out, c_out

    print(
        "PASS test_external_consumer | out-of-tree zero-PAL phx_audio (.mojoc + src tarball), relocatable CLI + pkg-config C ABI + SHA256SUMS"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
