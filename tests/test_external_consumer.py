#!/usr/bin/env python3
"""Out-of-tree external consumer smoke test (verifies zero-PAL, zero-heap freestanding phx_audio consumption)."""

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
from std.math import sin
from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_audio import (
    AudioArena,
    AudioClipDesc,
    AudioCmd,
    AudioEngine,
    BiquadCoeffs,
    CMD_VOICE_PLAY_CLIP,
    ConstantPowerPanner,
    DistanceOcclusionFilter,
    FusedAudioPlan,
    PHX_AUD_OK,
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
    var arena_mem = List[UInt8](length=1024 * 1024, fill=0)
    var arena = AudioArena(Int(arena_mem.unsafe_ptr()), len(arena_mem))

    # 1. Zero-heap Polyphase SIMD resampler: 44.1 kHz -> 48 kHz 1 kHz stereo sine
    var n_in = 2205
    var src = List[Float32](length=n_in * 2, fill=Float32(0.0))
    for i in range(n_in):
        var s = Float32(0.8 * sin(TWO_PI * 1000.0 * Float64(i) / 44100.0))
        src[i * 2] = s
        src[i * 2 + 1] = -s
    var rs = PolyphaseResampler()
    assert_equal(rs.init_in_arena(arena, 44100, 48000, 2), PHX_AUD_OK)
    var cap = rs.max_output_frames(n_in) + 32
    var resampled = List[Float32](length=cap * 2, fill=Float32(0.0))
    var n_out = rs.process_interleaved(
        Int(src.unsafe_ptr()), n_in, Int(resampled.unsafe_ptr()), cap
    )
    assert_true(n_out >= 2395 and n_out <= 2405)

    # 2. Zero-heap BS.1770-4 True-Peak Limiter on hot inter-sample Fs/4 signal
    var hot = List[Float32](length=2400 * 2, fill=Float32(0.0))
    var lim_out = List[Float32](length=2400 * 2, fill=Float32(0.0))
    for i in range(2400):
        var v: Float32 = Float32(0.98) if ((i & 2) == 0) else Float32(-0.98)
        hot[i * 2] = v
        hot[i * 2 + 1] = v
    var limiter = TruePeakLimiter()
    assert_equal(limiter.init_in_arena(arena, 48000, 2, -1.0, 3.0, 40.0), PHX_AUD_OK)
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
    assert_true(hdr.is_ok() and hdr.sample_rate == 48000 and hdr.num_frames == 64)

    # 5. Fused EQ + BS.1770-4 LUFS
    var plan = FusedAudioPlan(0.0, 1.0, True)
    assert_equal(plan.add_biquad(BiquadCoeffs.low_pass(48000.0, 8000.0)), PHX_AUD_OK)
    var eq_out = List[Float32](length=n_out * 2, fill=Float32(0.0))
    var m = execute_fused_audio_f32(Int(resampled.unsafe_ptr()), Int(eq_out.unsafe_ptr()), n_out, 2, 48000, plan)
    assert_true(m.status == PHX_AUD_OK and m.frames_processed == n_out and m.peak_linear > 0.5)

    # 6. Zero-heap RT AudioEngine
    var eng = AudioEngine()
    assert_equal(eng.init_in_arena(arena, 48000, 128, 64, 4, -1.0), PHX_AUD_OK)
    assert_equal(eng.register_clip(0, AudioClipDesc(Int(resampled.unsafe_ptr()), n_out, 2, 48000, False)), PHX_AUD_OK)
    assert_equal(eng.push_command(AudioCmd(CMD_VOICE_PLAY_CLIP, 0, 1, 0, Float32(0.8), Float32(0.0), Float32(1.0), Float32(1.0))), PHX_AUD_OK)
    var eng_out = List[Float32](length=256, fill=Float32(0.0))
    assert_equal(eng.render_block_interleaved(0, Int(eng_out.unsafe_ptr()), 128), PHX_AUD_OK)

    keep(arena_mem)
    keep(src)
    keep(resampled)
    keep(hot)
    keep(lim_out)
    keep(mono)
    keep(st)
    keep(wav)
    keep(dec)
    keep(eq_out)
    keep(eng_out)
    print("EXTERNAL_CONSUMER_OK")
"""

ZERO_HEAP_RT_OBJ_MOJO = """
from phx_audio import (
    AcousticEnvProbe, AdaaSaturator, AudioArena, AudioClipDesc, AudioCmd, AudioEngine,
    AudioEvent, AudioGraph, BUS_MUSIC, BiquadCoeffs, CMD_VOICE_PLAY_CLIP, ClipMixer,
    ConstantPowerPanner, CytomicSvf, DistanceOcclusionFilter, EDGE_AUDIO, EventBlockBuffer, FdnReverb,
    Fdtd2DSolver, FoaBinauralDecoder, FoaBus, FusedAudioPlan, MAT_METAL, ModalSynthSimd,
    MusicalClock, NODE_INPUT, NODE_MIX_SUM, NODE_OUTPUT, PartitionedConvolver,
    PolySynthSimd8, PolyphaseResampler, Radix2Fft, SpatialAcousticProcessor,
    StereoChorusFlanger, TruePeakLimiter, VcaDynamics, WaveguideString, WaveguideTube,
    decode_wav_memory_to_f32, encode_wav_f32_to_memory, execute_fused_audio_f32,
    fdtd_min_stable_dx, measure_true_peak_dbtp, span_imm,
)

@export("phx_freestanding_rt_step")
def phx_freestanding_rt_step(arena_addr: Int, arena_cap: Int, in_addr: Int, out_addr: Int) abi("C") -> Int32:
    var arena = AudioArena(arena_addr, arena_cap)
    var eng = AudioEngine()
    var rc = eng.init_in_arena(arena, 48000, 128, 64, 4, -1.0)
    if rc != 0:
        return rc
    _ = eng.register_clip(0, AudioClipDesc(in_addr, 256, 2, 48000, False))
    _ = eng.push_command(AudioCmd(CMD_VOICE_PLAY_CLIP, 0, 1, 0, Float32(0.8), Float32(0.0), Float32(1.0), Float32(1.0)))
    rc = eng.render_block_interleaved(0, out_addr, 128)
    var rs = PolyphaseResampler()
    _ = rs.init_in_arena(arena, 44100, 48000, 2)
    _ = rs.process_interleaved(in_addr, 64, out_addr, 96)
    var lim = TruePeakLimiter()
    _ = lim.init_in_arena(arena, 48000, 2, -1.0)
    _ = lim.process_interleaved(in_addr, out_addr, 64)
    var pan = ConstantPowerPanner(48000, 0.2, 1.0, 5.0)
    pan.process_stereo_inplace(out_addr, 64)
    var occ = DistanceOcclusionFilter(48000)
    occ.set_distance_occlusion(5.0, 0.4, True)
    occ.process_stereo_inplace(out_addr, 64)
    var plan = FusedAudioPlan(0.0, 1.0, True)
    _ = plan.add_biquad(BiquadCoeffs.low_pass(48000.0, 4000.0))
    _ = execute_fused_audio_f32(in_addr, out_addr, 64, 2, 48000, plan)
    _ = measure_true_peak_dbtp(out_addr, 64, 2)
    _ = encode_wav_f32_to_memory(out_addr, 16, 2, 48000, 16, in_addr, 256)
    _ = decode_wav_memory_to_f32(in_addr, 256, out_addr, 64)
    var clips = ClipMixer()
    _ = clips.init_in_arena(arena, 48000)
    var clip = clips.load_wav(arena, span_imm[UInt8](in_addr, 256))
    var clip_voice = clips.play_clip(clip, 0.8, 0.2, BUS_MUSIC, True)
    _ = clips.set_bus_gain(BUS_MUSIC, 0.5)
    _ = clips.mix_block(out_addr, 64)
    _ = clips.stop_voice(clip_voice)
    _ = clips.mix_block_planar(in_addr, out_addr, 64)
    # Phase B
    var clk = MusicalClock(48000, 120.0)
    clk.playing = True
    _ = clk.advance_block(128)
    var evs = EventBlockBuffer()
    _ = evs.init_in_arena(arena, 32)
    _ = evs.push(AudioEvent.note_on(0, 0, 60, Float32(0.8)))
    var synth = PolySynthSimd8()
    _ = synth.init_in_arena(arena, 48000.0)
    synth.render_planar_stereo(in_addr, out_addr, 64, evs, False)
    var svf = CytomicSvf(48000.0)
    svf.process_planar_stereo(in_addr, out_addr, 64)
    var dyn = VcaDynamics(48000.0)
    dyn.process_planar_stereo(in_addr, out_addr, 64)
    var sat = AdaaSaturator(4.0)
    sat.process_planar_stereo(in_addr, out_addr, 64)
    var ch = StereoChorusFlanger()
    _ = ch.init_in_arena(arena, 48000.0)
    ch.process_planar_stereo(in_addr, out_addr, 64)
    var rev = FdnReverb()
    _ = rev.init_in_arena(arena, 48000, 8)
    rev.process_planar_stereo(in_addr, out_addr, 64)
    var fft = Radix2Fft()
    _ = fft.init_in_arena(arena, 256)
    _ = fft.forward_complex_inplace(in_addr, out_addr)
    var conv = PartitionedConvolver()
    _ = conv.init_in_arena(arena, 64, 512, True)
    _ = conv.load_ir(in_addr, 512)
    _ = conv.process_mono(in_addr, out_addr, 64)
    var g = AudioGraph()
    _ = g.init_in_arena(arena, 48000, 64, 128)
    var ni = g.add_node(NODE_INPUT)
    var nd = g.add_delay_node(arena, 19)
    var nm = g.add_node(NODE_MIX_SUM)
    var no = g.add_node(NODE_OUTPUT)
    _ = g.connect(ni, nd, EDGE_AUDIO, Float32(0.5))
    _ = g.connect(ni, nm, EDGE_AUDIO, Float32(0.5))
    _ = g.connect(nd, nm, EDGE_AUDIO, Float32(1.0))
    _ = g.connect(nm, no, EDGE_AUDIO, Float32(1.0))
    _ = g.compile_and_swap()
    _ = g.process_block_planar(in_addr, out_addr, in_addr, out_addr, 64)
    # Phase C: Physical Waveguides, SIMD Modal, FOA/HRTF/AcousticEnvProbe, 2D FDTD
    var wgs = WaveguideString()
    _ = wgs.init_in_arena(arena, 48000, 60.0)
    wgs.pluck(220.0)
    wgs.process_mono(out_addr, 64)
    var wgt = WaveguideTube()
    _ = wgt.init_in_arena(arena, 48000, 60.0)
    wgt.process_mono(out_addr, 64)
    var ms = ModalSynthSimd()
    _ = ms.init_in_arena(arena, 48000, 32, MAT_METAL)
    ms.strike(0.8, 0.3, 1.0)
    ms.process_mono(out_addr, 64)
    var sp = SpatialAcousticProcessor()
    _ = sp.init_in_arena(arena, 48000, 64)
    _ = sp.process_source_with_probe(in_addr, in_addr, out_addr, 64, 1.0, 0.2, 0.0, 3.0, 0.1, 0.0, 0.0, AcousticEnvProbe.default_room())
    var fdtd = Fdtd2DSolver()
    _ = fdtd.init_in_arena(arena, 32, 32, 48000, fdtd_min_stable_dx(48000, 2, 0.9), 4, 0.15)
    _ = fdtd.bake_impulse_response(10, 16, 22, 16, out_addr, 64, True)
    return rc
"""

C_ABI_SMOKE = r"""
#include <phoenix/phx_pal.h>
#include <phoenix/phx_audio_abi.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    uint64_t t0 = phx_time_ns();
    int32_t tc = phx_cpu_count();
    PhxAudioDeviceList dl;
    if (tc <= 0 || t0 == 0 || phx_audio_probe_devices(&dl) != PHX_AUDIO_OK || dl.device_count == 0) return 1;
    printf("C_ABI_OK cpus=%d audio_devs=%u\n", tc, dl.device_count);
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

        # 1b. Zero-Heap / Zero-CRT symbol verification via `mojo build --emit object` + `llvm-nm -u`!
        rt_src = tmp / "rt_obj.mojo"
        rt_obj = tmp / "rt_obj.o"
        rt_src.write_text(ZERO_HEAP_RT_OBJ_MOJO, encoding="utf-8")
        subprocess.run(
            [mojo, "build", "-O2", "--Werror", "--emit", "object", "-I", str(pkg_only), str(rt_src), "-o", str(rt_obj)],
            cwd=tmp,
            env=_mojo_env(),
            check=True,
        )
        nm_tool = shutil.which("llvm-nm") or shutil.which("nm")
        assert nm_tool, "llvm-nm/nm required for zero-heap verification"
        undef_syms = subprocess.check_output([nm_tool, "-u", str(rt_obj)], text=True)
        for forbidden in (
            "KGEN_CompilerRT_AlignedAlloc",
            "KGEN_CompilerRT_AlignedFree",
            "malloc",
            "calloc",
            "realloc",
            "free",
            "pthread_mutex",
        ):
            assert forbidden not in undef_syms, (
                f"Forbidden heap/lock symbol '{forbidden}' emitted by freestanding phx_audio RT path:\n{undef_syms}"
            )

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

        # 3. Relocatable CLI + C ABI bundle + pkg-config (`phoenix-pal` + `phoenix-audio`) verification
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
            cflags = subprocess.check_output([pkg_cfg, "--cflags", "phoenix-audio"], env=pc_env, text=True).split()
            libs = subprocess.check_output([pkg_cfg, "--libs", "--static", "phoenix-audio"], env=pc_env, text=True).split()
            c_src = tmp / "c_abi.c"
            c_bin = tmp / "c_abi_bin"
            c_src.write_text(C_ABI_SMOKE, encoding="utf-8")
            subprocess.run([cc, "-std=c11", str(c_src), *cflags, *libs, "-o", str(c_bin)], cwd=tmp, env=_mojo_env(), check=True)
            c_out = subprocess.check_output([str(c_bin)], cwd=tmp, text=True)
            assert "C_ABI_OK" in c_out, c_out

    print(
        "PASS test_external_consumer | zero-PAL/zero-heap phx_audio (llvm-nm -u clean), .mojoc + src tarball, relocatable CLI + phoenix-audio pkg-config + SHA256SUMS"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
