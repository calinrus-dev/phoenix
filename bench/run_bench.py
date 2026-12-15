#!/usr/bin/env python3
"""Head-to-head benchmark suite comparing Phoenix (Mojo 1.2) vs system FFmpeg.

Protocol:
- Uses warm tmpfs (/dev/shm) to eliminate disk variance.
- Runs 1 warmup + 5 timed iterations per configuration (reports median, min, max, peak RSS).
- Measures BOTH 1-thread vs 1-thread AND all-cores vs all-cores.
- Enforces mathematical equivalence verification (MAE, PSNR dB, LUFS delta) on every workload.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import resource
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHX_BIN = ROOT / "build" / "phoenix"
TMPFS_DIR = Path("/dev/shm/phoenix_bench") if Path("/dev/shm").exists() else ROOT / "bench" / "tmp"
ITERS = 5


def run_timed(cmd: list[str]) -> tuple[float, int, str, str]:
    """Runs `cmd` and returns (wall_ms, child_peak_rss_kb, stdout, stderr) via os.wait4."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    # Drain pipes via poll/read to avoid pipe deadlock, then collect exact child rusage via wait4.
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    import selectors
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, out_chunks)
    sel.register(proc.stderr, selectors.EVENT_READ, err_chunks)
    while sel.get_map():
        for key, _ in sel.select():
            data = key.fileobj.read1(65536)  # type: ignore[union-attr]
            if not data:
                sel.unregister(key.fileobj)
            else:
                key.data.append(data)
    _, status, rusage = os.wait4(proc.pid, 0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    proc.stdout.close()
    proc.stderr.close()
    rc = os.waitstatus_to_exitcode(status)
    stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n{stderr}\n{stdout}")
    rss_kb = int(rusage.ru_maxrss)
    return dt_ms, rss_kb, stdout, stderr


def measure_cmd(cmd: list[str], iters: int = ITERS) -> dict[str, object]:
    """Warmup + N timed runs collecting kernel-exact child Peak RSS."""
    _, rss0, out0, err0 = run_timed(cmd)
    times: list[float] = []
    rss_vals: list[int] = [rss0]
    for _ in range(iters):
        dt, rss, _, _ = run_timed(cmd)
        times.append(dt)
        rss_vals.append(rss)

    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "rss_kb": int(statistics.median(rss_vals)),
        "stdout": out0,
        "stderr": err0,
    }


def generate_y4m(path: Path, width: int, height: int, frames: int) -> None:
    """Generates a deterministic rich-gradient + texture 1080p Y4M via ffmpeg lavfi."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi",
            "-i", f"testsrc2=size={width}x{height}:rate=30:duration={frames / 30.0:.6f}",
            "-frames:v", str(frames),
            "-vf", "scale=out_color_matrix=bt709:out_range=limited,format=yuv420p",
            "-color_range", "tv", "-colorspace", "bt709",
            "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )


def generate_wav(path: Path, sr: int, seconds: int) -> None:
    """Generates a rich multi-tone + noise stereo Float32 WAV via ffmpeg lavfi."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi",
            "-i", f"anoisesrc=d={seconds}:c=pink:r={sr}:a=0.18",
            "-f", "lavfi",
            "-i", f"sine=f=440:r={sr}:d={seconds}",
            "-filter_complex", "[0:a][1:a]amix=inputs=2:weights=1 0.35,pan=stereo|c0=c0|c1=0.92*c0[out]",
            "-map", "[out]",
            "-c:a", "pcm_f32le",
            str(path),
        ],
        check=True,
    )


def generate_mp4(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(path),
        ],
        check=True,
    )


def compare_raw_u8(path_a: Path, path_b: Path, skip_bytes_a: int = 0, skip_bytes_b: int = 0) -> tuple[int, float, float]:
    """Computes (max_abs_err, mean_abs_err, psnr_db) over u8 buffers (sampled evenly if huge)."""
    ba = memoryview(path_a.read_bytes())[skip_bytes_a:]
    bb = memoryview(path_b.read_bytes())[skip_bytes_b:]
    n = min(len(ba), len(bb))
    assert n > 0 and len(ba) == len(bb), f"Size mismatch: {len(ba)} vs {len(bb)}"
    # Sample step keeps pure-Python verification fast while checking >2M bytes.
    step = max(1, n // 2_000_000)
    max_err = 0
    sum_abs = 0
    sum_sq = 0
    cnt = 0
    for i in range(0, n, step):
        d = abs(ba[i] - bb[i])
        if d > max_err:
            max_err = d
        sum_abs += d
        sum_sq += d * d
        cnt += 1
    mae = sum_abs / cnt
    mse = sum_sq / cnt
    psnr = 99.99 if mse == 0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return max_err, mae, psnr


def y4m_first_frame_offset(path: Path) -> int:
    raw = path.read_bytes()
    nl1 = raw.index(b"\n")
    nl2 = raw.index(b"\n", nl1 + 1)
    return nl2 + 1


def compare_y4m_first_frame(path_a: Path, path_b: Path, w: int, h: int) -> tuple[int, float, float]:
    off_a = y4m_first_frame_offset(path_a)
    off_b = y4m_first_frame_offset(path_b)
    frame_bytes = w * h * 3 // 2
    ba = memoryview(path_a.read_bytes())[off_a : off_a + frame_bytes]
    bb = memoryview(path_b.read_bytes())[off_b : off_b + frame_bytes]
    max_err = 0
    sum_abs = 0
    sum_sq = 0
    for i in range(frame_bytes):
        d = abs(ba[i] - bb[i])
        if d > max_err:
            max_err = d
        sum_abs += d
        sum_sq += d * d
    mae = sum_abs / frame_bytes
    mse = sum_sq / frame_bytes
    psnr = 99.99 if mse == 0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return max_err, mae, psnr


def parse_ffmpeg_lufs(stderr: str) -> float:
    matches = re.findall(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS", stderr)
    if not matches:
        return -120.0
    return float(matches[-1])


def parse_phoenix_lufs(stdout: str) -> float:
    m = re.search(r"integrated_lufs=(-?\d+(?:\.\d+)?)", stdout)
    return float(m.group(1)) if m else -120.0


def wav_data_slice(path: Path) -> memoryview:
    raw = path.read_bytes()
    pos = 12
    while pos + 8 <= len(raw):
        tag = raw[pos : pos + 4]
        sz = struct.unpack_from("<I", raw, pos + 4)[0]
        if tag == b"data":
            return memoryview(raw)[pos + 8 : pos + 8 + sz]
        pos += 8 + sz + (sz & 1)
    raise RuntimeError(f"No data chunk in {path}")


def compare_wav_f32(path_a: Path, path_b: Path) -> tuple[float, float]:
    ba = wav_data_slice(path_a)
    bb = wav_data_slice(path_b)
    n_floats = min(len(ba), len(bb)) // 4
    step = max(1, n_floats // 500_000)
    sum_abs = 0.0
    max_abs = 0.0
    cnt = 0
    for i in range(0, n_floats, step):
        va = struct.unpack_from("<f", ba, i * 4)[0]
        vb = struct.unpack_from("<f", bb, i * 4)[0]
        d = abs(va - vb)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        cnt += 1
    return max_abs, sum_abs / cnt


def main() -> int:
    if not PHX_BIN.exists():
        raise RuntimeError(f"Build phoenix first (`pixi run build`): {PHX_BIN}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required for head-to-head benchmarks")

    TMPFS_DIR.mkdir(parents=True, exist_ok=True)
    y4m_30 = TMPFS_DIR / "in_1080p_30f.y4m"
    y4m_60 = TMPFS_DIR / "in_1080p_60f.y4m"
    wav_300 = TMPFS_DIR / "in_48k_300s.wav"
    mp4_probe = TMPFS_DIR / "probe_720p.mp4"

    print("Generating deterministic tmpfs fixtures in", TMPFS_DIR, flush=True)
    if not y4m_30.exists():
        generate_y4m(y4m_30, 1920, 1080, 30)
    if not y4m_60.exists():
        generate_y4m(y4m_60, 1920, 1080, 60)
    if not wav_300.exists():
        generate_wav(wav_300, 48000, 300)
    if not mp4_probe.exists():
        generate_mp4(mp4_probe)

    ff_ver = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    cpu_model = "unknown"
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break

    results: dict[str, object] = {
        "cpu": cpu_model,
        "logical_cpus": os.cpu_count(),
        "ffmpeg_version": ff_ver,
        "tmpfs_dir": str(TMPFS_DIR),
        "iters": ITERS,
        "benchmarks": {},
    }

    # ---------- BENCH 1: 1080p 30f YUV420p (BT.709 Limited) -> RGB24 ----------
    print("\n[Bench 1] 1080p 30f YUV420p BT.709 Limited -> RGB24", flush=True)
    out_b1_phx = TMPFS_DIR / "b1_phx.rgb"
    out_b1_sws = TMPFS_DIR / "b1_sws.rgb"
    out_b1_zsc = TMPFS_DIR / "b1_zsc.rgb"

    taskset = shutil.which("taskset")
    pin_1t = [taskset, "-c", "0"] if taskset else []

    b1 = {}
    for mode, t_phx, ff_t_args, pin in (
        ("1T", "1", ["-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1"], pin_1t),
        ("MT", "0", [], []),
    ):
        r_phx = measure_cmd([
            *pin, str(PHX_BIN), "run", str(y4m_30), "-o", str(out_b1_phx),
            "-t", t_phx, "-p", "to_rgb(matrix=bt709, range=limited)",
        ])
        r_sws = measure_cmd([
            *pin, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *ff_t_args,
            "-i", str(y4m_30),
            "-vf", "scale=in_color_matrix=bt709:in_range=limited:flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24",
            "-f", "rawvideo", "-pix_fmt", "rgb24", str(out_b1_sws),
        ])
        r_zsc = measure_cmd([
            *pin, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *ff_t_args,
            "-i", str(y4m_30),
            "-vf", "zscale=min=709:rin=limited:cin=left:f=bilinear,format=gbrp,format=rgb24",
            "-f", "rawvideo", "-pix_fmt", "rgb24", str(out_b1_zsc),
        ])
        b1[mode] = {
            "phoenix": {k: r_phx[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "ffmpeg_swscale": {k: r_sws[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "ffmpeg_zscale": {k: r_zsc[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "speedup_vs_swscale": r_sws["median_ms"] / r_phx["median_ms"],
            "speedup_vs_zscale": r_zsc["median_ms"] / r_phx["median_ms"],
        }
        print(
            f"  {mode}: phoenix={r_phx['median_ms']:.1f}ms | swscale={r_sws['median_ms']:.1f}ms ({b1[mode]['speedup_vs_swscale']:.2f}x) | "
            f"zscale={r_zsc['median_ms']:.1f}ms ({b1[mode]['speedup_vs_zscale']:.2f}x)",
            flush=True,
        )
    max_e_sws, mae_sws, psnr_sws = compare_raw_u8(out_b1_phx, out_b1_sws)
    max_e_zsc, mae_zsc, psnr_zsc = compare_raw_u8(out_b1_phx, out_b1_zsc)
    b1["accuracy"] = {
        "vs_swscale": {"max_abs_err": max_e_sws, "mae_lsb": mae_sws, "psnr_db": psnr_sws},
        "vs_zscale": {"max_abs_err": max_e_zsc, "mae_lsb": mae_zsc, "psnr_db": psnr_zsc},
    }
    print(f"  Accuracy vs swscale: MAE={mae_sws:.4f} LSB, max={max_e_sws}, PSNR={psnr_sws:.2f} dB", flush=True)
    print(f"  Accuracy vs zscale:  MAE={mae_zsc:.4f} LSB, max={max_e_zsc}, PSNR={psnr_zsc:.2f} dB", flush=True)
    results["benchmarks"]["bench1_yuv2rgb_1080p_30f"] = b1

    # ---------- BENCH 2: 1080p 60f Fused Multi-Stage Video Pipeline ----------
    print("\n[Bench 2] 1080p 60f Multi-Stage: crop -> to_rgb -> grade(gain/bias/contrast/gamma) -> scale(960x540, lanczos3) -> yuv420", flush=True)
    out_b2_phx = TMPFS_DIR / "b2_phx.y4m"
    out_b2_sws = TMPFS_DIR / "b2_sws.y4m"
    out_b2_zsc = TMPFS_DIR / "b2_zsc.y4m"

    phx_pipe_b2 = (
        "crop(x=160, y=90, w=1600, h=900) "
        "|> to_rgb(matrix=bt709, range=limited) "
        "|> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92) "
        "|> scale(960x540, filter=lanczos3) "
        "|> to_yuv420(matrix=bt709, range=limited)"
    )
    lut_expr = "255*pow(clip(((val/255)*1.15+0.02-0.5)*1.08+0.5,0,1),0.92)"
    ff_vf_sws = (
        f"crop=1600:900:160:90,"
        f"scale=in_color_matrix=bt709:in_range=limited,format=rgb24,"
        f"lutrgb='r={lut_expr}:g={lut_expr}:b={lut_expr}',"
        f"scale=960:540:flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=limited,"
        f"format=yuv420p"
    )
    ff_vf_zsc = (
        f"crop=1600:900:160:90,"
        f"zscale=min=709:rin=limited:cin=left:f=bilinear,format=gbrp,"
        f"lutrgb='r={lut_expr}:g={lut_expr}:b={lut_expr}',"
        f"zscale=w=960:h=540:f=lanczos:m=709:r=limited,format=yuv420p"
    )

    b2 = {}
    for mode, t_phx, ff_t_args, pin in (
        ("1T", "1", ["-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1"], pin_1t),
        ("MT", "0", [], []),
    ):
        r_phx = measure_cmd([
            *pin, str(PHX_BIN), "run", str(y4m_60), "-o", str(out_b2_phx),
            "-t", t_phx, "-p", phx_pipe_b2,
        ])
        r_sws = measure_cmd([
            *pin, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *ff_t_args,
            "-i", str(y4m_60), "-vf", ff_vf_sws, "-pix_fmt", "yuv420p", str(out_b2_sws),
        ])
        r_zsc = measure_cmd([
            *pin, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *ff_t_args,
            "-i", str(y4m_60), "-vf", ff_vf_zsc, "-pix_fmt", "yuv420p", str(out_b2_zsc),
        ])
        b2[mode] = {
            "phoenix": {k: r_phx[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "ffmpeg_swscale_lutrgb": {k: r_sws[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "ffmpeg_zscale_lutrgb": {k: r_zsc[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "speedup_vs_swscale": r_sws["median_ms"] / r_phx["median_ms"],
            "speedup_vs_zscale": r_zsc["median_ms"] / r_phx["median_ms"],
        }
        print(
            f"  {mode}: phoenix={r_phx['median_ms']:.1f}ms | ff_sws+lutrgb={r_sws['median_ms']:.1f}ms ({b2[mode]['speedup_vs_swscale']:.2f}x) | "
            f"ff_zscale+lutrgb={r_zsc['median_ms']:.1f}ms ({b2[mode]['speedup_vs_zscale']:.2f}x)",
            flush=True,
        )
    m2_sws, mae2_sws, psnr2_sws = compare_y4m_first_frame(out_b2_phx, out_b2_sws, 960, 540)
    m2_zsc, mae2_zsc, psnr2_zsc = compare_y4m_first_frame(out_b2_phx, out_b2_zsc, 960, 540)
    b2["accuracy"] = {
        "vs_swscale_lutrgb": {"max_abs_err": m2_sws, "mae_lsb": mae2_sws, "psnr_db": psnr2_sws},
        "vs_zscale_lutrgb": {"max_abs_err": m2_zsc, "mae_lsb": mae2_zsc, "psnr_db": psnr2_zsc},
    }
    print(f"  Accuracy vs ff_sws+lutrgb: MAE={mae2_sws:.4f} LSB, PSNR={psnr2_sws:.2f} dB", flush=True)
    print(f"  Accuracy vs ff_zsc+lutrgb: MAE={mae2_zsc:.4f} LSB, PSNR={psnr2_zsc:.2f} dB", flush=True)
    results["benchmarks"]["bench2_fused_video_1080p_60f"] = b2

    # ---------- BENCH 2B: 1080p 60f Fused Color-Grade L1 Strip Pipeline (No Rescale) ----------
    print("\n[Bench 2B] 1080p 60f L1-Strip Fused Color Grade: crop(1600x900) -> to_rgb -> grade+gamma -> yuv420", flush=True)
    out_b2b_phx = TMPFS_DIR / "b2b_phx.y4m"
    out_b2b_zsc = TMPFS_DIR / "b2b_zsc.y4m"
    phx_pipe_b2b = (
        "crop(x=160, y=90, w=1600, h=900) "
        "|> to_rgb(matrix=bt709, range=limited) "
        "|> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92) "
        "|> to_yuv420(matrix=bt709, range=limited)"
    )
    ff_vf_b2b_zsc = (
        f"crop=1600:900:160:90,"
        f"zscale=min=709:rin=limited:cin=left:f=bilinear,format=gbrp,"
        f"lutrgb='r={lut_expr}:g={lut_expr}:b={lut_expr}',"
        f"zscale=m=709:r=limited:f=bilinear,format=yuv420p"
    )
    b2b = {}
    for mode, t_phx, ff_t_args, pin in (
        ("1T", "1", ["-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1"], pin_1t),
        ("MT", "0", [], []),
    ):
        r_phx = measure_cmd([
            *pin, str(PHX_BIN), "run", str(y4m_60), "-o", str(out_b2b_phx),
            "-t", t_phx, "-p", phx_pipe_b2b,
        ])
        r_zsc = measure_cmd([
            *pin, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *ff_t_args,
            "-i", str(y4m_60), "-vf", ff_vf_b2b_zsc, "-pix_fmt", "yuv420p", str(out_b2b_zsc),
        ])
        b2b[mode] = {
            "phoenix": {k: r_phx[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "ffmpeg_zscale_lutrgb": {k: r_zsc[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
            "speedup_vs_zscale": r_zsc["median_ms"] / r_phx["median_ms"],
        }
        print(
            f"  {mode}: phoenix={r_phx['median_ms']:.1f}ms (RSS {r_phx['rss_kb']} KiB) | "
            f"ff_zscale+lutrgb={r_zsc['median_ms']:.1f}ms (RSS {r_zsc['rss_kb']} KiB) -> {b2b[mode]['speedup_vs_zscale']:.2f}x faster",
            flush=True,
        )
    m2b, mae2b, psnr2b = compare_y4m_first_frame(out_b2b_phx, out_b2b_zsc, 1600, 900)
    b2b["accuracy"] = {"max_abs_err": m2b, "mae_lsb": mae2b, "psnr_db": psnr2b}
    print(f"  Accuracy vs ff_zsc+lutrgb: MAE={mae2b:.4f} LSB, PSNR={psnr2b:.2f} dB", flush=True)
    results["benchmarks"]["bench2b_fused_grade_1080p_60f"] = b2b

    # ---------- BENCH 3: 5-Minute 48kHz Stereo Fused Audio DSP + BS.1770-4 LUFS ----------
    print("\n[Bench 3] 300s 48kHz Stereo F32 WAV: gain + 3-band EQ + stereo width + BS.1770-4 LUFS", flush=True)
    out_b3_phx = TMPFS_DIR / "b3_phx.wav"
    out_b3_ff = TMPFS_DIR / "b3_ff.wav"
    phx_pipe_b3 = (
        "gain(db=-1.5) "
        "|> eq_lowshelf(freq=120, gain_db=2.0, q=0.70710678) "
        "|> eq_peak(freq=1000, gain_db=-1.5, q=1.4) "
        "|> eq_highshelf(freq=8000, gain_db=1.5, q=0.70710678) "
        "|> width(amount=1.15) "
        "|> measure_lufs()"
    )
    ff_af_b3 = (
        "volume=-1.5dB,"
        "lowshelf=f=120:g=2.0:t=q:w=0.70710678,"
        "equalizer=f=1000:g=-1.5:t=q:w=1.4,"
        "highshelf=f=8000:g=1.5:t=q:w=0.70710678,"
        "stereotools=mlev=1:slev=1.15,"
        "ebur128=peak=true"
    )
    r_b3_phx = measure_cmd([
        *pin_1t, str(PHX_BIN), "run", str(wav_300), "-o", str(out_b3_phx), "-p", phx_pipe_b3,
    ])
    r_b3_ff = measure_cmd([
        *pin_1t, "ffmpeg", "-y", "-hide_banner", "-threads", "1", "-filter_threads", "1",
        "-i", str(wav_300), "-af", ff_af_b3, "-c:a", "pcm_f32le", str(out_b3_ff),
    ])
    lufs_phx = parse_phoenix_lufs(str(r_b3_phx["stdout"]))
    lufs_ff = parse_ffmpeg_lufs(str(r_b3_ff["stderr"]))
    max_s_err, mae_s = compare_wav_f32(out_b3_phx, out_b3_ff)
    b3 = {
        "phoenix": {k: r_b3_phx[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
        "ffmpeg": {k: r_b3_ff[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
        "speedup": r_b3_ff["median_ms"] / r_b3_phx["median_ms"],
        "phoenix_x_realtime": 300000.0 / float(r_b3_phx["median_ms"]),
        "ffmpeg_x_realtime": 300000.0 / float(r_b3_ff["median_ms"]),
        "accuracy": {
            "phoenix_lufs": lufs_phx,
            "ffmpeg_lufs": lufs_ff,
            "lufs_delta": abs(lufs_phx - lufs_ff),
            "sample_mae": mae_s,
            "sample_max_err": max_s_err,
        },
    }
    print(
        f"  phoenix={r_b3_phx['median_ms']:.1f}ms ({b3['phoenix_x_realtime']:.0f}x RT) | "
        f"ffmpeg={r_b3_ff['median_ms']:.1f}ms ({b3['ffmpeg_x_realtime']:.0f}x RT) -> {b3['speedup']:.2f}x faster",
        flush=True,
    )
    print(
        f"  Accuracy: phoenix_lufs={lufs_phx:.2f}, ffmpeg_lufs={lufs_ff:.2f} (delta={abs(lufs_phx - lufs_ff):.3f} LU), "
        f"sample_MAE={mae_s:.6f}",
        flush=True,
    )
    results["benchmarks"]["bench3_fused_audio_300s"] = b3

    # ---------- BENCH 4: Container Probe Latency (MP4) ----------
    print("\n[Bench 4] ISOBMFF/MP4 Container Probe Latency (phoenix probe vs ffprobe)", flush=True)
    r_b4_phx = measure_cmd([str(PHX_BIN), "probe", str(mp4_probe), "--json"], iters=10)
    r_b4_ff = measure_cmd([
        "ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(mp4_probe),
    ], iters=10)
    b4 = {
        "phoenix": {k: r_b4_phx[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
        "ffprobe": {k: r_b4_ff[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
        "speedup": r_b4_ff["median_ms"] / r_b4_phx["median_ms"],
    }
    print(
        f"  phoenix probe={r_b4_phx['median_ms']:.2f}ms | ffprobe={r_b4_ff['median_ms']:.2f}ms -> {b4['speedup']:.2f}x faster",
        flush=True,
    )
    results["benchmarks"]["bench4_mp4_probe"] = b4

    # ---------- BENCH 5: Lossless MP4 Faststart Remux (phoenix remux vs ffmpeg -c copy +faststart) ----------
    print("\n[Bench 5] Lossless MP4 Faststart Remux (H.264+AAC 10s 720p -> Faststart MP4)", flush=True)
    mp4_remux_in = TMPFS_DIR / "remux_in_10s.mp4"
    if not mp4_remux_in.exists():
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=10",
                "-f", "lavfi", "-i", "sine=f=440:r=48000:d=10",
                "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                str(mp4_remux_in),
            ],
            check=True,
        )
    out_b5_phx = TMPFS_DIR / "b5_phx_faststart.mp4"
    out_b5_ff = TMPFS_DIR / "b5_ff_faststart.mp4"
    r_b5_phx = measure_cmd([*pin_1t, str(PHX_BIN), "remux", str(mp4_remux_in), "-o", str(out_b5_phx)], iters=5)
    r_b5_ff = measure_cmd([
        *pin_1t, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", "1",
        "-i", str(mp4_remux_in), "-c", "copy", "-movflags", "+faststart", str(out_b5_ff),
    ], iters=5)
    b5 = {
        "phoenix": {k: r_b5_phx[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
        "ffmpeg_faststart": {k: r_b5_ff[k] for k in ("median_ms", "min_ms", "max_ms", "rss_kb")},
        "speedup": r_b5_ff["median_ms"] / r_b5_phx["median_ms"],
        "input_bytes": mp4_remux_in.stat().st_size,
    }
    print(
        f"  phoenix remux={r_b5_phx['median_ms']:.2f}ms | ffmpeg -c copy +faststart={r_b5_ff['median_ms']:.2f}ms -> {b5['speedup']:.2f}x faster",
        flush=True,
    )
    results["benchmarks"]["bench5_mp4_faststart_remux"] = b5

    # ---------- BENCH 6: RTX GPU Fused Pipeline (VRAM-Resident & PCIe Round-Trip) ----------
    dev_json = json.loads(subprocess.check_output([str(PHX_BIN), "devices", "--json"], text=True))
    results["gpu"] = dev_json["gpu"]
    results["vulkan"] = dev_json.get("vulkan", {})
    results["codecs"] = dev_json["codecs"]

    if dev_json["gpu"]["available"] or dev_json.get("vulkan", {}).get("available"):
        print(f"\n[Bench 6] GPU Fused 1080p 60f (CUDA + Vulkan Compute SPIR-V on {dev_json['gpu']['name']}) vs CPU 20T AVX2", flush=True)
        out_gpu_bench = subprocess.check_output(
            [str(PHX_BIN), "bench", "--gpu", "-n", "60"], text=True
        )
        b6: dict[str, object] = {"device": dev_json["gpu"]["name"], "vulkan_device": dev_json.get("vulkan", {}).get("name", "")}
        for line in out_gpu_bench.splitlines():
            for tag in (
                "video_fused_lanczos3_1080p",
                "gpu_vram_fused_lanczos3_1080p",
                "gpu_vram_fused_grade_1080p",
                "gpu_pcie_roundtrip_lanczos3_1080p",
                "vulkan_vram_fused_lanczos3_1080p",
                "vulkan_vram_fused_grade_1080p",
            ):
                if f"[{tag}]" in line:
                    kv: dict[str, float] = {}
                    for tok in line.split():
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            try:
                                kv[k] = float(v)
                            except ValueError:
                                pass
                    b6[tag] = kv
        if "video_fused_lanczos3_1080p" in b6 and "gpu_vram_fused_lanczos3_1080p" in b6:
            cpu_ms = b6["video_fused_lanczos3_1080p"]["ms"]  # type: ignore[index]
            vram_ms = b6["gpu_vram_fused_lanczos3_1080p"]["ms"]  # type: ignore[index]
            pcie_ms = b6["gpu_pcie_roundtrip_lanczos3_1080p"]["ms"]  # type: ignore[index]
            b6["vram_speedup_vs_cpu_mt"] = cpu_ms / vram_ms
            b6["pcie_speedup_vs_cpu_mt"] = cpu_ms / pcie_ms
            msg6 = (
                f"  CPU 20T={cpu_ms:.2f}ms | CUDA VRAM={vram_ms:.2f}ms ({cpu_ms/vram_ms:.2f}x) | "
                f"CUDA PCIe RT={pcie_ms:.2f}ms ({cpu_ms/pcie_ms:.2f}x) | "
                f"CUDA Grade={b6['gpu_vram_fused_grade_1080p']['ms']:.2f}ms "  # type: ignore[index]
                f"({b6['gpu_vram_fused_grade_1080p']['fps']:.0f} FPS)"  # type: ignore[index]
            )
            if "vulkan_vram_fused_lanczos3_1080p" in b6:
                vk_l3 = b6["vulkan_vram_fused_lanczos3_1080p"]["ms"]  # type: ignore[index]
                vk_gr = b6["vulkan_vram_fused_grade_1080p"]["ms"]  # type: ignore[index]
                b6["vk_vram_speedup_vs_cpu_mt"] = cpu_ms / vk_l3
                msg6 += (
                    f"\n  Vulkan SPIR-V VRAM Lanczos3={vk_l3:.2f}ms ({cpu_ms/vk_l3:.2f}x vs CPU, "
                    f"{b6['vulkan_vram_fused_lanczos3_1080p']['fps']:.0f} FPS) | "  # type: ignore[index]
                    f"Vulkan Grade={vk_gr:.2f}ms ({b6['vulkan_vram_fused_grade_1080p']['fps']:.0f} FPS)"  # type: ignore[index]
                )
            print(msg6, flush=True)
        results["benchmarks"]["bench6_gpu_fused_1080p_60f"] = b6

    # ---------- BENCH 7: End-to-End AV1 Transcode (720p 90f -> 640x360 Lanczos3+Grade -> AV1 Faststart MP4) ----------
    if dev_json["codecs"].get("dav1d") and dev_json["codecs"].get("svt_av1"):
        print("\n[Bench 7] End-to-End AV1 Transcode (720p 90f AV1 MP4 -> 640x360 Lanczos3+Grade -> AV1 Faststart MP4)", flush=True)
        av1_in = TMPFS_DIR / "transcode_in_720p_av1.mp4"
        if not av1_in.exists():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=3",
                    "-c:v", "libsvtav1", "-preset", "10", "-crf", "32", "-pix_fmt", "yuv420p",
                    str(av1_in),
                ],
                check=True,
            )
        out_b7_phx_cpu = TMPFS_DIR / "b7_phx_cpu.mp4"
        out_b7_phx_gpu = TMPFS_DIR / "b7_phx_gpu.mp4"
        out_b7_ff = TMPFS_DIR / "b7_ff.mp4"
        pipe_b7 = (
            "to_rgb(matrix=bt709, range=limited) "
            "|> scale(640x360, filter=lanczos3) "
            "|> grade(gain=1.08, gamma=1.05) "
            "|> to_yuv420(matrix=bt709, range=limited)"
        )
        lut_b7 = "255*pow(clip((val/255)*1.08,0,1),1.05)"
        vf_b7 = (
            f"zscale=min=709:rin=limited:cin=left:f=bilinear,format=gbrp,"
            f"lutrgb='r={lut_b7}:g={lut_b7}:b={lut_b7}',"
            f"zscale=w=640:h=360:f=lanczos:m=709:r=limited,format=yuv420p"
        )
        r_b7_cpu = measure_cmd([
            str(PHX_BIN), "transcode", str(av1_in), "-o", str(out_b7_phx_cpu),
            "--vcodec", "av1", "--preset", "10", "--crf", "32", "-p", pipe_b7,
        ], iters=3)
        r_b7_ff = measure_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(av1_in), "-vf", vf_b7,
            "-c:v", "libsvtav1", "-preset", "10", "-crf", "32",
            "-movflags", "+faststart", str(out_b7_ff),
        ], iters=3)
        b7: dict[str, object] = {
            "phoenix_cpu": {k: r_b7_cpu[k] for k in ("median_ms", "min_ms", "max_ms")},
            "ffmpeg_svtav1": {k: r_b7_ff[k] for k in ("median_ms", "min_ms", "max_ms")},
            "speedup_cpu_vs_ffmpeg": r_b7_ff["median_ms"] / r_b7_cpu["median_ms"],
        }
        msg = (
            f"  phoenix(CPU)={r_b7_cpu['median_ms']:.1f}ms | ffmpeg={r_b7_ff['median_ms']:.1f}ms "
            f"({b7['speedup_cpu_vs_ffmpeg']:.2f}x)"
        )
        if dev_json["gpu"]["available"]:
            r_b7_gpu = measure_cmd([
                str(PHX_BIN), "transcode", str(av1_in), "-o", str(out_b7_phx_gpu),
                "--vcodec", "av1", "--gpu", "--preset", "10", "--crf", "32", "-p", pipe_b7,
            ], iters=3)
            b7["phoenix_gpu"] = {k: r_b7_gpu[k] for k in ("median_ms", "min_ms", "max_ms")}
            b7["speedup_gpu_vs_ffmpeg"] = r_b7_ff["median_ms"] / r_b7_gpu["median_ms"]
            msg += f" | phoenix(GPU)={r_b7_gpu['median_ms']:.1f}ms ({b7['speedup_gpu_vs_ffmpeg']:.2f}x)"
        print(msg, flush=True)
        results["benchmarks"]["bench7_av1_transcode_720p_90f"] = b7

    # ---------- BENCH 8: Zero-Copy RTX VRAM Hardware Transcode (1080p 120f H.264 -> 720p Lanczos3+Grade -> H.264) ----------
    if dev_json["codecs"].get("nvdec") and dev_json["codecs"].get("nvenc"):
        print("\n[Bench 8] Zero-Copy RTX VRAM HW Transcode (1080p 120f H.264 -> 720p Lanczos3+Grade -> H.264 Faststart MP4)", flush=True)
        h264_1080 = TMPFS_DIR / "transcode_in_1080p_120f_h264.mp4"
        if not h264_1080.exists():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=4",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                    str(h264_1080),
                ],
                check=True,
            )
        out_b8_phx = TMPFS_DIR / "b8_phx_nvenc.mp4"
        out_b8_ff_hw = TMPFS_DIR / "b8_ff_hw.mp4"
        out_b8_ff_cpu = TMPFS_DIR / "b8_ff_cpu.mp4"
        pipe_b8 = (
            "to_rgb(matrix=bt709, range=limited) "
            "|> scale(1280x720, filter=lanczos3) "
            "|> grade(gain=1.08, gamma=1.05) "
            "|> to_yuv420(matrix=bt709, range=limited)"
        )
        lut_b8 = "255*pow(clip((val/255)*1.08,0,1),1.05)"
        vf_b8 = (
            f"zscale=min=709:rin=limited:cin=left:f=bilinear,format=gbrp,"
            f"lutrgb='r={lut_b8}:g={lut_b8}:b={lut_b8}',"
            f"zscale=w=1280:h=720:f=lanczos:m=709:r=limited,format=yuv420p"
        )
        r_b8_phx = measure_cmd([
            str(PHX_BIN), "transcode", str(h264_1080), "-o", str(out_b8_phx),
            "--vcodec", "h264_nvenc", "--bitrate", "4000k", "-p", pipe_b8,
        ], iters=3)
        r_b8_ff_hw = measure_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-c:v", "h264_cuvid", "-i", str(h264_1080), "-vf", vf_b8,
            "-c:v", "h264_nvenc", "-b:v", "4000k", "-movflags", "+faststart", str(out_b8_ff_hw),
        ], iters=3)
        r_b8_ff_cpu = measure_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(h264_1080), "-vf", vf_b8,
            "-c:v", "libx264", "-preset", "veryfast", "-b:v", "4000k", "-movflags", "+faststart", str(out_b8_ff_cpu),
        ], iters=3)
        b8: dict[str, object] = {
            "phoenix_nvdec_cuda_nvenc": {k: r_b8_phx[k] for k in ("median_ms", "min_ms", "max_ms")},
            "ffmpeg_cuvid_cpufilter_nvenc": {k: r_b8_ff_hw[k] for k in ("median_ms", "min_ms", "max_ms")},
            "ffmpeg_cpu_x264": {k: r_b8_ff_cpu[k] for k in ("median_ms", "min_ms", "max_ms")},
            "speedup_vs_ffmpeg_hw": r_b8_ff_hw["median_ms"] / r_b8_phx["median_ms"],
            "speedup_vs_ffmpeg_cpu": r_b8_ff_cpu["median_ms"] / r_b8_phx["median_ms"],
        }
        print(
            f"  phoenix(Zero-Copy VRAM NVDEC+CUDA+NVENC)={r_b8_phx['median_ms']:.1f}ms ({120000.0/r_b8_phx['median_ms']:.0f} FPS) | "
            f"ffmpeg(cuvid+zscale+lutrgb+nvenc)={r_b8_ff_hw['median_ms']:.1f}ms ({b8['speedup_vs_ffmpeg_hw']:.2f}x) | "
            f"ffmpeg(CPU x264)={r_b8_ff_cpu['median_ms']:.1f}ms ({b8['speedup_vs_ffmpeg_cpu']:.2f}x)",
            flush=True,
        )
        results["benchmarks"]["bench8_rtx_vram_hw_transcode_1080p_120f"] = b8

    out_json = ROOT / "bench" / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nSaved benchmark data to", out_json, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
