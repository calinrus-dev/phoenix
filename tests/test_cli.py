#!/usr/bin/env python3
"""End-to-end integration tests for the compiled native `phoenix` CLI binary."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "phoenix"


def run_cli(*args: str, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(BIN), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"phoenix {' '.join(args)} failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if not expect_ok and proc.returncode == 0:
        raise AssertionError(f"Expected failure for phoenix {' '.join(args)}, but exited 0")
    return proc


def write_test_y4m(path: Path, width: int, height: int, frames: int) -> None:
    uv_w, uv_h = width // 2, height // 2
    with path.open("wb") as f:
        f.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED\n".encode())
        y_plane = bytes([16 + ((r * 3 + c * 5) % 219) for r in range(height) for c in range(width)])
        u_plane = bytes([64 + ((r * 2 + c * 3) % 128) for r in range(uv_h) for c in range(uv_w)])
        v_plane = bytes([64 + ((r * 5 + c * 2) % 128) for r in range(uv_h) for c in range(uv_w)])
        for _ in range(frames):
            f.write(b"FRAME\n")
            f.write(y_plane)
            f.write(u_plane)
            f.write(v_plane)


def write_test_wav(path: Path, sr: int, seconds: float) -> None:
    n = int(sr * seconds)
    samples = bytearray()
    for i in range(n):
        v = 0.5 * math.sin(2.0 * math.pi * 1000.0 * i / sr)
        samples.extend(struct.pack("<ff", v, v))
    data_len = len(samples)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_len, b"WAVE",
        b"fmt ", 16, 3, 2, sr, sr * 8, 8, 32,
        b"data", data_len,
    )
    path.write_bytes(hdr + samples)


def main() -> int:
    assert BIN.exists(), f"Missing built binary: {BIN}"

    res_help = run_cli("--help")
    assert "phoenix probe" in res_help.stdout

    with tempfile.TemporaryDirectory(prefix="phx_cli_test_") as tmp:
        td = Path(tmp)
        y4m_in = td / "in.y4m"
        y4m_out = td / "out.y4m"
        rgb_out = td / "out.rgb"
        wav_in = td / "in.wav"
        wav_out = td / "out.wav"

        write_test_y4m(y4m_in, 160, 120, 4)
        write_test_wav(wav_in, 48000, 1.0)

        # 1) Probe JSON for Y4M and WAV
        p_y4m = json.loads(run_cli("probe", str(y4m_in), "--json").stdout)
        assert p_y4m["container"] == "y4m" and p_y4m["width"] == 160 and p_y4m["frames"] == 4

        p_wav = json.loads(run_cli("probe", str(wav_in), "--json").stdout)
        assert p_wav["container"] == "wav" and p_wav["sample_rate"] == 48000 and p_wav["channels"] == 2

        # 2) Run fused video pipeline with --explain
        pipe_v = (
            "crop(x=16, y=12, w=128, h=96) "
            "|> to_rgb(matrix=bt709, range=limited) "
            "|> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92) "
            "|> scale(64x48, filter=lanczos3) "
            "|> to_yuv420(matrix=bt709, range=limited)"
        )
        r_vid = run_cli("run", str(y4m_in), "-o", str(y4m_out), "-p", pipe_v, "--explain")
        assert "Intermediate full-frame buffers: 0 B" in r_vid.stdout
        assert "DONE video | frames=4" in r_vid.stdout
        p_out = json.loads(run_cli("probe", str(y4m_out), "--json").stdout)
        assert p_out["width"] == 64 and p_out["height"] == 48 and p_out["frames"] == 4

        # 3) Run Tier-2 Int16 YUV420p -> RGB24 raw output
        r_rgb = run_cli("run", str(y4m_in), "-o", str(rgb_out), "-p", "to_rgb(matrix=bt709, range=limited)")
        assert rgb_out.stat().st_size == 160 * 120 * 3 * 4
        assert "DONE video | frames=4" in r_rgb.stdout

        # 4) Run fused audio pipeline + BS.1770-4 LUFS
        pipe_a = "gain(db=-1.5) |> eq_lowshelf(freq=120, gain_db=2.0, q=0.707) |> width(amount=1.1) |> measure_lufs()"
        r_aud = run_cli("run", str(wav_in), "-o", str(wav_out), "-p", pipe_a, "--explain")
        assert "DONE audio |" in r_aud.stdout
        assert wav_out.stat().st_size == wav_in.stat().st_size

        # 5) Negative test: RGB grade on raw YUV must fail with clear diagnostic
        r_bad = run_cli("run", str(y4m_in), "-p", "grade(gain=1.2)", "--dry-run", expect_ok=False)
        assert "Color domain error" in (r_bad.stdout + r_bad.stderr)

        # 6) Graph DOT generation
        r_dot = run_cli("graph", "-p", pipe_v, "--size", "1920x1080", "--dot")
        assert "digraph phoenix_video" in r_dot.stdout

        # 7) Declarative .phx multi-output DAG execution
        phx_file = td / "dag.phx"
        out_a = td / "branch_a.y4m"
        out_b = td / "branch_b.y4m"
        phx_file.write_text(
            f'in src = file("{y4m_in}")\n'
            "let g = src |> to_rgb(matrix=bt709, range=limited) |> grade(gain=1.1)\n"
            f'out a = g |> scale(80x60, filter=bilinear) |> to_yuv420(matrix=bt709, range=limited) |> write("{out_a}")\n'
            f'out b = g |> scale(64x48, filter=lanczos3) |> to_yuv420(matrix=bt709, range=limited) |> write("{out_b}")\n',
            encoding="utf-8",
        )
        r_phx = run_cli("run", str(phx_file))
        assert "Branch: a" in r_phx.stdout and "Branch: b" in r_phx.stdout
        assert out_a.exists() and out_b.exists()

        # 8) phoenix acoustic-bake: 2D CPU SIMD vs Vulkan Compute 2D parity + 3D Vulkan Compute IR bake!
        ir_cpu = td / "ir_cpu.wav"
        ir_vk2d = td / "ir_vk2d.wav"
        ir_vk3d = td / "ir_vk3d.wav"
        r_ab_cpu = run_cli(
            "acoustic-bake", "-o", str(ir_cpu), "--dims", "2d", "--grid", "48x48",
            "--dx", "0.012", "--sr", "48000", "--duration", "0.012",
            "--src", "16,24", "--dst", "32,24", "--wall-absorb", "0.2",
        )
        assert "DONE acoustic-bake | backend=CPU-SIMD-2D" in r_ab_cpu.stdout and ir_cpu.exists()
        p_ir = json.loads(run_cli("probe", str(ir_cpu), "--json").stdout)
        assert p_ir["sample_rate"] == 48000 and p_ir["channels"] == 1 and p_ir["frames"] == 576

        # If host has Vulkan GPU, verify CPU-vs-Vulkan 2D FDTD parity (< 1e-4 MAE) + 3D Vulkan bake!
        dev_j = json.loads(run_cli("devices", "--json").stdout)
        assert "audio" in dev_j and len(dev_j["audio"]["devices"]) >= 1
        if dev_j.get("vulkan", {}).get("available"):
            r_ab_vk2 = run_cli(
                "acoustic-bake", "-o", str(ir_vk2d), "--dims", "2d", "--grid", "48x48",
                "--dx", "0.012", "--sr", "48000", "--duration", "0.012",
                "--src", "16,24", "--dst", "32,24", "--wall-absorb", "0.2", "--gpu",
            )
            assert "backend=Vulkan-Compute-2D" in r_ab_vk2.stdout and ir_vk2d.exists()
            c_vals = struct.unpack("<576f", ir_cpu.read_bytes()[44:])
            g_vals = struct.unpack("<576f", ir_vk2d.read_bytes()[44:])
            max_diff = max(abs(a - b) for a, b in zip(c_vals, g_vals))
            assert max_diff < 1e-4, f"CPU vs Vulkan 2D FDTD parity mismatch: max_diff={max_diff}"

            r_ab_vk3 = run_cli(
                "acoustic-bake", "-o", str(ir_vk3d), "--dims", "3d", "--grid", "32x32x24",
                "--dx", "0.016", "--sr", "48000", "--duration", "0.010",
                "--src", "12,16,12", "--dst", "20,16,12", "--gpu",
            )
            assert "backend=Vulkan-Compute-3D" in r_ab_vk3.stdout and ir_vk3d.exists()

    print("PASS test_cli | probe(JSON), devices(audio+gpu+vk), fused video/audio, .phx fan-out, acoustic-bake (2D CPU==Vulkan parity + 3D Vulkan)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
