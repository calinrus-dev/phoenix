#!/usr/bin/env python3
"""Adversarial corruption, overflow, OOM-bomb, and deterministic fuzzing gate for Phoenix."""

from __future__ import annotations

import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "phoenix"


def run_phx(*args: str, timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(BIN), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    # Hard security invariant: NEVER crash with a signal (SIGSEGV=-11, SIGABRT=-6, SIGBUS=-7, SIGFPE=-8)
    assert proc.returncode >= 0, (
        f"CRASH (signal {-proc.returncode}) on phoenix {' '.join(args)}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc


def assert_clean_reject(*args: str) -> None:
    proc = run_phx(*args)
    assert proc.returncode != 0, f"Expected rejection on phoenix {' '.join(args)}, got exit 0: {proc.stdout}"
    assert "error:" in proc.stderr, f"Expected clean 'error:' on stderr for {' '.join(args)}, got:\n{proc.stderr}"
    assert "Unhandled exception" not in proc.stderr, f"Raw Mojo traceback leaked:\n{proc.stderr}"


def box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def main() -> int:
    assert BIN.exists(), f"Missing built binary: {BIN}"
    rng = random.Random(20261215)
    cases = 0

    with tempfile.TemporaryDirectory(prefix="phx_fuzz_") as tmp:
        td = Path(tmp)

        # 1) Crafted MP4/ISOBMFF attack vectors
        attacks: dict[str, bytes] = {
            "empty.mp4": b"",
            "tiny4.mp4": b"\x00\x00\x00\x04",
            "bad_size_lt8.mp4": struct.pack(">I4s", 3, b"ftyp") + b"isom",
            "overflow_size64.mp4": struct.pack(">I4sQ", 1, b"ftyp", 0xFFFFFFFFFFFFFFFF) + b"isom",
            "trunc_size64.mp4": struct.pack(">I4s", 1, b"ftyp") + b"\x00\x00",
            "box_past_eof.mp4": struct.pack(">I4s", 999999, b"ftyp") + b"isom",
            "deep_nesting_bomb.mp4": (
                box(b"ftyp", b"isom\x00\x00\x02\x00")
                + b"".join(struct.pack(">I4s", 8 * (32 - i), b"moov") for i in range(32))
            ),
            "oom_stsz_bomb.mp4": (
                box(b"ftyp", b"isom\x00\x00\x02\x00")
                + box(
                    b"moov",
                    box(
                        b"trak",
                        box(
                            b"mdia",
                            box(
                                b"minf",
                                box(
                                    b"stbl",
                                    box(b"stsz", struct.pack(">IIII", 0, 0, 0x7FFFFFFF, 16)),
                                ),
                            ),
                        ),
                    ),
                )
            ),
            "oob_stco.mp4": (
                box(b"ftyp", b"isom\x00\x00\x02\x00")
                + box(
                    b"moov",
                    box(
                        b"trak",
                        box(
                            b"mdia",
                            box(
                                b"minf",
                                box(
                                    b"stbl",
                                    box(b"stsc", struct.pack(">IIIII", 0, 1, 1, 1, 1))
                                    + box(b"stsz", struct.pack(">IIII", 0, 0, 1, 64))
                                    + box(b"stco", struct.pack(">III", 0, 1, 0x7FFFFFF0)),
                                ),
                            ),
                        ),
                    ),
                )
            ),
        }

        # 2) Crafted IVF + corrupt AV1 OBU attack vectors
        ivf_hdr = struct.pack("<4sHH4sHHIIII", b"DKIF", 0, 32, b"AV01", 64, 64, 30, 1, 1, 0)
        attacks["ivf_forbidden_obu.ivf"] = ivf_hdr + struct.pack("<IQ", 4, 0) + b"\x8A\x01\x00\x00"
        attacks["ivf_trunc_leb128.ivf"] = ivf_hdr + struct.pack("<IQ", 5, 0) + b"\x0A\x80\x80\x80\x80"
        attacks["ivf_huge_obu_sz.ivf"] = ivf_hdr + struct.pack("<IQ", 6, 0) + b"\x0A\xFF\xFF\xFF\x7F\x00"
        attacks["ivf_trunc_pkt.ivf"] = ivf_hdr + struct.pack("<IQ", 5000, 0) + b"\x12\x00"

        # 3) Crafted Y4M & WAV attack vectors
        attacks["y4m_zero_dims.y4m"] = b"YUV4MPEG2 W0 H0 F30:1\nFRAME\n"
        attacks["y4m_odd_dims.y4m"] = b"YUV4MPEG2 W101 H100 F30:1\nFRAME\n" + b"\x00" * 20000
        attacks["y4m_huge_dims.y4m"] = b"YUV4MPEG2 W9999999 H9999999 F30:1\nFRAME\n"
        attacks["y4m_unterminated.y4m"] = b"YUV4MPEG2 W64 H64 F30:1"
        attacks["y4m_no_frames.y4m"] = b"YUV4MPEG2 W64 H64 F30:1\n"
        attacks["wav_zero_ch.wav"] = struct.pack(
            "<4sI4s4sIHHIIHH4sI", b"RIFF", 36, b"WAVE", b"fmt ", 16, 1, 0, 48000, 0, 0, 16, b"data", 0
        )
        attacks["wav_zero_sr.wav"] = struct.pack(
            "<4sI4s4sIHHIIHH4sI", b"RIFF", 36, b"WAVE", b"fmt ", 16, 1, 2, 0, 0, 4, 16, b"data", 16
        ) + b"\x00" * 16
        attacks["wav_empty_data.wav"] = struct.pack(
            "<4sI4s4sIHHIIHH4sI", b"RIFF", 36, b"WAVE", b"fmt ", 16, 3, 2, 48000, 384000, 8, 32, b"data", 0
        )

        # 3b) Crafted Matroska/WebM EBML & FLAC attack vectors
        attacks["mkv_zero_vint.mkv"] = b"\x1A\x45\xDF\xA3\x00\x00\x00\x00"
        attacks["mkv_trunc_ebml.mkv"] = b"\x1A\x45\xDF\xA3\x9F\x42\x86\x81"
        attacks["mkv_unknown_loop.mkv"] = b"\x1A\x45\xDF\xA3\x81\x00\x18\x53\x80\x67\xFF\x1F\x43\xB6\x75\xFF\xA3\xFF"
        attacks["mkv_huge_size.mkv"] = b"\x1A\x45\xDF\xA3\x01\x7F\xFF\xFF\xFF\xFF\xFF\xFF\x18\x53\x80\x67\x80"
        attacks["flac_trunc.flac"] = b"fLaC\x80\x00\x00\x22\x00\x10"
        attacks["flac_corrupt_meta.flac"] = b"fLaC\x80\x00\x00\x22" + b"\x00" * 34 + b"\xFF\xFF\x00\x00"

        for name, data in attacks.items():
            p = td / name
            p.write_bytes(data)
            assert_clean_reject("validate", str(p))
            cases += 1

        # 4) Seeded bit-flip & truncation fuzzer across 80 mutated container blobs
        valid_y4m = b"YUV4MPEG2 W32 H16 F30:1 Ip A1:1 C420mpeg2\nFRAME\n" + b"\x80" * (32 * 16 * 3 // 2)
        valid_wav = struct.pack(
            "<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + 64, b"WAVE", b"fmt ", 16, 3, 2, 48000, 384000, 8, 32, b"data", 64
        ) + b"\x00" * 64
        valid_ivf = ivf_hdr + struct.pack("<IQ", 2, 0) + b"\x12\x00"
        valid_mp4 = attacks["oob_stco.mp4"]
        seeds = [valid_y4m, valid_wav, valid_ivf, valid_mp4]

        for i in range(80):
            base = bytearray(seeds[i % len(seeds)])
            if i % 3 == 0 and len(base) > 2:
                cut = rng.randint(1, len(base) - 1)
                mutated = bytes(base[:cut])
            else:
                n_flips = rng.randint(1, 6)
                for _ in range(n_flips):
                    idx = rng.randrange(len(base))
                    base[idx] = rng.randrange(256)
                mutated = bytes(base)
            p = td / f"mut_{i}.bin"
            p.write_bytes(mutated)
            # Must NEVER crash or hang on either probe or validate!
            run_phx("probe", str(p))
            run_phx("validate", str(p))
            cases += 2

        # 5) Malformed CLI pipe expressions & .phx scripts
        bad_pipes = [
            "",
            "unknown_op(x=1)",
            "crop(x=1, y=0, w=16, h=16)",
            "crop(x=0, y=0, w=9999, h=9999)",
            "grade(gain=1.2)",
            "to_device() |> to_rgb(matrix=bt709, range=limited)",
            "to_rgb(matrix=bt999, range=limited)",
            "scale(0x0)",
            "scale(100x100, filter=bogus)",
            "crop(x=0, y=0",
        ]
        good_y4m = td / "good.y4m"
        good_y4m.write_bytes(valid_y4m)
        for expr in bad_pipes:
            assert_clean_reject("run", str(good_y4m), "-p", expr, "--dry-run")
            cases += 1

        bad_phx = td / "bad.phx"
        bad_phx.write_text('out x = undefined_var |> to_rgb() |> write("o.y4m")\n', encoding="utf-8")
        assert_clean_reject("run", str(bad_phx), "--dry-run")
        cases += 1

    print(f"PASS test_fuzz | {cases} adversarial/fuzz/malformed cases checked, 0 crashes, 0 raw tracebacks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
