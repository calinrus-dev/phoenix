#!/usr/bin/env python3
"""Real-world FFmpeg interoperability matrix verifying Phoenix MP4/CMAF/IVF/AV1/H.264/HEVC outputs."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "phoenix"


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def verify_ffmpeg_decodes_cleanly(media_path: Path) -> dict[str, object]:
    """Asserts ffmpeg decodes every single frame with zero errors and returns ffprobe JSON."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(media_path), "-f", "null", "-"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0 or proc.stderr.strip():
        raise AssertionError(
            f"ffmpeg reported decode errors on {media_path}:\nRC={proc.returncode}\nSTDERR:\n{proc.stderr}"
        )
    probe = run_cmd([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", "-count_packets", str(media_path),
    ])
    return json.loads(probe.stdout)


def mp4_top_level_boxes(path: Path) -> list[str]:
    data = path.read_bytes()
    pos = 0
    out: list[str] = []
    while pos + 8 <= len(data):
        sz, kind = struct.unpack_from(">I4s", data, pos)
        if sz == 1:
            sz = struct.unpack_from(">Q", data, pos + 8)[0]
        elif sz == 0:
            sz = len(data) - pos
        out.append(kind.decode("ascii", errors="replace"))
        pos += sz
    return out


def has_ffmpeg_encoder(name: str) -> bool:
    out = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True, stderr=subprocess.DEVNULL)
    return f" {name} " in out


def main() -> int:
    assert BIN.exists(), f"Missing built binary: {BIN}"
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("SKIP test_interop | ffmpeg/ffprobe not available in this environment")
        return 0

    checked: list[str] = []

    with tempfile.TemporaryDirectory(prefix="phx_interop_") as tmp:
        td = Path(tmp)

        # 1) H.264 with B-frames (ctts + stss + avcC) + AAC audio -> MP4 Faststart remux & keyframe trim
        h264_mp4 = td / "src_h264_bf.mp4"
        run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-g", "30", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
            str(h264_mp4),
        ])
        v1 = run_cmd([str(BIN), "validate", str(h264_mp4)])
        assert "VALID mp4" in v1.stdout

        remux_h264 = td / "remux_h264_faststart.mp4"
        r1 = run_cmd([str(BIN), "remux", str(h264_mp4), "-o", str(remux_h264)])
        assert "DONE remux | mp4->mp4(faststart) tracks=2" in r1.stdout
        boxes = mp4_top_level_boxes(remux_h264)
        assert boxes.index("moov") < boxes.index("mdat"), f"Expected faststart moov before mdat, got {boxes}"
        info_src = verify_ffmpeg_decodes_cleanly(h264_mp4)
        info_rmx = verify_ffmpeg_decodes_cleanly(remux_h264)
        assert info_rmx["streams"][0]["nb_read_packets"] == info_src["streams"][0]["nb_read_packets"]
        assert info_rmx["streams"][1]["nb_read_packets"] == info_src["streams"][1]["nb_read_packets"]
        checked.append("H.264(B-frames)+AAC faststart remux")

        # Keyframe-aligned lossless trim
        trim_mp4 = td / "trim_h264.mp4"
        run_cmd([str(BIN), "remux", str(h264_mp4), "-o", str(trim_mp4), "--trim", "1.0..2.5"])
        info_trim = verify_ffmpeg_decodes_cleanly(trim_mp4)
        trim_pkts = int(info_trim["streams"][0]["nb_read_packets"])
        assert 35 <= trim_pkts <= 55, f"Unexpected trimmed packet count: {trim_pkts}"
        checked.append(f"H.264 keyframe-trim ({trim_pkts} pkts)")

        # 2) Fragmented CMAF MP4 -> validate + defragment to Faststart MP4
        cmaf_mp4 = td / "src_cmaf.mp4"
        run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            str(cmaf_mp4),
        ])
        vc = run_cmd([str(BIN), "validate", str(cmaf_mp4)])
        assert "VALID mp4" in vc.stdout and "fragmented=yes" in vc.stdout
        defrag_mp4 = td / "defrag_faststart.mp4"
        run_cmd([str(BIN), "remux", str(cmaf_mp4), "-o", str(defrag_mp4)])
        info_cmaf = verify_ffmpeg_decodes_cleanly(cmaf_mp4)
        info_defrag = verify_ffmpeg_decodes_cleanly(defrag_mp4)
        assert info_defrag["streams"][0]["nb_read_packets"] == info_cmaf["streams"][0]["nb_read_packets"]
        assert mp4_top_level_boxes(defrag_mp4).index("moov") < mp4_top_level_boxes(defrag_mp4).index("mdat")
        checked.append("CMAF fragmented->faststart MP4")

        # 3) HEVC (H.265) MP4 remux
        if has_ffmpeg_encoder("libx265"):
            hevc_mp4 = td / "src_hevc.mp4"
            run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=256x144:rate=24:duration=1",
                "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
                "-tag:v", "hvc1", "-pix_fmt", "yuv420p",
                str(hevc_mp4),
            ])
            run_cmd([str(BIN), "validate", str(hevc_mp4)])
            rmx_hevc = td / "remux_hevc.mp4"
            run_cmd([str(BIN), "remux", str(hevc_mp4), "-o", str(rmx_hevc)])
            verify_ffmpeg_decodes_cleanly(rmx_hevc)
            checked.append("HEVC(hvc1) faststart remux")

        # 4) AV1 MP4 <-> IVF lossless roundtrip + real AV1 OBU Sequence Header & av1C build
        av1_enc = "libsvtav1" if has_ffmpeg_encoder("libsvtav1") else ("libaom-av1" if has_ffmpeg_encoder("libaom-av1") else None)
        if av1_enc:
            av1_mp4 = td / "src_av1.mp4"
            enc_extra = ["-preset", "12"] if av1_enc == "libsvtav1" else ["-cpu-used", "8"]
            run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=256x144:rate=24:duration=1",
                "-c:v", av1_enc, *enc_extra, "-pix_fmt", "yuv420p",
                str(av1_mp4),
            ])
            v_av1 = run_cmd([str(BIN), "validate", str(av1_mp4)])
            assert "VALID mp4" in v_av1.stdout and "obu_units=" in v_av1.stdout and "av_seq_hdr=yes" in v_av1.stdout

            av1_ivf = td / "extracted_av1.ivf"
            run_cmd([str(BIN), "remux", str(av1_mp4), "-o", str(av1_ivf)])
            v_ivf = run_cmd([str(BIN), "validate", str(av1_ivf)])
            assert "VALID ivf | codec=AV01" in v_ivf.stdout
            info_ivf = verify_ffmpeg_decodes_cleanly(av1_ivf)

            wrapped_mp4 = td / "wrapped_av1.mp4"
            run_cmd([str(BIN), "remux", str(av1_ivf), "-o", str(wrapped_mp4)])
            info_wrap = verify_ffmpeg_decodes_cleanly(wrapped_mp4)
            assert info_wrap["streams"][0]["nb_read_packets"] == info_ivf["streams"][0]["nb_read_packets"]
            assert mp4_top_level_boxes(wrapped_mp4).index("moov") < mp4_top_level_boxes(wrapped_mp4).index("mdat")
            checked.append("AV1 MP4->IVF->MP4(av1C+OBU)")

    print("PASS test_interop | verified with ffmpeg -v error:", ", ".join(checked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
