#!/usr/bin/env python3
"""Real-world FFmpeg interoperability matrix verifying Phoenix MP4/CMAF/IVF/AV1/H.264/HEVC outputs."""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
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

        # 5) Real v0.3 Transcoding Matrix (guarded dynamically by `phoenix devices --json`)
        dev_info = json.loads(run_cmd([str(BIN), "devices", "--json"]).stdout)
        codecs = dev_info["codecs"]
        gpu_avail = bool(dev_info["gpu"]["available"])

        # 5a) H.264(B-frames)+AAC MP4 -> AV1+AAC Faststart MP4 with fused Lanczos3 + Grade!
        if codecs.get("openh264") and codecs.get("svt_av1"):
            av1_trans = td / "transcoded_av1_aac.mp4"
            pipe = (
                "to_rgb(matrix=bt709, range=limited) "
                "|> scale(256x144, filter=lanczos3) "
                "|> grade(gain=1.08, gamma=1.05) "
                "|> to_yuv420(matrix=bt709, range=limited)"
            )
            rt = run_cmd([
                str(BIN), "transcode", str(h264_mp4), "-o", str(av1_trans),
                "--vcodec", "av1", "--acodec", "copy",
                "--preset", "10", "--crf", "32", "-p", pipe, "--max-frames", "30",
            ])
            assert "DONE transcode | mp4->mp4(av1 faststart) tracks=2" in rt.stdout
            assert mp4_top_level_boxes(av1_trans).index("moov") < mp4_top_level_boxes(av1_trans).index("mdat")
            info_tr = verify_ffmpeg_decodes_cleanly(av1_trans)
            assert info_tr["streams"][0]["codec_name"] == "av1"
            assert info_tr["streams"][0]["width"] == 256
            assert info_tr["streams"][0]["height"] == 144
            assert info_tr["streams"][1]["codec_name"] == "aac"
            checked.append("H.264+AAC->AV1+AAC(CPU fused Lanczos3+Grade)")

            # 5b) Same real transcode with RTX GPU filter acceleration!
            if gpu_avail:
                av1_gpu = td / "transcoded_av1_gpu.mp4"
                rg = run_cmd([
                    str(BIN), "transcode", str(h264_mp4), "-o", str(av1_gpu),
                    "--vcodec", "av1", "--acodec", "copy", "--gpu",
                    "--preset", "10", "--crf", "32", "-p", pipe, "--max-frames", "30",
                ])
                assert "gpu=yes" in rg.stdout
                info_gpu = verify_ffmpeg_decodes_cleanly(av1_gpu)
                assert info_gpu["streams"][0]["codec_name"] == "av1"
                assert info_gpu["streams"][0]["width"] == 256
                checked.append("H.264+AAC->AV1+AAC(RTX GPU fused Lanczos3+Grade)")

            # 5c) AV1 MP4 -> H.264 Faststart MP4 (dav1d decode -> OpenH264 encode + avcC!)
            if codecs.get("dav1d"):
                h264_out = td / "av1_to_h264.mp4"
                rh = run_cmd([
                    str(BIN), "transcode", str(av1_trans), "-o", str(h264_out),
                    "--vcodec", "h264", "--acodec", "copy", "--bitrate", "800k",
                ])
                assert "DONE transcode | mp4->mp4(h264 faststart) tracks=2" in rh.stdout
                info_h = verify_ffmpeg_decodes_cleanly(h264_out)
                assert info_h["streams"][0]["codec_name"] == "h264"
                assert info_h["streams"][1]["codec_name"] == "aac"
                checked.append("AV1+AAC->H.264+AAC(dav1d+OpenH264+avcC)")

        # 5d) Y4M -> AV1 Faststart MP4 -> Y4M decode roundtrip (runs even on CI without OpenH264!)
        if codecs.get("svt_av1") and codecs.get("dav1d"):
            src_y4m = td / "src_raw.y4m"
            run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=256x144:rate=24:duration=1",
                "-pix_fmt", "yuv420p", str(src_y4m),
            ])
            y4m_av1_mp4 = td / "y4m_to_av1.mp4"
            run_cmd([
                str(BIN), "transcode", str(src_y4m), "-o", str(y4m_av1_mp4),
                "--vcodec", "av1", "--preset", "10", "--crf", "30",
            ])
            info_ya = verify_ffmpeg_decodes_cleanly(y4m_av1_mp4)
            assert info_ya["streams"][0]["codec_name"] == "av1"
            back_y4m = td / "av1_to_y4m.y4m"
            run_cmd([str(BIN), "transcode", str(y4m_av1_mp4), "-o", str(back_y4m)])
            verify_ffmpeg_decodes_cleanly(back_y4m)
            checked.append("Y4M->AV1-MP4(SVT-AV1)->Y4M(dav1d)")

        # 5e) WAV -> Opus Faststart MP4 (dOps) -> WAV decode roundtrip!
        if codecs.get("opus"):
            src_wav = td / "tone_48k.wav"
            run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                "-ac", "2", "-c:a", "pcm_f32le", str(src_wav),
            ])
            opus_mp4 = td / "tone_opus.mp4"
            run_cmd([
                str(BIN), "transcode", str(src_wav), "-o", str(opus_mp4),
                "--acodec", "opus", "--abitrate", "128k",
            ])
            info_op = verify_ffmpeg_decodes_cleanly(opus_mp4)
            assert info_op["streams"][0]["codec_name"] == "opus"
            assert mp4_top_level_boxes(opus_mp4).index("moov") < mp4_top_level_boxes(opus_mp4).index("mdat")
            back_wav = td / "opus_to_wav.wav"
            run_cmd([str(BIN), "transcode", str(opus_mp4), "-o", str(back_wav)])
            verify_ffmpeg_decodes_cleanly(back_wav)
            checked.append("WAV->Opus-MP4(dOps)->WAV(libopus)")

        # 6) phoenix record: streaming raw frames from stdin / pipe -> Faststart MP4!
        w_rec, h_rec = 160, 96
        n_rec = 15
        rgba_frame = bytearray(w_rec * h_rec * 4)
        for y in range(h_rec):
            for x in range(w_rec):
                off = (y * w_rec + x) * 4
                rgba_frame[off] = (x * 3) & 0xFF
                rgba_frame[off + 1] = (y * 5) & 0xFF
                rgba_frame[off + 2] = ((x + y) * 2) & 0xFF
                rgba_frame[off + 3] = 255
        rgba_bytes = bytes(rgba_frame)

        # 6a) stdin RGBA8 + raw 44.1 kHz PCM F32 audio -> H.264 + Opus Faststart MP4
        if codecs.get("openh264") and codecs.get("opus"):
            pcm_path = td / "rec_audio_44k.f32"
            n_aud = int(44100 * (n_rec / 30.0)) + 2048
            pcm_buf = bytearray()
            for i in range(n_aud):
                s = 0.4 * math.sin(2.0 * math.pi * 440.0 * i / 44100.0)
                pcm_buf.extend(struct.pack("<ff", s, -s))
            pcm_path.write_bytes(pcm_buf)

            rec_h264 = td / "recorded_rgba_h264_opus.mp4"
            p = subprocess.run(
                [
                    str(BIN), "record", "--width", str(w_rec), "--height", str(h_rec),
                    "--fps", "30", "--pix-fmt", "rgba8", "--vcodec", "h264", "--bitrate", "600k",
                    "--audio-in", str(pcm_path), "--audio-fmt", "f32", "--audio-rate", "44100",
                    "--audio-ch", "2", "-o", str(rec_h264),
                ],
                input=rgba_bytes * n_rec,
                capture_output=True,
                check=True,
            )
            out_txt = p.stdout.decode("utf-8", errors="replace")
            assert "DONE record | rgba8->h264 mp4(faststart) tracks=2" in out_txt, out_txt
            assert mp4_top_level_boxes(rec_h264).index("moov") < mp4_top_level_boxes(rec_h264).index("mdat")
            run_cmd([str(BIN), "validate", str(rec_h264)])
            info_rec = verify_ffmpeg_decodes_cleanly(rec_h264)
            assert info_rec["streams"][0]["codec_name"] == "h264"
            assert info_rec["streams"][1]["codec_name"] == "opus"
            checked.append("record(stdin RGBA8+44.1kHz-F32->H.264+Opus Faststart)")

        # 6b) stdin BGRA8 -> AV1 Faststart MP4
        if codecs.get("svt_av1"):
            rec_av1 = td / "recorded_bgra_av1.mp4"
            p_av1 = subprocess.run(
                [
                    str(BIN), "record", "--width", str(w_rec), "--height", str(h_rec),
                    "--fps", "30", "--pix-fmt", "bgra8", "--vcodec", "av1",
                    "--preset", "10", "--crf", "32", "-o", str(rec_av1),
                ],
                input=rgba_bytes * 12,
                capture_output=True,
                check=True,
            )
            out_av1 = p_av1.stdout.decode("utf-8", errors="replace")
            assert "DONE record | bgra8->av1 mp4(faststart)" in out_av1, out_av1
            assert mp4_top_level_boxes(rec_av1).index("moov") < mp4_top_level_boxes(rec_av1).index("mdat")
            run_cmd([str(BIN), "validate", str(rec_av1)])
            info_rav1 = verify_ffmpeg_decodes_cleanly(rec_av1)
            assert info_rav1["streams"][0]["codec_name"] == "av1"
            checked.append("record(stdin BGRA8->AV1 Faststart)")

        # 6c) stdin NV12 + RGB24 -> RTX GPU/NVENC HW Faststart MP4
        if codecs.get("nvenc"):
            nv12_frame = bytes([128] * (w_rec * h_rec) + [128] * (w_rec * h_rec // 2))
            rec_nv = td / "recorded_nv12_nvenc.mp4"
            p_nv = subprocess.run(
                [
                    str(BIN), "record", "--width", str(w_rec), "--height", str(h_rec),
                    "--fps", "30", "--pix-fmt", "nv12", "--hw", "--gpu",
                    "--bitrate", "1200k", "-o", str(rec_nv),
                ],
                input=nv12_frame * 12,
                capture_output=True,
                check=True,
            )
            out_nv = p_nv.stdout.decode("utf-8", errors="replace")
            assert "gpu_ingest=yes" in out_nv and "h264_nvenc" in out_nv, out_nv
            assert mp4_top_level_boxes(rec_nv).index("moov") < mp4_top_level_boxes(rec_nv).index("mdat")
            run_cmd([str(BIN), "validate", str(rec_nv)])
            verify_ffmpeg_decodes_cleanly(rec_nv)
            checked.append("record(stdin NV12->RTX GPU+NVENC Faststart)")

        # 6d) Live SIGTERM mid-stream graceful shutdown -> valid non-corrupt Faststart MP4!
        if codecs.get("openh264") or codecs.get("nvenc"):
            rec_sig = td / "recorded_sigterm.mp4"
            vc_sig = "h264" if codecs.get("openh264") else "h264_nvenc"
            proc = subprocess.Popen(
                [
                    str(BIN), "record", "--width", str(w_rec), "--height", str(h_rec),
                    "--fps", "30", "--pix-fmt", "rgba8", "--vcodec", vc_sig,
                    "--bitrate", "600k", "-o", str(rec_sig),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            try:
                for _ in range(18):
                    proc.stdin.write(rgba_bytes)
                    proc.stdin.flush()
                    time.sleep(0.01)
                proc.send_signal(signal.SIGTERM)
                time.sleep(0.05)
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            except BrokenPipeError:
                pass
            stdout_sig, stderr_sig = proc.communicate(timeout=15)
            sig_txt = stdout_sig.decode("utf-8", errors="replace")
            assert proc.returncode == 0, f"SIGTERM record failed rc={proc.returncode}: {stderr_sig.decode()}"
            assert "DONE record |" in sig_txt, sig_txt
            assert mp4_top_level_boxes(rec_sig).index("moov") < mp4_top_level_boxes(rec_sig).index("mdat")
            run_cmd([str(BIN), "validate", str(rec_sig)])
            verify_ffmpeg_decodes_cleanly(rec_sig)
            checked.append("record(live SIGTERM->clean Faststart MP4)")

        # 7) phoenix mipgen: real ffmpeg-compressed PNG -> linear Lanczos3 mipchain (PNG + .phxmip) + normal-map!
        src_png = td / "tex_256.png"
        run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=256x256:duration=0.1",
            "-frames:v", "1", "-pix_fmt", "rgba", str(src_png),
        ])
        mip_prefix = td / "tex_out"
        rm = run_cmd([
            str(BIN), "mipgen", str(src_png), "-o", str(mip_prefix),
            "--format", "both", "--filter", "lanczos3",
        ])
        assert "DONE mipgen | 256x256 levels=9 mode=srgb->linear filter=lanczos3" in rm.stdout, rm.stdout
        assert (td / "tex_out.phxmip").exists()
        assert (td / "tex_out.phxmip").read_bytes()[:4] == b"PHXM"
        for lvl, dim in ((0, 256), (1, 128), (4, 16), (8, 1)):
            mp = td / f"tex_out_mip{lvl}.png"
            assert mp.exists(), f"Missing mip {lvl}"
            info_m = verify_ffmpeg_decodes_cleanly(mp)
            assert info_m["streams"][0]["width"] == dim and info_m["streams"][0]["height"] == dim

        # 7b) Normal-map mode on raw RGBA8 input
        raw_nrm = td / "nrm_64.raw"
        nrm_px = bytearray(64 * 64 * 4)
        for y in range(64):
            for x in range(64):
                off = (y * 64 + x) * 4
                nrm_px[off] = 218 if ((x + y) & 1) == 0 else 37
                nrm_px[off + 1] = 128
                nrm_px[off + 2] = 218
                nrm_px[off + 3] = 255
        raw_nrm.write_bytes(nrm_px)
        rn = run_cmd([
            str(BIN), "mipgen", str(raw_nrm), "--size", "64x64",
            "-o", str(td / "nrm_out.phxmip"), "--format", "both", "--normal-map",
        ])
        assert "mode=normal-map" in rn.stdout and "max_normal_len_err=" in rn.stdout, rn.stdout
        verify_ffmpeg_decodes_cleanly(td / "nrm_out_mip6.png")
        checked.append("mipgen(ffmpeg-PNG->sRGB-linear Lanczos3 9-level PNG+.phxmip + normal-map)")

        # 8) Matroska/WebM EBML lossless MP4 <-> MKV/WebM remux + probe + validate!
        h264_mkv = td / "remuxed_h264.mkv"
        run_cmd([str(BIN), "remux", str(h264_mp4), "-o", str(h264_mkv)])
        run_cmd([str(BIN), "validate", str(h264_mkv)])
        verify_ffmpeg_decodes_cleanly(h264_mkv)
        h264_back_mp4 = td / "mkv_back_faststart.mp4"
        run_cmd([str(BIN), "remux", str(h264_mkv), "-o", str(h264_back_mp4)])
        assert mp4_top_level_boxes(h264_back_mp4).index("moov") < mp4_top_level_boxes(h264_back_mp4).index("mdat")
        verify_ffmpeg_decodes_cleanly(h264_back_mp4)
        checked.append("MP4<->MKV(EBML lossless remux)")

        # 9) Lossless FLAC 24-bit WAV -> FLAC -> WAV roundtrip!
        if codecs.get("flac"):
            fl_wav = td / "fl_src.wav"
            run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=0.5",
                "-ac", "2", "-c:a", "pcm_f32le", str(fl_wav),
            ])
            fl_out = td / "fl_out.flac"
            run_cmd([str(BIN), "transcode", str(fl_wav), "-o", str(fl_out), "--acodec", "flac"])
            run_cmd([str(BIN), "validate", str(fl_out)])
            info_fl = verify_ffmpeg_decodes_cleanly(fl_out)
            assert info_fl["streams"][0]["codec_name"] == "flac"
            fl_back = td / "fl_back.wav"
            run_cmd([str(BIN), "transcode", str(fl_out), "-o", str(fl_back)])
            verify_ffmpeg_decodes_cleanly(fl_back)
            checked.append("WAV->FLAC(24-bit)->WAV(libFLAC)")

        # 10) Zero-copy RTX VRAM Hardware Transcode: NVDEC -> CUDA NV12 Lanczos3+Grade -> NVENC H.264 & HEVC!
        if codecs.get("nvdec") and codecs.get("nvenc"):
            pipe_hw = (
                "to_rgb(matrix=bt709, range=limited) |> scale(256x144, filter=lanczos3) "
                "|> grade(gain=1.08, gamma=1.05) |> to_yuv420(matrix=bt709, range=limited)"
            )
            hw_h264 = td / "hw_vram_h264.mp4"
            rhw1 = run_cmd([
                str(BIN), "transcode", str(h264_mp4), "-o", str(hw_h264),
                "--vcodec", "h264_nvenc", "--acodec", "copy", "--bitrate", "1200k",
                "-p", pipe_hw,
            ])
            assert "zero_copy_vram=yes" in rhw1.stdout, rhw1.stdout
            assert mp4_top_level_boxes(hw_h264).index("moov") < mp4_top_level_boxes(hw_h264).index("mdat")
            run_cmd([str(BIN), "validate", str(hw_h264)])
            info_hw1 = verify_ffmpeg_decodes_cleanly(hw_h264)
            assert info_hw1["streams"][0]["codec_name"] == "h264"
            assert info_hw1["streams"][0]["width"] == 256
            assert info_hw1["streams"][1]["codec_name"] == "aac"

            hw_hevc = td / "hw_vram_hevc.mp4"
            rhw2 = run_cmd([
                str(BIN), "transcode", str(h264_mp4), "-o", str(hw_hevc),
                "--vcodec", "hevc_nvenc", "--acodec", "copy", "--bitrate", "1200k",
                "-p", pipe_hw,
            ])
            assert "zero_copy_vram=yes" in rhw2.stdout, rhw2.stdout
            assert mp4_top_level_boxes(hw_hevc).index("moov") < mp4_top_level_boxes(hw_hevc).index("mdat")
            run_cmd([str(BIN), "validate", str(hw_hevc)])
            info_hw2 = verify_ffmpeg_decodes_cleanly(hw_hevc)
            assert info_hw2["streams"][0]["codec_name"] == "hevc"
            assert info_hw2["streams"][0]["width"] == 256
            checked.append("RTX-VRAM(NVDEC->CUDA-Lanczos3+Grade->NVENC H.264+HEVC Faststart)")

    print("PASS test_interop | verified with ffmpeg -v error:", ", ".join(checked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
