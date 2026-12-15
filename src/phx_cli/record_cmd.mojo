"""Streaming raw frame recorder (`phoenix record`): stdin / named pipe -> MP4 Faststart (O(1) RAM)."""

from std.benchmark import keep
from phx_audio import AudioArena, PHX_AUD_OK, PolyphaseResampler
from phx_codec import (
    Av1Encoder,
    H264Encoder,
    NvEncoder,
    OpusEncoder,
    annexb_to_avcc,
    annexb_to_hvcc,
    build_avcc_payload,
    build_hvcc_payload,
    has_nvenc,
    has_opus,
)
from phx_core import (
    BufferRef,
    GpuBufferRef,
    MATRIX_BT709,
    PHX_HW_CODEC_H264,
    PHX_HW_CODEC_HEVC,
    RANGE_LIMITED,
    VideoFormat,
    VideoFrame,
    copy_bytes,
    pal_install_signal_handlers,
    pal_peak_rss_kb,
    pal_signal_stop_requested,
    pal_stream_close_read,
    pal_stream_open_read,
    pal_stream_read_exact,
    pal_time_ns,
)
from phx_dsp import (
    gpu_init_device,
    gpu_nv12_pack_pitch,
    gpu_packed_rgb_to_nv12,
    gpu_sync_stream,
    nv12_to_yuv420p,
    packed_rgb_to_yuv420p,
    probe_gpu_device,
)
from phx_io import (
    Mp4EncodedTrack,
    build_av1c_payload,
    build_audio_stsd_entry,
    build_visual_stsd_entry,
    parse_obu_packet,
    write_encoded_faststart_mp4,
)


def _parse_fps(spec: String) raises -> Tuple[Int, Int]:
    var s = String(spec.strip())
    if s.byte_length() == 0:
        return (30, 1)
    var parts = s.split("/")
    if len(parts) == 2:
        var n = Int(String(parts[0]))
        var d = Int(String(parts[1]))
        if n <= 0 or d <= 0:
            raise Error("Invalid --fps rational: " + spec)
        return (n, d)
    var n = Int(s)
    if n <= 0:
        raise Error("Invalid --fps value: " + spec)
    return (n, 1)


def _parse_bitrate_bps(spec: String, default_bps: Int) raises -> Int:
    var s = String(spec.strip()).lower()
    if s.byte_length() == 0:
        return default_bps
    if s.endswith("m") and s.byte_length() > 1:
        return Int(Float64(String(s[byte=0 : s.byte_length() - 1])) * 1000000.0)
    if s.endswith("k") and s.byte_length() > 1:
        return Int(Float64(String(s[byte=0 : s.byte_length() - 1])) * 1000.0)
    return Int(s)


def _pix_fmt_frame_bytes(pix_fmt: String, width: Int, height: Int) raises -> Tuple[Int, Int, Bool]:
    """Returns (frame_bytes, bpp_or_0_for_nv12, is_bgr)."""
    var p = String(pix_fmt.strip()).lower()
    if p == "rgba8" or p == "rgba":
        return (width * height * 4, 4, False)
    if p == "bgra8" or p == "bgra":
        return (width * height * 4, 4, True)
    if p == "rgb24" or p == "rgb":
        return (width * height * 3, 3, False)
    if p == "nv12":
        return ((width * height * 3) // 2, 0, False)
    raise Error("Unsupported --pix-fmt '" + pix_fmt + "' (expected: rgba8, bgra8, rgb24, nv12)")


def _drain_audio_to_opus(
    audio_fd: Int32,
    audio_is_s16: Bool,
    in_sr: Int,
    channels: Int,
    mut enc: OpusEncoder,
    mut resampler: Optional[PolyphaseResampler],
    mut raw_buf: List[UInt8],
    mut f32_in: List[Float32],
    mut f32_48k: List[Float32],
    mut opus_fifo: List[Float32],
    mut audio_track: Mp4EncodedTrack,
    mut audio_pts: Int64,
    target_in_frames: Int,
) raises -> Bool:
    """Reads up to `target_in_frames` raw PCM frames from `audio_fd` and encodes 20 ms Opus packets."""
    var frame_sz = channels * (2 if audio_is_s16 else 4)
    var need_bytes = target_in_frames * frame_sz
    if need_bytes <= 0:
        return True
    if len(raw_buf) < need_bytes:
        raw_buf.resize(need_bytes, 0)
    var got = pal_stream_read_exact(audio_fd, Int(raw_buf.unsafe_ptr()), Int64(need_bytes))
    if got <= 0:
        return False
    var got_frames = Int(got) // frame_sz
    if got_frames <= 0:
        return False

    var total_in_samples = got_frames * channels
    if len(f32_in) < total_in_samples:
        f32_in.resize(total_in_samples, Float32(0.0))
    if audio_is_s16:
        var s16p = Pointer[Int16, ImmutAnyOrigin](unsafe_from_address=Int(raw_buf.unsafe_ptr()))
        comptime INV_32768 = Float32(1.0 / 32768.0)
        for k in range(total_in_samples):
            f32_in[k] = Float32(s16p[unsafe_offset=k]) * INV_32768
    else:
        copy_bytes(Int(f32_in.unsafe_ptr()), Int(raw_buf.unsafe_ptr()), total_in_samples * 4)

    if resampler:
        var cap = resampler.value().max_output_frames(got_frames) + 32
        if len(f32_48k) < cap * channels:
            f32_48k.resize(cap * channels, Float32(0.0))
        var n48 = resampler.value().process_interleaved(
            Int(f32_in.unsafe_ptr()), got_frames, Int(f32_48k.unsafe_ptr()), cap
        )
        if n48 < 0:
            raise Error("PolyphaseResampler error in record_cmd (code=" + String(n48) + ")")
        for k in range(n48 * channels):
            opus_fifo.append(f32_48k[k])
    else:
        for k in range(total_in_samples):
            opus_fifo.append(f32_in[k])

    comptime OPUS_FRAME: Int = 960  # 20 ms @ 48 kHz
    var chunk_samples = OPUS_FRAME * channels
    while len(opus_fifo) >= chunk_samples:
        var pkt = enc.encode_frame_f32(Int(opus_fifo.unsafe_ptr()), OPUS_FRAME, audio_pts)
        audio_track.append_sample(
            pkt.payload.copy(), pkt.byte_len, audio_pts, audio_pts, Int32(OPUS_FRAME), True
        )
        audio_pts += Int64(OPUS_FRAME)
        var rem = len(opus_fifo) - chunk_samples
        if rem > 0:
            for k in range(rem):
                opus_fifo[k] = opus_fifo[k + chunk_samples]
        opus_fifo.resize(rem, Float32(0.0))

    return Int(got) == need_bytes


def _flush_opus_fifo(
    mut enc: OpusEncoder,
    mut opus_fifo: List[Float32],
    channels: Int,
    mut audio_track: Mp4EncodedTrack,
    mut audio_pts: Int64,
) raises:
    comptime OPUS_FRAME: Int = 960
    var chunk_samples = OPUS_FRAME * channels
    if len(opus_fifo) > 0:
        while len(opus_fifo) < chunk_samples:
            opus_fifo.append(Float32(0.0))
        var pkt = enc.encode_frame_f32(Int(opus_fifo.unsafe_ptr()), OPUS_FRAME, audio_pts)
        audio_track.append_sample(
            pkt.payload.copy(), pkt.byte_len, audio_pts, audio_pts, Int32(OPUS_FRAME), True
        )
        audio_pts += Int64(OPUS_FRAME)
        opus_fifo.resize(0, Float32(0.0))


def cmd_record(
    in_path: String,
    out_path: String,
    width: Int,
    height: Int,
    fps_spec: String,
    pix_fmt: String,
    vcodec_in: String,
    use_gpu: Bool,
    use_hw: Bool,
    crf: Int,
    bitrate_spec: String,
    preset: Int,
    keyint: Int,
    threads: Int,
    audio_in_path: String,
    audio_fmt: String,
    audio_rate: Int,
    audio_ch: Int,
    abitrate_spec: String,
    max_frames: Int,
) raises:
    """Records raw video (and optional raw PCM audio) from stdin/pipe into a Faststart MP4."""
    if out_path.byte_length() == 0:
        raise Error("phoenix record requires -o <output.mp4>")
    if not out_path.endswith(".mp4"):
        raise Error("phoenix record currently outputs Faststart MP4 (.mp4)")
    if width <= 0 or height <= 0 or (width & 1) != 0 or (height & 1) != 0:
        raise Error("phoenix record requires positive even --width and --height")

    var fps = _parse_fps(fps_spec)
    var fps_num = fps[0]
    var fps_den = fps[1]
    var pspec = _pix_fmt_frame_bytes(pix_fmt, width, height)
    var frame_bytes = pspec[0]
    var bpp = pspec[1]
    var is_bgr = pspec[2]
    var bitrate_bps = _parse_bitrate_bps(bitrate_spec, 4000000)
    var abitrate_bps = _parse_bitrate_bps(abitrate_spec, 128000)

    var vc = String(vcodec_in.strip()).lower()
    if vc.byte_length() == 0:
        vc = "h264_nvenc" if (use_hw and has_nvenc()) else "h264"
    elif use_hw and vc == "h264" and has_nvenc():
        vc = "h264_nvenc"
    elif use_hw and vc == "hevc" and has_nvenc():
        vc = "hevc_nvenc"

    var is_nvenc = vc == "h264_nvenc" or vc == "hevc_nvenc"
    if is_nvenc and not has_nvenc():
        if use_hw and vc == "h264_nvenc":
            # Graceful fallback to software OpenH264 when --hw requested on non-NVIDIA host.
            vc = "h264"
            is_nvenc = False
        else:
            raise Error("Requested NVENC codec '" + vc + "' but NVENC is unavailable on this host")

    var in_fd = pal_stream_open_read(in_path if in_path.byte_length() > 0 else String("-"))
    if in_fd < 0:
        raise Error("Failed to open video input stream: " + in_path)

    # Optional streaming raw PCM audio input -> Opus track
    var has_audio = audio_in_path.byte_length() > 0
    var audio_fd: Int32 = -1
    var audio_is_s16 = String(audio_fmt.strip()).lower() == "s16"
    var opus_enc: Optional[OpusEncoder] = None
    var audio_rs: Optional[PolyphaseResampler] = None
    var audio_rs_mem = List[UInt8]()
    var audio_track: Optional[Mp4EncodedTrack] = None
    var audio_raw_buf = List[UInt8]()
    var audio_f32_in = List[Float32]()
    var audio_f32_48k = List[Float32]()
    var opus_fifo = List[Float32]()
    var audio_pts: Int64 = 0
    var audio_open = False
    var audio_frames_per_vframe = 0

    if has_audio:
        if not has_opus():
            pal_stream_close_read(in_fd)
            raise Error("--audio-in requires libopus support")
        if audio_ch != 1 and audio_ch != 2:
            pal_stream_close_read(in_fd)
            raise Error("--audio-ch must be 1 or 2")
        audio_fd = pal_stream_open_read(audio_in_path)
        if audio_fd < 0:
            pal_stream_close_read(in_fd)
            raise Error("Failed to open --audio-in stream: " + audio_in_path)
        audio_open = True
        var oenc = OpusEncoder(48000, audio_ch, abitrate_bps)
        var dops = oenc.dops_payload()
        var astsd = build_audio_stsd_entry("Opus", 48000, audio_ch, "dOps", dops)
        audio_track = Mp4EncodedTrack("soun", "Opus", 48000, 0, 0, astsd^)
        opus_enc = oenc^
        if audio_rate != 48000:
            var need = PolyphaseResampler.required_bytes(audio_ch)
            audio_rs_mem = List[UInt8](length=need, fill=0)
            var rs_arena = AudioArena(Int(audio_rs_mem.unsafe_ptr()), need)
            var rs = PolyphaseResampler()
            if rs.init_in_arena(rs_arena, audio_rate, 48000, audio_ch) != PHX_AUD_OK:
                raise Error("Failed to initialize PolyphaseResampler in record_cmd")
            audio_rs = rs
        audio_frames_per_vframe = (audio_rate * fps_den) // fps_num
        if audio_frames_per_vframe < 64:
            audio_frames_per_vframe = 64

    pal_install_signal_handlers()
    var t0 = pal_time_ns()

    # Single O(1) RAM raw staging buffer reused across every frame!
    var raw_frame = BufferRef(frame_bytes)
    var yuv_frame = VideoFrame(VideoFormat.yuv420p_bt709(), width, height)

    var use_gpu_ingest = False
    var gpu_stage: Optional[GpuBufferRef] = None
    if is_nvenc and (use_gpu or use_hw or probe_gpu_device().available):
        if probe_gpu_device().available:
            gpu_init_device(0)
            gpu_stage = GpuBufferRef(frame_bytes)
            use_gpu_ingest = True

    var eff_keyint = keyint if keyint > 0 else fps_num
    var nvenc: Optional[NvEncoder] = None
    var h264_enc: Optional[H264Encoder] = None
    var av1_enc: Optional[Av1Encoder] = None

    if is_nvenc:
        var cid = PHX_HW_CODEC_H264 if vc == "h264_nvenc" else PHX_HW_CODEC_HEVC
        var p = preset if (preset >= 1 and preset <= 7) else 4
        nvenc = NvEncoder(width, height, cid, fps_num, fps_den, bitrate_bps, eff_keyint, p)
    elif vc == "h264":
        h264_enc = H264Encoder(width, height, fps_num, fps_den, bitrate_bps, eff_keyint)
    elif vc == "av1":
        av1_enc = Av1Encoder(width, height, fps_num, fps_den, preset, crf, eff_keyint)
    else:
        pal_stream_close_read(in_fd)
        if audio_fd >= 0:
            pal_stream_close_read(audio_fd)
        raise Error("Unsupported --vcodec '" + vc + "' (expected: h264, av1, h264_nvenc, hevc_nvenc)")

    var vps = List[UInt8]()
    var sps = List[UInt8]()
    var pps = List[UInt8]()
    var out_payloads = List[BufferRef]()
    var out_lens = List[Int]()
    var out_keys = List[Bool]()
    var frames_in = 0
    var stopped_by_signal = False

    while True:
        if max_frames > 0 and frames_in >= max_frames:
            break
        if pal_signal_stop_requested() != 0:
            stopped_by_signal = True
            break
        var got = pal_stream_read_exact(in_fd, raw_frame.data_addr(), Int64(frame_bytes))
        if got == -2:
            stopped_by_signal = True
            break
        if got < Int64(frame_bytes):
            break  # Clean EOF (or truncated tail frame ignored cleanly)

        if is_nvenc:
            if use_gpu_ingest:
                gpu_stage.value().upload_from_addr(raw_frame.data_addr(), frame_bytes)
                if bpp == 0:
                    gpu_nv12_pack_pitch(
                        gpu_stage.value().device_ptr(),
                        nvenc.value().input_y_dev(),
                        nvenc.value().input_uv_dev(),
                        nvenc.value().input_pitch(),
                        width,
                        height,
                    )
                else:
                    gpu_packed_rgb_to_nv12(
                        gpu_stage.value().device_ptr(),
                        bpp,
                        is_bgr,
                        MATRIX_BT709,
                        RANGE_LIMITED,
                        nvenc.value().input_y_dev(),
                        nvenc.value().input_uv_dev(),
                        nvenc.value().input_pitch(),
                        width,
                        height,
                    )
                gpu_sync_stream()
                var popt = nvenc.value().encode_vram_input(Int64(frames_in))
                if popt:
                    var pkt = popt.take()
                    if vc == "h264_nvenc":
                        var conv = annexb_to_avcc(pkt.data_addr(), pkt.byte_len)
                        keep(pkt)
                        if len(conv.sps_nal) > 0 and len(sps) == 0:
                            sps = conv.sps_nal.copy()
                        if len(conv.pps_nal) > 0 and len(pps) == 0:
                            pps = conv.pps_nal.copy()
                        var sample = conv^.take_sample()
                        var buf = BufferRef(len(sample) if len(sample) > 0 else 1)
                        if len(sample) > 0:
                            copy_bytes(buf.data_addr(), Int(sample.unsafe_ptr()), len(sample))
                        keep(sample)
                        out_payloads.append(buf^)
                        out_lens.append(len(sample))
                        out_keys.append(pkt.is_keyframe())
                    else:
                        var conv = annexb_to_hvcc(pkt.data_addr(), pkt.byte_len)
                        keep(pkt)
                        if len(conv.vps_nal) > 0 and len(vps) == 0:
                            vps = conv.vps_nal.copy()
                        if len(conv.sps_nal) > 0 and len(sps) == 0:
                            sps = conv.sps_nal.copy()
                        if len(conv.pps_nal) > 0 and len(pps) == 0:
                            pps = conv.pps_nal.copy()
                        var sample = conv^.take_sample()
                        var buf = BufferRef(len(sample) if len(sample) > 0 else 1)
                        if len(sample) > 0:
                            copy_bytes(buf.data_addr(), Int(sample.unsafe_ptr()), len(sample))
                        keep(sample)
                        out_payloads.append(buf^)
                        out_lens.append(len(sample))
                        out_keys.append(pkt.is_keyframe())
            else:
                if bpp == 0:
                    nv12_to_yuv420p(raw_frame.data_addr(), width, height, yuv_frame)
                else:
                    packed_rgb_to_yuv420p(
                        raw_frame.data_addr(), width, height, bpp, is_bgr, yuv_frame,
                        MATRIX_BT709, RANGE_LIMITED, threads,
                    )
                var popt = nvenc.value().encode_host_frame(yuv_frame, Int64(frames_in))
                if popt:
                    var pkt = popt.take()
                    var conv = annexb_to_avcc(pkt.data_addr(), pkt.byte_len)
                    keep(pkt)
                    if len(conv.sps_nal) > 0 and len(sps) == 0:
                        sps = conv.sps_nal.copy()
                    if len(conv.pps_nal) > 0 and len(pps) == 0:
                        pps = conv.pps_nal.copy()
                    var sample = conv^.take_sample()
                    var buf = BufferRef(len(sample) if len(sample) > 0 else 1)
                    if len(sample) > 0:
                        copy_bytes(buf.data_addr(), Int(sample.unsafe_ptr()), len(sample))
                    keep(sample)
                    out_payloads.append(buf^)
                    out_lens.append(len(sample))
                    out_keys.append(pkt.is_keyframe())
        else:
            if bpp == 0:
                nv12_to_yuv420p(raw_frame.data_addr(), width, height, yuv_frame)
            else:
                packed_rgb_to_yuv420p(
                    raw_frame.data_addr(), width, height, bpp, is_bgr, yuv_frame,
                    MATRIX_BT709, RANGE_LIMITED, threads,
                )
            if vc == "h264":
                var popt = h264_enc.value().encode_frame(yuv_frame, Int64(frames_in))
                if popt:
                    var pkt = popt.take()
                    var conv = annexb_to_avcc(pkt.data_addr(), pkt.byte_len)
                    keep(pkt)
                    if len(conv.sps_nal) > 0 and len(sps) == 0:
                        sps = conv.sps_nal.copy()
                    if len(conv.pps_nal) > 0 and len(pps) == 0:
                        pps = conv.pps_nal.copy()
                    var sample = conv^.take_sample()
                    var buf = BufferRef(len(sample) if len(sample) > 0 else 1)
                    if len(sample) > 0:
                        copy_bytes(buf.data_addr(), Int(sample.unsafe_ptr()), len(sample))
                    keep(sample)
                    out_payloads.append(buf^)
                    out_lens.append(len(sample))
                    out_keys.append(pkt.is_keyframe())
            else:
                av1_enc.value().send_frame(yuv_frame, Int64(frames_in))
                while True:
                    var popt = av1_enc.value().receive_packet()
                    if not popt:
                        break
                    var pkt = popt.take()
                    out_payloads.append(pkt.payload.copy())
                    out_lens.append(pkt.byte_len)
                    out_keys.append(pkt.is_keyframe())

        frames_in += 1

        # Drain matching audio chunk synchronously per video frame so dual pipes never deadlock.
        if audio_open:
            audio_open = _drain_audio_to_opus(
                audio_fd, audio_is_s16, audio_rate, audio_ch,
                opus_enc.value(), audio_rs,
                audio_raw_buf, audio_f32_in, audio_f32_48k, opus_fifo,
                audio_track.value(), audio_pts, audio_frames_per_vframe,
            )

    pal_stream_close_read(in_fd)

    # Flush AV1 encoder tail packets
    if vc == "av1":
        av1_enc.value().flush()
        while True:
            var popt = av1_enc.value().receive_packet(draining=True)
            if not popt:
                break
            var pkt = popt.take()
            out_payloads.append(pkt.payload.copy())
            out_lens.append(pkt.byte_len)
            out_keys.append(pkt.is_keyframe())

    # Drain & flush trailing audio samples if audio stream still open
    if has_audio:
        if audio_open:
            _ = _drain_audio_to_opus(
                audio_fd, audio_is_s16, audio_rate, audio_ch,
                opus_enc.value(), audio_rs,
                audio_raw_buf, audio_f32_in, audio_f32_48k, opus_fifo,
                audio_track.value(), audio_pts, audio_frames_per_vframe,
            )
        _flush_opus_fifo(opus_enc.value(), opus_fifo, audio_ch, audio_track.value(), audio_pts)
        keep(audio_rs_mem)
        pal_stream_close_read(audio_fd)

    if len(out_payloads) == 0:
        raise Error("phoenix record received 0 complete video frames")

    # Build standards-compliant Faststart MP4 (moov before mdat)
    var out_tracks = List[Mp4EncodedTrack]()
    var ts = UInt32(fps_num)
    var step = Int32(fps_den)
    if vc == "av1":
        var seq_hdr = av1_enc.value().stream_header()
        var obu = parse_obu_packet(Int(seq_hdr.unsafe_ptr()), len(seq_hdr))
        var av1c = build_av1c_payload(obu.seq_header, Int(seq_hdr.unsafe_ptr()))
        keep(seq_hdr)
        var stsd = build_visual_stsd_entry("av01", width, height, "av1C", av1c)
        var vt = Mp4EncodedTrack("vide", "av01", ts, width, height, stsd^)
        for i in range(len(out_payloads)):
            var dts = Int64(i) * Int64(step)
            vt.append_sample(out_payloads[i].copy(), out_lens[i], dts, dts, step, out_keys[i])
        out_tracks.append(vt^)
    elif vc == "hevc_nvenc":
        var hvcc = build_hvcc_payload(vps, sps, pps)
        var stsd = build_visual_stsd_entry("hvc1", width, height, "hvcC", hvcc)
        var vt = Mp4EncodedTrack("vide", "hvc1", ts, width, height, stsd^)
        for i in range(len(out_payloads)):
            var dts = Int64(i) * Int64(step)
            vt.append_sample(out_payloads[i].copy(), out_lens[i], dts, dts, step, out_keys[i])
        out_tracks.append(vt^)
    else:
        var avcc = build_avcc_payload(sps, pps)
        var stsd = build_visual_stsd_entry("avc1", width, height, "avcC", avcc)
        var vt = Mp4EncodedTrack("vide", "avc1", ts, width, height, stsd^)
        for i in range(len(out_payloads)):
            var dts = Int64(i) * Int64(step)
            vt.append_sample(out_payloads[i].copy(), out_lens[i], dts, dts, step, out_keys[i])
        out_tracks.append(vt^)

    if audio_track and len(audio_track.value().samples) > 0:
        out_tracks.append(audio_track.take())

    var total_pkts = write_encoded_faststart_mp4(out_path, out_tracks)
    var dt_ms = Float64(pal_time_ns() - t0) / 1e6
    var fps_out = (Float64(frames_in) * 1000.0 / dt_ms) if dt_ms > 0.0 else 0.0
    var rss_mb = Float64(pal_peak_rss_kb()) / 1024.0
    var stop_reason = "signal" if stopped_by_signal else "eof"
    print(
        "DONE record | "
        + pix_fmt
        + "->"
        + vc
        + " mp4(faststart) tracks="
        + String(len(out_tracks))
        + " frames="
        + String(frames_in)
        + " packets="
        + String(total_pkts)
        + " "
        + String(width)
        + "x"
        + String(height)
        + " stop="
        + stop_reason
        + " gpu_ingest="
        + ("yes" if use_gpu_ingest else "no")
        + " time_ms="
        + String(dt_ms)
        + " fps="
        + String(fps_out)
        + " peak_rss_mb="
        + String(rss_mb)
    )
