"""Zero-copy VRAM hardware transcoding (NVDEC -> CUDA NV12 -> NVENC) and async multi-threaded stage pipeline."""
from std.memory import OpaquePointer

from std.benchmark import keep
from phx_codec import (
    Av1Encoder,
    NvDecoder,
    NvEncoder,
    annexb_to_avcc,
    annexb_to_hvcc,
    avcc_sample_to_annexb,
    build_avcc_payload,
    build_hvcc_payload,
    extract_avcc_from_stsd,
    extract_hvcc_from_stsd,
    parse_avcc_payload,
    parse_hvcc_payload,
)
from phx_core import (
    BufferRef,
    MATRIX_BT709,
    PHX_CODEC_OK,
    PHX_HW_CODEC_AV1,
    PHX_HW_CODEC_H264,
    PHX_HW_CODEC_HEVC,
    PHX_PAL_OK,
    PIX_YUV420P,
    RANGE_LIMITED,
    VideoFormat,
    VideoFrame,
    align_up_64,
    copy_bytes,
    pal_alloc_aligned,
    pal_av1dec_close,
    pal_av1dec_open,
    pal_av1dec_receive,
    pal_av1dec_send,
    pal_buf_alloc,
    pal_buf_data,
    pal_buf_release,
    pal_free_aligned,
    pal_peak_rss_kb,
    pal_queue_close,
    pal_queue_create,
    pal_queue_destroy,
    pal_queue_pop,
    pal_queue_push,
    pal_thread_join,
    pal_thread_spawn,
    pal_time_ns,
)
from phx_dsp import (
    AffineRgb3x4,
    FILTER_BILINEAR,
    FusedVideoPlan,
    GammaLut,
    execute_fused_yuv420_pipeline,
    execute_gpu_nv12_vram,
)
from phx_graph import (
    CompiledVideoPipeline,
    OP_TO_DEVICE,
    OP_TO_HOST,
    PipelineOp,
    compile_video_pipeline,
    parse_pipe_expr,
)
from phx_io import (
    MkvDemuxer,
    MkvMuxTrack,
    Mp4Demuxer,
    Mp4EncodedTrack,
    build_av1c_payload,
    build_visual_stsd_entry,
    parse_obu_packet,
    write_encoded_faststart_mp4,
    write_mkv_file,
)


def _wrap_ops_device(ref ops: List[PipelineOp]) -> List[PipelineOp]:
    for i in range(len(ops)):
        if ops[i].kind == OP_TO_DEVICE:
            return ops.copy()
    var out = List[PipelineOp](capacity=len(ops) + 2)
    out.append(PipelineOp(OP_TO_DEVICE, "to_device"))
    for i in range(len(ops)):
        out.append(ops[i].copy())
    out.append(PipelineOp(OP_TO_HOST, "to_host"))
    return out^


def _infer_fps_mp4(ref demux: Mp4Demuxer, ti: Int) -> Tuple[Int, Int]:
    var ts = Int(demux.tracks[ti].timescale)
    if ts <= 0 or len(demux.tracks[ti].samples) == 0:
        return (30, 1)
    var dur = Int(demux.tracks[ti].samples[0].duration)
    if dur <= 0:
        return (30, 1)
    var approx = (ts + dur // 2) // dur
    if approx >= 1 and approx <= 240:
        return (approx, 1)
    return (ts, dur)


def _infer_fps_mkv(ref demux: MkvDemuxer, ti: Int) -> Tuple[Int, Int]:
    var dd = demux.tracks[ti].default_duration_ns
    if dd > 0:
        var approx = Int((1_000_000_000 + dd // 2) // dd)
        if approx >= 1 and approx <= 240:
            return (approx, 1)
    if len(demux.tracks[ti].samples) >= 2:
        var dt = demux.tracks[ti].samples[1].pts_ms - demux.tracks[ti].samples[0].pts_ms
        if dt > 0:
            var approx = Int((1000 + dt // 2) // dt)
            if approx >= 1 and approx <= 240:
                return (approx, 1)
    return (30, 1)


def _codec_id_from_fourcc(cc: String) raises -> Int32:
    if cc == "avc1" or cc == "avc3" or cc == "V_MPEG4/ISO/AVC":
        return PHX_HW_CODEC_H264
    if cc == "hvc1" or cc == "hev1" or cc == "V_MPEGH/ISO/HEVC":
        return PHX_HW_CODEC_HEVC
    if cc == "av01" or cc == "V_AV1":
        return PHX_HW_CODEC_AV1
    raise Error("NVDEC unsupported input codec: " + cc + " (supported: H.264, HEVC, AV1)")


def run_hw_vram_transcode(
    in_path: String,
    in_kind: String,
    out_path: String,
    vcodec: String,
    acodec: String,
    pipe_expr: String,
    bitrate_bps: Int,
    keyint: Int,
    preset: Int,
    max_frames: Int,
) raises:
    """100% VRAM-resident zero-copy hardware transcode: NVDEC -> CUDA NV12 Filter -> NVENC."""
    var t0 = pal_time_ns()
    var enc_codec_id: Int32 = PHX_HW_CODEC_H264
    if vcodec == "hevc_nvenc":
        enc_codec_id = PHX_HW_CODEC_HEVC
    elif vcodec != "h264_nvenc":
        raise Error("Hardware transcode supports --vcodec h264_nvenc or hevc_nvenc")

    var is_mkv_out = out_path.endswith(".mkv") or out_path.endswith(".webm")
    if not (out_path.endswith(".mp4") or is_mkv_out):
        raise Error("Hardware NVENC transcode outputs .mp4 or .mkv")

    var has_filter = pipe_expr.byte_length() > 0
    var raw_ops = parse_pipe_expr(pipe_expr) if has_filter else List[PipelineOp]()
    var gpu_ops = _wrap_ops_device(raw_ops) if has_filter else List[PipelineOp]()

    var fps_num: Int
    var fps_den: Int
    var hw_in_codec: Int32
    var is_avcc_in = False
    var nal_len_sz = 4
    var annexb_params = List[UInt8]()

    # Collect raw input packet pointers (zero-copy over mmap!)
    var mp4_in: Optional[Mp4Demuxer] = None
    var mkv_in: Optional[MkvDemuxer] = None
    var v_idx: Int
    var num_samples: Int

    if in_kind == "mp4":
        var dm = Mp4Demuxer(in_path)
        v_idx = dm.find_video_track()
        if v_idx < 0:
            raise Error("Input MP4 has no video track: " + in_path)
        var fps = _infer_fps_mp4(dm, v_idx)
        fps_num = fps[0]
        fps_den = fps[1]
        var cc = dm.tracks[v_idx].codec_fourcc
        hw_in_codec = _codec_id_from_fourcc(cc)
        if hw_in_codec == PHX_HW_CODEC_H264:
            var cfg = extract_avcc_from_stsd(dm.tracks[v_idx].stsd_entry_bytes)
            is_avcc_in = True
            nal_len_sz = cfg.nal_length_size
            annexb_params = cfg.annexb_param_sets.copy()
        elif hw_in_codec == PHX_HW_CODEC_HEVC:
            var cfg = extract_hvcc_from_stsd(dm.tracks[v_idx].stsd_entry_bytes)
            is_avcc_in = True
            nal_len_sz = cfg.nal_length_size
            annexb_params = cfg.annexb_param_sets.copy()
        num_samples = len(dm.tracks[v_idx].samples)
        mp4_in = dm^
    elif in_kind == "mkv":
        var dm = MkvDemuxer(in_path)
        v_idx = dm.find_video_track()
        if v_idx < 0:
            raise Error("Input Matroska/WebM has no video track: " + in_path)
        var fps = _infer_fps_mkv(dm, v_idx)
        fps_num = fps[0]
        fps_den = fps[1]
        hw_in_codec = _codec_id_from_fourcc(dm.tracks[v_idx].codec_id)
        if hw_in_codec == PHX_HW_CODEC_H264 and len(dm.tracks[v_idx].codec_private) >= 7:
            var cfg = parse_avcc_payload(dm.tracks[v_idx].codec_private)
            is_avcc_in = True
            nal_len_sz = cfg.nal_length_size
            annexb_params = cfg.annexb_param_sets.copy()
        elif hw_in_codec == PHX_HW_CODEC_HEVC and len(dm.tracks[v_idx].codec_private) >= 23:
            var cfg = parse_hvcc_payload(dm.tracks[v_idx].codec_private)
            is_avcc_in = True
            nal_len_sz = cfg.nal_length_size
            annexb_params = cfg.annexb_param_sets.copy()
        num_samples = len(dm.tracks[v_idx].samples)
        mkv_in = dm^
    else:
        raise Error("Hardware NVDEC/NVENC transcode requires .mp4 or .mkv/.webm input")

    var nvdec = NvDecoder(hw_in_codec)
    var nvenc: Optional[NvEncoder] = None
    var vplan: Optional[FusedVideoPlan] = None
    var out_w = 0
    var out_h = 0
    var frames_done = 0

    var vps = List[UInt8]()
    var sps = List[UInt8]()
    var pps = List[UInt8]()
    var out_payloads = List[BufferRef]()
    var out_lens = List[Int]()
    var out_keys = List[Bool]()

    var step_ms = (1000 * fps_den) // (fps_num if fps_num > 0 else 30)

    def _drain_vram_frames() raises {imm, mut frames_done, mut nvdec, mut nvenc, mut out_w, mut out_h, mut vplan, mut vps, mut sps, mut pps, mut out_payloads, mut out_lens, mut out_keys}:
        while True:
            if max_frames > 0 and frames_done >= max_frames:
                return
            var sopt = nvdec.map_vram_frame()
            if not sopt:
                return
            var surf = sopt.value()
            if not nvenc:
                if has_filter:
                    var comp = compile_video_pipeline(
                        VideoFormat.yuv420p_bt709(), surf.width, surf.height, gpu_ops
                    )
                    if comp.output_format.pixel_format != PIX_YUV420P:
                        nvdec.unmap_vram_frame(surf)
                        raise Error("Hardware transcode filter must end in YUV420p")
                    out_w = comp.output_w
                    out_h = comp.output_h
                    vplan = comp.plan.copy()
                else:
                    out_w = surf.width
                    out_h = surf.height
                    vplan = FusedVideoPlan(
                        0, 0, surf.width, surf.height, out_w, out_h,
                        MATRIX_BT709, RANGE_LIMITED, MATRIX_BT709, RANGE_LIMITED,
                        PIX_YUV420P, FILTER_BILINEAR, AffineRgb3x4.identity(), GammaLut(1.0, 0.0, 1.0),
                    )
                var enc_preset = preset if (preset >= 1 and preset <= 7) else 4
                nvenc = NvEncoder(
                    out_w, out_h, enc_codec_id, fps_num, fps_den, bitrate_bps, keyint, enc_preset
                )

            # Zero-copy NV12 VRAM (NVDEC) -> CUDA Fused Filter -> NV12 VRAM (NVENC input)!
            execute_gpu_nv12_vram(
                vplan.value(),
                surf.width,
                surf.height,
                surf.y_dev_ptr,
                surf.uv_dev_ptr,
                surf.pitch,
                nvenc.value().input_y_dev(),
                nvenc.value().input_uv_dev(),
                nvenc.value().input_pitch(),
            )
            nvdec.unmap_vram_frame(surf)

            var popt = nvenc.value().encode_vram_input(Int64(frames_done))
            if popt:
                var pkt = popt.take()
                if enc_codec_id == PHX_HW_CODEC_H264:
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
            frames_done += 1

    # Stream compressed packets straight to NVDEC ASIC
    for si in range(num_samples):
        if max_frames > 0 and frames_done >= max_frames:
            break
        var s_addr: Int
        var s_len: Int
        var s_pts: Int64
        var s_key: Bool
        if in_kind == "mp4":
            s_addr = mp4_in.value().sample_data_addr(v_idx, si)
            var sr = mp4_in.value().tracks[v_idx].samples[si]
            s_len = Int(sr.byte_size)
            s_pts = sr.pts
            s_key = sr.is_keyframe
        else:
            s_addr = mkv_in.value().sample_data_addr(v_idx, si)
            var sr = mkv_in.value().tracks[v_idx].samples[si]
            s_len = Int(sr.byte_size)
            s_pts = sr.pts_ms
            s_key = sr.is_keyframe

        if is_avcc_in:
            var annexb = avcc_sample_to_annexb(
                s_addr, s_len, nal_len_sz, annexb_params, si == 0 or s_key
            )
            nvdec.send_packet(Int(annexb.unsafe_ptr()), len(annexb), s_pts, eos=False)
            keep(annexb)
        else:
            nvdec.send_packet(s_addr, s_len, s_pts, eos=False)
        _drain_vram_frames()

    nvdec.send_packet(0, 0, 0, eos=True)
    _drain_vram_frames()

    if len(out_payloads) == 0:
        raise Error("Hardware NVDEC/NVENC transcode produced zero packets")

    if is_mkv_out:
        var mkv_tracks = List[MkvMuxTrack]()
        var cpriv = (
            build_avcc_payload(sps, pps)
            if enc_codec_id == PHX_HW_CODEC_H264
            else build_hvcc_payload(vps, sps, pps)
        )
        var cid = String("V_MPEG4/ISO/AVC") if enc_codec_id == PHX_HW_CODEC_H264 else String("V_MPEGH/ISO/HEVC")
        var mt = MkvMuxTrack(1, 1, cid, cpriv^, out_w, out_h)
        for i in range(len(out_payloads)):
            mt.append_frame(out_payloads[i].copy(), out_lens[i], Int64(i * step_ms), out_keys[i])
        mkv_tracks.append(mt^)
        var written = write_mkv_file(out_path, mkv_tracks, is_webm=False)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        var fps = (Float64(frames_done) * 1000.0 / dt_ms) if dt_ms > 0.0 else 0.0
        print(
            "DONE transcode | hw-vram("
            + vcodec
            + ")->mkv frames="
            + String(frames_done)
            + " packets="
            + String(written)
            + " "
            + String(out_w)
            + "x"
            + String(out_h)
            + " time_ms="
            + String(dt_ms)
            + " fps="
            + String(fps)
        )
        return

    # Faststart MP4 output with optional lossless audio copy!
    var out_tracks = List[Mp4EncodedTrack]()
    var fourcc = String("avc1") if enc_codec_id == PHX_HW_CODEC_H264 else String("hvc1")
    var stsd: List[UInt8]
    if enc_codec_id == PHX_HW_CODEC_H264:
        var avcc = build_avcc_payload(sps, pps)
        stsd = build_visual_stsd_entry("avc1", out_w, out_h, "avcC", avcc)
    else:
        var hvcc = build_hvcc_payload(vps, sps, pps)
        stsd = build_visual_stsd_entry("hvc1", out_w, out_h, "hvcC", hvcc)
    var ts = UInt32(fps_num if fps_num > 0 else 30)
    var step = Int32(fps_den if fps_den > 0 else 1)
    var vt = Mp4EncodedTrack("vide", fourcc, ts, out_w, out_h, stsd^)
    for i in range(len(out_payloads)):
        var dts = Int64(i) * Int64(step)
        vt.append_sample(out_payloads[i].copy(), out_lens[i], dts, dts, step, out_keys[i])
    out_tracks.append(vt^)

    var ac = String(acodec.strip()).lower()
    if ac.byte_length() == 0:
        ac = "copy"
    if ac == "copy" and in_kind == "mp4":
        var a_idx = mp4_in.value().find_audio_track()
        if a_idx >= 0:
            var a_cc = mp4_in.value().tracks[a_idx].codec_fourcc
            var a_ts = mp4_in.value().tracks[a_idx].timescale
            var a_stsd = mp4_in.value().tracks[a_idx].stsd_entry_bytes.copy()
            var a_count = len(mp4_in.value().tracks[a_idx].samples)
            var at = Mp4EncodedTrack("soun", a_cc, a_ts, 0, 0, a_stsd^)
            for si in range(a_count):
                var srec = mp4_in.value().tracks[a_idx].samples[si]
                var pkt = mp4_in.value().read_packet(a_idx, si)
                at.append_sample(pkt.payload.copy(), pkt.byte_len, srec.dts, srec.pts, srec.duration, srec.is_keyframe)
            out_tracks.append(at^)

    var total_pkts = write_encoded_faststart_mp4(out_path, out_tracks)
    var dt_ms = Float64(pal_time_ns() - t0) / 1e6
    var fps = (Float64(frames_done) * 1000.0 / dt_ms) if dt_ms > 0.0 else 0.0
    print(
        "DONE transcode | hw-vram("
        + vcodec
        + ")->mp4(faststart) tracks="
        + String(len(out_tracks))
        + " frames="
        + String(frames_done)
        + " packets="
        + String(total_pkts)
        + " "
        + String(out_w)
        + "x"
        + String(out_h)
        + " zero_copy_vram=yes time_ms="
        + String(dt_ms)
        + " fps="
        + String(fps)
        + " peak_rss_kb="
        + String(pal_peak_rss_kb())
    )


# ==================== Async Multi-Threaded Software AV1 Stage Worker ====================


@fieldwise_init
struct _QueuedFrameDesc(Copyable, Movable, TrivialRegisterPassable):
    """Compact heap-allocated descriptor passed across C11 PhxRingQueue (zero Mojo aliasing)."""

    var buf_handle: Int
    var u_off: Int
    var v_off: Int
    var y_stride: Int
    var uv_stride: Int
    var pts: Int64


@fieldwise_init
struct _AsyncAv1WorkerCtx(Copyable, Movable, TrivialRegisterPassable):
    var queue: Int
    var file_data_addr: Int
    var offsets_addr: Int
    var sizes_addr: Int
    var pts_addr: Int
    var num_samples: Int
    var max_frames: Int
    var has_filter: Int
    var plan_addr: Int
    var out_w: Int
    var out_h: Int
    var out_matrix: Int32
    var out_range: Int32
    var filter_threads: Int
    var dec_threads: Int
    var produced_count: Int
    var error_code: Int


def _async_av1_decode_filter_worker(raw_ctx: OpaquePointer[MutUntrackedOrigin]) abi("C"):
    """Background C-ABI stage thread: decodes AV1 via dav1d + applies fused CPU filter concurrently with SVT-AV1."""
    var ctx_p = raw_ctx.unsafe_bitcast[_AsyncAv1WorkerCtx]()
    var c = ctx_p[unsafe_offset=0]
    var dec = pal_av1dec_open(Int32(c.dec_threads))
    if dec == 0:
        ctx_p[unsafe_offset=0].error_code = 1
        pal_queue_close(c.queue)
        return

    var offs = Pointer[Int64, ImmAnyOrigin](unsafe_from_address=c.offsets_addr)
    var szs = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.sizes_addr)
    var ptss = Pointer[Int64, ImmAnyOrigin](unsafe_from_address=c.pts_addr)
    var fslots = pal_alloc_aligned(72, 64)
    var p_i64 = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=fslots)
    var p_i32 = Pointer[Int32, ImmUntrackedOrigin](unsafe_from_address=fslots)
    var produced = 0

    var out_ys = align_up_64(c.out_w)
    var out_cw = c.out_w // 2
    var out_ch = c.out_h // 2
    var out_cs = align_up_64(out_cw)
    var y_bytes = out_ys * c.out_h
    var uv_bytes = out_cs * out_ch
    var total_bytes = y_bytes + 2 * uv_bytes

    var dst_fmt = VideoFormat.yuv420p_bt709(c.out_range)
    dst_fmt.color_matrix = c.out_matrix
    var reusable_out = Optional[VideoFrame](None)
    if c.has_filter != 0:
        try:
            reusable_out = VideoFrame(dst_fmt, c.out_w, c.out_h)
        except:
            pass

    def _emit_one(pts_val: Int64) {imm, mut produced, mut reusable_out}:
        var y_stride = Int(p_i32[unsafe_offset=8])
        var u_stride = Int(p_i32[unsafe_offset=9])
        var y_addr = Int(p_i64[unsafe_offset=6])
        var u_addr = Int(p_i64[unsafe_offset=7])
        var v_addr = Int(p_i64[unsafe_offset=8])

        var h_buf = pal_buf_alloc(total_bytes, 64, False)
        if h_buf == 0:
            return
        var dst_base = pal_buf_data(h_buf)
        if c.has_filter != 0 and reusable_out:
            try:
                var plan_p = Pointer[FusedVideoPlan, MutAnyOrigin](unsafe_from_address=c.plan_addr)
                execute_fused_yuv420_pipeline(
                    y_addr, y_stride, u_addr, v_addr, u_stride,
                    reusable_out.value(), plan_p[unsafe_offset=0], c.filter_threads,
                )
                copy_bytes(dst_base, reusable_out.value().storage.data_addr(), total_bytes)
            except:
                pal_buf_release(h_buf)
                return
        else:
            for r in range(c.out_h):
                copy_bytes(dst_base + r * out_ys, y_addr + r * y_stride, c.out_w)
            for r in range(out_ch):
                copy_bytes(dst_base + y_bytes + r * out_cs, u_addr + r * u_stride, out_cw)
                copy_bytes(dst_base + y_bytes + uv_bytes + r * out_cs, v_addr + r * u_stride, out_cw)

        var desc_addr = pal_alloc_aligned(48, 64)
        var dp = Pointer[_QueuedFrameDesc, MutAnyOrigin](unsafe_from_address=desc_addr)
        dp[unsafe_offset=0] = _QueuedFrameDesc(h_buf, y_bytes, y_bytes + uv_bytes, out_ys, out_cs, pts_val)
        if pal_queue_push(c.queue, desc_addr) != PHX_PAL_OK:
            pal_buf_release(h_buf)
            pal_free_aligned(desc_addr)
        else:
            produced += 1

    for si in range(c.num_samples):
        if c.max_frames > 0 and produced >= c.max_frames:
            break
        var addr = c.file_data_addr + Int(offs[unsafe_offset=si])
        var sz = UInt32(szs[unsafe_offset=si])
        var pts = ptss[unsafe_offset=si]
        while True:
            var rc = pal_av1dec_send(dec, addr, sz, pts)
            while pal_av1dec_receive(dec, fslots) == PHX_CODEC_OK:
                if c.max_frames <= 0 or produced < c.max_frames:
                    _emit_one(Int64(produced))
            if rc == PHX_CODEC_OK or rc != 1:
                break
    while pal_av1dec_receive(dec, fslots) == PHX_CODEC_OK:
        if c.max_frames <= 0 or produced < c.max_frames:
            _emit_one(Int64(produced))

    keep(reusable_out)
    pal_free_aligned(fslots)
    pal_av1dec_close(dec)
    ctx_p[unsafe_offset=0].produced_count = produced
    pal_queue_close(c.queue)


def run_async_av1_mp4_to_mp4(
    ref demux: Mp4Demuxer,
    v_idx: Int,
    out_path: String,
    acodec: String,
    pipe_expr: String,
    preset: Int,
    crf: Int,
    keyint: Int,
    threads: Int,
    max_frames: Int,
    t0: UInt64,
) raises:
    """Decoupled multi-threaded AV1->AV1 transcode: [dav1d + AVX2 Filter Thread] -> PhxQueue(6) -> [SVT-AV1]."""
    var src_w = demux.tracks[v_idx].width
    var src_h = demux.tracks[v_idx].height
    var fps = _infer_fps_mp4(demux, v_idx)
    var has_filter = pipe_expr.byte_length() > 0

    var out_w = src_w
    var out_h = src_h
    var out_fmt = VideoFormat.yuv420p_bt709()
    var plan = FusedVideoPlan(
        0, 0, src_w, src_h, src_w, src_h,
        MATRIX_BT709, RANGE_LIMITED, MATRIX_BT709, RANGE_LIMITED,
        PIX_YUV420P, FILTER_BILINEAR, AffineRgb3x4.identity(), GammaLut(1.0, 0.0, 1.0),
    )
    if has_filter:
        var ops = parse_pipe_expr(pipe_expr)
        var comp = compile_video_pipeline(VideoFormat.yuv420p_bt709(), src_w, src_h, ops)
        if comp.output_format.pixel_format != PIX_YUV420P:
            raise Error("Transcode filter must end in YUV420p")
        out_w = comp.output_w
        out_h = comp.output_h
        out_fmt = comp.output_format
        plan = comp.plan.copy()

    var ns = len(demux.tracks[v_idx].samples)
    var offs = List[Int64](length=ns, fill=0)
    var szs = List[Int32](length=ns, fill=0)
    var ptss = List[Int64](length=ns, fill=0)
    for i in range(ns):
        offs[i] = demux.tracks[v_idx].samples[i].file_offset
        szs[i] = demux.tracks[v_idx].samples[i].byte_size
        ptss[i] = demux.tracks[v_idx].samples[i].pts

    var q = pal_queue_create(16)
    var f_threads = threads if threads > 0 else 0
    var d_threads = threads if threads > 0 else 4
    var wctx = _AsyncAv1WorkerCtx(
        q,
        demux.file.data_addr,
        Int(offs.unsafe_ptr()),
        Int(szs.unsafe_ptr()),
        Int(ptss.unsafe_ptr()),
        ns,
        max_frames,
        1 if has_filter else 0,
        Int(Pointer(to=plan)),
        out_w,
        out_h,
        out_fmt.color_matrix,
        out_fmt.color_range,
        f_threads,
        d_threads,
        0,
        0,
    )

    # Spawn concurrent decode+filter thread BEFORE Av1Encoder init so dav1d+Lanczos3 pre-fills
    # the ring buffer in parallel during SVT-AV1's startup!
    var thr = pal_thread_spawn(_async_av1_decode_filter_worker, Int(Pointer(to=wctx)))

    var enc = Av1Encoder(
        out_w, out_h, fps[0], fps[1], preset, crf, keyint, threads,
        out_fmt.color_matrix, out_fmt.color_range,
    )
    var hdr = enc.stream_header()
    var av1c = List[UInt8]()
    try:
        var sum = parse_obu_packet(Int(hdr.unsafe_ptr()), len(hdr))
        if sum.seq_header.valid:
            av1c = build_av1c_payload(sum.seq_header, Int(hdr.unsafe_ptr()))
        keep(hdr)
    except:
        keep(hdr)
    if len(av1c) == 0:
        av1c = List[UInt8](length=4, fill=0)
        av1c[0] = 0x81
        av1c[1] = 0x08
        av1c[2] = 0x0C
        av1c[3] = 0x00
    var stsd = build_visual_stsd_entry("av01", out_w, out_h, "av1C", av1c)
    var ts = UInt32(fps[0] if fps[0] > 0 else 30)
    var step = Int32(fps[1] if fps[1] > 0 else 1)
    var vt = Mp4EncodedTrack("vide", "av01", ts, out_w, out_h, stsd^)

    var popped_ptr: Int = 0
    var frames_fed = 0
    var pkts_out = 0

    while pal_queue_pop(q, Int(Pointer(to=popped_ptr))) == 1:
        var dp = Pointer[_QueuedFrameDesc, ImmAnyOrigin](unsafe_from_address=popped_ptr)
        var d = dp[unsafe_offset=0]
        pal_free_aligned(popped_ptr)
        var base = pal_buf_data(d.buf_handle)
        enc.send_raw_planes(
            base, d.y_stride, base + d.u_off, d.uv_stride, base + d.v_off, d.uv_stride, d.pts
        )
        pal_buf_release(d.buf_handle)
        frames_fed += 1
        while True:
            var opt = enc.receive_packet(draining=False)
            if not opt:
                break
            var pkt = opt.take()
            var dts = Int64(pkts_out) * Int64(step)
            vt.append_sample(pkt.payload.copy(), pkt.byte_len, dts, dts, step, pkt.is_keyframe())
            pkts_out += 1

    pal_thread_join(thr)
    pal_queue_destroy(q)
    keep(offs)
    keep(szs)
    keep(ptss)
    keep(plan)
    keep(demux)

    enc.flush()
    while True:
        var opt = enc.receive_packet(draining=True)
        if not opt:
            break
        var pkt = opt.take()
        var dts = Int64(pkts_out) * Int64(step)
        vt.append_sample(pkt.payload.copy(), pkt.byte_len, dts, dts, step, pkt.is_keyframe())
        pkts_out += 1

    var out_tracks = List[Mp4EncodedTrack]()
    out_tracks.append(vt^)
    var ac = String(acodec.strip()).lower()
    if ac.byte_length() == 0:
        ac = "copy"
    if ac == "copy":
        var a_idx = demux.find_audio_track()
        if a_idx >= 0:
            var at = Mp4EncodedTrack(
                "soun",
                demux.tracks[a_idx].codec_fourcc,
                demux.tracks[a_idx].timescale,
                0,
                0,
                demux.tracks[a_idx].stsd_entry_bytes.copy(),
            )
            for si in range(len(demux.tracks[a_idx].samples)):
                var srec = demux.tracks[a_idx].samples[si]
                var pkt = demux.read_packet(a_idx, si)
                at.append_sample(pkt.payload.copy(), pkt.byte_len, srec.dts, srec.pts, srec.duration, srec.is_keyframe)
            out_tracks.append(at^)

    var total_pkts = write_encoded_faststart_mp4(out_path, out_tracks)
    var dt_ms = Float64(pal_time_ns() - t0) / 1e6
    var fps_out = (Float64(frames_fed) * 1000.0 / dt_ms) if dt_ms > 0.0 else 0.0
    print(
        "DONE transcode | async-mp4->mp4(av1 faststart) tracks="
        + String(len(out_tracks))
        + " frames="
        + String(frames_fed)
        + " packets="
        + String(total_pkts)
        + " "
        + String(out_w)
        + "x"
        + String(out_h)
        + " gpu=no time_ms="
        + String(dt_ms)
        + " fps="
        + String(fps_out)
        + " peak_rss_kb="
        + String(pal_peak_rss_kb())
    )
