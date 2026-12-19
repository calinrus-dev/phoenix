"""Decoupled multi-threaded async ring-buffer H.264 -> AV1 transcode pipeline (bounded backpressure)."""
from std.memory import OpaquePointer

from std.benchmark import keep
from phx_codec import (
    Av1Encoder,
    avcc_sample_to_annexb,
    extract_avcc_from_stsd,
)
from phx_core import (
    PHX_CODEC_OK,
    PHX_PAL_OK,
    PIX_YUV420P,
    VideoFormat,
    VideoFrame,
    align_up_64,
    copy_bytes,
    pal_alloc_aligned,
    pal_buf_alloc,
    pal_buf_data,
    pal_buf_release,
    pal_free_aligned,
    pal_h264dec_close,
    pal_h264dec_decode,
    pal_h264dec_flush,
    pal_h264dec_open,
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
from phx_dsp import FusedVideoPlan, execute_fused_yuv420_pipeline
from phx_graph import compile_video_pipeline, parse_pipe_expr
from phx_io import (
    Mp4Demuxer,
    Mp4EncodedTrack,
    build_av1c_payload,
    build_visual_stsd_entry,
    parse_obu_packet,
    write_encoded_faststart_mp4,
)


@fieldwise_init
struct _H264QueuedFrame(Copyable, Movable, TrivialRegisterPassable):
    var buf_handle: Int
    var u_off: Int
    var v_off: Int
    var y_stride: Int
    var uv_stride: Int
    var pts: Int64


@fieldwise_init
struct _AsyncH264WorkerCtx(Copyable, Movable, TrivialRegisterPassable):
    var queue: Int
    var file_data_addr: Int
    var offsets_addr: Int
    var sizes_addr: Int
    var pts_addr: Int
    var keys_addr: Int
    var num_samples: Int
    var max_frames: Int
    var nal_length_size: Int
    var params_addr: Int
    var params_len: Int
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


def _async_h264_decode_filter_worker(raw_ctx: OpaquePointer[MutUntrackedOrigin]) abi("C"):
    """Background C-ABI stage thread: OpenH264 decode + fused CPU AVX2 filter -> PhxRingQueue(8)."""
    var ctx_p = raw_ctx.unsafe_bitcast[_AsyncH264WorkerCtx]()
    var c = ctx_p[unsafe_offset=0]
    var dec = pal_h264dec_open(Int32(c.dec_threads))
    if dec == 0:
        ctx_p[unsafe_offset=0].error_code = 1
        pal_queue_close(c.queue)
        return

    var offs = Pointer[Int64, ImmAnyOrigin](unsafe_from_address=c.offsets_addr)
    var szs = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.sizes_addr)
    var ptss = Pointer[Int64, ImmAnyOrigin](unsafe_from_address=c.pts_addr)
    var keys = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=c.keys_addr)

    var param_sets = List[UInt8](length=c.params_len, fill=0)
    if c.params_len > 0:
        copy_bytes(Int(param_sets.unsafe_ptr()), c.params_addr, c.params_len)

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

    def _emit_decoded(pts_val: Int64) {imm, mut produced, mut reusable_out}:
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

        var desc_ptr = pal_alloc_aligned(48, 64)
        var dp = Pointer[_H264QueuedFrame, MutAnyOrigin](unsafe_from_address=desc_ptr)
        dp[unsafe_offset=0] = _H264QueuedFrame(h_buf, y_bytes, y_bytes + uv_bytes, out_ys, out_cs, pts_val)
        if pal_queue_push(c.queue, desc_ptr) != PHX_PAL_OK:
            pal_buf_release(h_buf)
            pal_free_aligned(desc_ptr)
            return
        produced += 1

    for si in range(c.num_samples):
        if c.max_frames > 0 and produced >= c.max_frames:
            break
        var s_addr = c.file_data_addr + Int(offs[unsafe_offset=si])
        var s_len = Int(szs[unsafe_offset=si])
        var s_pts = ptss[unsafe_offset=si]
        var s_key = keys[unsafe_offset=si] != 0
        try:
            var annexb = avcc_sample_to_annexb(
                s_addr, s_len, c.nal_length_size, param_sets, si == 0 or s_key
            )
            var rc = pal_h264dec_decode(
                dec, Int(annexb.unsafe_ptr()), UInt32(len(annexb)), s_pts, fslots
            )
            keep(annexb)
            if rc == PHX_CODEC_OK:
                if c.max_frames <= 0 or produced < c.max_frames:
                    _emit_decoded(p_i64[unsafe_offset=1])
        except:
            pass

    while c.max_frames <= 0 or produced < c.max_frames:
        var rc = pal_h264dec_flush(dec, fslots)
        if rc != PHX_CODEC_OK:
            break
        _emit_decoded(p_i64[unsafe_offset=1])

    keep(reusable_out)
    keep(param_sets)
    pal_free_aligned(fslots)
    pal_h264dec_close(dec)
    ctx_p[unsafe_offset=0].produced_count = produced
    pal_queue_close(c.queue)


def run_async_h264_mp4_to_av1(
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
    """Decoupled multi-threaded H.264 -> [fused CPU AVX2 filter] -> AV1 Faststart MP4 pipeline."""
    var sw = demux.tracks[v_idx].width
    var sh = demux.tracks[v_idx].height
    var ns = len(demux.tracks[v_idx].samples)
    if ns == 0:
        raise Error("Input H.264 MP4 has zero video samples")

    var ts = Int(demux.tracks[v_idx].timescale)
    var dur0 = Int(demux.tracks[v_idx].samples[0].duration)
    var fps_num = ts if (ts > 0 and dur0 > 0) else 30
    var fps_den = dur0 if (ts > 0 and dur0 > 0) else 1
    if fps_num > 10000 and fps_den > 0:
        var approx = (fps_num + fps_den // 2) // fps_den
        if approx >= 1 and approx <= 240:
            fps_num = approx
            fps_den = 1

    var avcc = extract_avcc_from_stsd(demux.tracks[v_idx].stsd_entry_bytes)
    var has_filter = pipe_expr.byte_length() > 0
    var out_w = sw
    var out_h = sh
    var out_matrix: Int32 = 2
    var out_range: Int32 = 0
    var plan_opt: Optional[FusedVideoPlan] = None
    if has_filter:
        var ops = parse_pipe_expr(pipe_expr)
        var comp = compile_video_pipeline(VideoFormat.yuv420p_bt709(), sw, sh, ops)
        if comp.output_format.pixel_format != PIX_YUV420P:
            raise Error("AV1 MP4 output requires YUV420p pipeline output")
        out_w = comp.output_w
        out_h = comp.output_h
        out_matrix = comp.output_format.color_matrix
        out_range = comp.output_format.color_range
        plan_opt = comp.plan.copy()

    var offs = List[Int64](length=ns, fill=0)
    var szs = List[Int32](length=ns, fill=0)
    var ptss = List[Int64](length=ns, fill=0)
    var keys = List[UInt8](length=ns, fill=0)
    for i in range(ns):
        var s = demux.tracks[v_idx].samples[i]
        offs[i] = s.file_offset
        szs[i] = Int32(s.byte_size)
        ptss[i] = s.pts
        keys[i] = UInt8(1) if s.is_keyframe else UInt8(0)

    # Bounded ring buffer (8 frames) keeps memory O(1) while letting OpenH264+Lanczos3 run ahead of SVT-AV1!
    var q = pal_queue_create(8)
    if q == 0:
        raise Error("Failed to allocate async H.264 stage queue")

    var plan_storage = List[FusedVideoPlan]()
    var plan_addr = 0
    if plan_opt:
        plan_storage.append(plan_opt.value().copy())
        plan_addr = Int(plan_storage.unsafe_ptr())

    var dec_threads = 4 if threads <= 0 else (1 if threads == 1 else 4)
    var flt_threads = 0 if threads <= 0 else threads
    var ctx = _AsyncH264WorkerCtx(
        q,
        demux.file.data_addr,
        Int(offs.unsafe_ptr()),
        Int(szs.unsafe_ptr()),
        Int(ptss.unsafe_ptr()),
        Int(keys.unsafe_ptr()),
        ns,
        max_frames,
        avcc.nal_length_size,
        Int(avcc.annexb_param_sets.unsafe_ptr()),
        len(avcc.annexb_param_sets),
        1 if has_filter else 0,
        plan_addr,
        out_w,
        out_h,
        out_matrix,
        out_range,
        flt_threads,
        dec_threads,
        0,
        0,
    )

    var th = pal_thread_spawn(_async_h264_decode_filter_worker, Int(Pointer(to=ctx)))
    if th == 0:
        pal_queue_destroy(q)
        raise Error("Failed to spawn async H.264 decode+filter stage thread")

    var eff_keyint = keyint if keyint > 0 else fps_num
    var enc = Av1Encoder(out_w, out_h, fps_num, fps_den, preset, crf, eff_keyint, threads)
    var out_pkts = List[Mp4EncodedTrack]()
    var seq_hdr = enc.stream_header()
    var obu = parse_obu_packet(Int(seq_hdr.unsafe_ptr()), len(seq_hdr))
    var av1c = build_av1c_payload(obu.seq_header, Int(seq_hdr.unsafe_ptr()))
    keep(seq_hdr)
    var stsd = build_visual_stsd_entry("av01", out_w, out_h, "av1C", av1c)
    var vt = Mp4EncodedTrack("vide", "av01", UInt32(fps_num), out_w, out_h, stsd^)

    var step = Int32(fps_den)
    var frames_fed = 0
    var pkts_out = 0
    while True:
        var item: Int = 0
        var pop_rc = pal_queue_pop(q, Int(Pointer(to=item)))
        if pop_rc != 1 or item == 0:
            break
        var desc = Pointer[_H264QueuedFrame, ImmAnyOrigin](unsafe_from_address=item)[unsafe_offset=0]
        pal_free_aligned(item)
        var base = pal_buf_data(desc.buf_handle)
        enc.send_raw_planes(
            base, desc.y_stride,
            base + desc.u_off, desc.uv_stride,
            base + desc.v_off, desc.uv_stride,
            Int64(frames_fed),
        )
        pal_buf_release(desc.buf_handle)
        frames_fed += 1
        while True:
            var popt = enc.receive_packet(draining=False)
            if not popt:
                break
            var pkt = popt.take()
            var dts = Int64(pkts_out) * Int64(step)
            vt.append_sample(pkt.payload.copy(), pkt.byte_len, dts, dts, step, pkt.is_keyframe())
            pkts_out += 1

    pal_thread_join(th)
    pal_queue_destroy(q)
    keep(ctx)
    keep(offs)
    keep(szs)
    keep(ptss)
    keep(keys)
    keep(plan_storage)
    keep(avcc)

    enc.flush()
    while True:
        var popt = enc.receive_packet(draining=True)
        if not popt:
            break
        var pkt = popt.take()
        var dts = Int64(pkts_out) * Int64(step)
        vt.append_sample(pkt.payload.copy(), pkt.byte_len, dts, dts, step, pkt.is_keyframe())
        pkts_out += 1

    out_pkts.append(vt^)

    var ac = String(acodec.strip()).lower()
    if ac.byte_length() == 0:
        ac = "copy"
    if ac == "copy":
        var a_idx = demux.find_audio_track()
        if a_idx >= 0:
            var a_cc = demux.tracks[a_idx].codec_fourcc
            var a_ts = demux.tracks[a_idx].timescale
            var a_stsd = demux.tracks[a_idx].stsd_entry_bytes.copy()
            var a_cnt = len(demux.tracks[a_idx].samples)
            var at = Mp4EncodedTrack("soun", a_cc, a_ts, 0, 0, a_stsd^)
            for si in range(a_cnt):
                var srec = demux.tracks[a_idx].samples[si]
                var pkt = demux.read_packet(a_idx, si)
                at.append_sample(pkt.payload.copy(), pkt.byte_len, srec.dts, srec.pts, srec.duration, srec.is_keyframe)
            out_pkts.append(at^)

    var total_pkts = write_encoded_faststart_mp4(out_path, out_pkts)
    var dt_ms = Float64(pal_time_ns() - t0) / 1e6
    var fps_eff = (Float64(frames_fed) * 1000.0 / dt_ms) if dt_ms > 0.0 else 0.0
    print(
        "DONE transcode | mp4->mp4(av1 faststart) tracks="
        + String(len(out_pkts))
        + " frames="
        + String(frames_fed)
        + " packets="
        + String(total_pkts)
        + " "
        + String(out_w)
        + "x"
        + String(out_h)
        + " async=yes gpu=no time_ms="
        + String(dt_ms)
        + " fps="
        + String(fps_eff)
        + " peak_rss_kb="
        + String(pal_peak_rss_kb())
    )
