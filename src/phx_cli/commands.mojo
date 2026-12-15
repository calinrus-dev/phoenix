"""Phoenix CLI subcommands: probe, run (inline pipe & .phx DAG), and graph."""

from std.benchmark import keep
from phx_core import (
    AudioFormat,
    AudioFrame,
    BufferedWriter,
    DOMAIN_HOST_LINEAR,
    MappedFile,
    PIX_RGB24,
    PIX_RGBA,
    PIX_YUV420P,
    Rational64,
    SAMPLE_F32_INTERLEAVED,
    VideoFormat,
    VideoFrame,
    chroma_location_name,
    color_range_name,
    copy_bytes,
    pal_peak_rss_kb,
    pal_time_ns,
    sample_format_name,
)
from phx_dsp import (
    AudioMetrics,
    GpuPipelineRunner,
    execute_fused_audio_f32,
    execute_fused_yuv420_pipeline,
    yuv420p_to_rgb24_fast,
)
from phx_graph import (
    OP_TO_DEVICE,
    OP_TO_HOST,
    OutputBranch,
    PipelineOp,
    compile_audio_pipeline,
    compile_video_pipeline,
    parse_phx_script,
    parse_pipe_expr,
)
from phx_io import (
    WavReader,
    Y4mReader,
    Y4mWriter,
    parse_ivf_header,
    parse_wav_header,
    parse_y4m_header,
    probe_mp4_buffer,
    rd_fourcc,
    write_wav_file,
)
from phx_cli.container_cmds import cmd_probe_extra


def _starts_with_ascii(ptr: Pointer[UInt8, ImmutAnyOrigin], size: Int, lit: String) -> Bool:
    var b = lit.as_bytes()
    if size < len(b):
        return False
    for i in range(len(b)):
        if ptr[unsafe_offset=i] != b[i]:
            return False
    return True


def _detect_container(ptr: Pointer[UInt8, ImmutAnyOrigin], size: Int) -> String:
    if _starts_with_ascii(ptr, size, "YUV4MPEG2 "):
        return "y4m"
    if size >= 4 and ptr[unsafe_offset=0] == 0x1A and ptr[unsafe_offset=1] == 0x45 and ptr[unsafe_offset=2] == 0xDF and ptr[unsafe_offset=3] == 0xA3:
        return "mkv"
    if _starts_with_ascii(ptr, size, "fLaC"):
        return "flac"
    if size >= 12 and rd_fourcc(ptr, 0) == "RIFF" and rd_fourcc(ptr, 8) == "WAVE":
        return "wav"
    if size >= 32 and rd_fourcc(ptr, 0) == "DKIF":
        return "ivf"
    if size >= 12:
        var b4 = rd_fourcc(ptr, 4)
        if b4 == "ftyp" or b4 == "moov" or b4 == "mdat" or b4 == "free" or b4 == "wide":
            return "mp4"
    return "unknown"


def cmd_probe(path: String, as_json: Bool, show_boxes: Bool) raises:
    var f = MappedFile(path)
    var kind = _detect_container(f.ptr(), f.size)

    if kind == "y4m":
        var info = parse_y4m_header(f.data_addr, f.size)
        keep(f)
        if as_json:
            print(
                '{"container":"y4m","width":'
                + String(info.width)
                + ',"height":'
                + String(info.height)
                + ',"fps":"'
                + info.fps.to_string()
                + '","frames":'
                + String(info.frame_count)
                + ',"range":"'
                + color_range_name(info.color_range)
                + '","chroma":"'
                + chroma_location_name(info.chroma_location)
                + '","bytes":'
                + String(f.size)
                + "}"
            )
        else:
            print("Container:  YUV4MPEG2 (.y4m)")
            print("Resolution: " + String(info.width) + "x" + String(info.height) + " (yuv420p)")
            print("Frame Rate: " + info.fps.to_string() + " fps (" + String(info.frame_count) + " frames)")
            print(
                "Color:      range="
                + color_range_name(info.color_range)
                + " chroma="
                + chroma_location_name(info.chroma_location)
            )
            print("File Size:  " + String(f.size) + " bytes")
        return

    if kind == "wav":
        var info = parse_wav_header(f.data_addr, f.size)
        keep(f)
        var dur = Float64(info.num_frames) / Float64(info.sample_rate)
        if as_json:
            print(
                '{"container":"wav","sample_rate":'
                + String(info.sample_rate)
                + ',"channels":'
                + String(info.channels)
                + ',"format":"'
                + sample_format_name(info.sample_format)
                + '","frames":'
                + String(info.num_frames)
                + ',"duration_s":'
                + String(dur)
                + ',"bytes":'
                + String(f.size)
                + "}"
            )
        else:
            print("Container:   RIFF/WAVE (.wav)")
            print(
                "Audio:       "
                + sample_format_name(info.sample_format)
                + ", "
                + String(info.sample_rate)
                + " Hz, "
                + String(info.channels)
                + " ch"
            )
            print("Duration:    " + String(dur) + " s (" + String(info.num_frames) + " frames)")
            print("File Size:   " + String(f.size) + " bytes")
        return

    if kind == "ivf":
        var info = parse_ivf_header(f.data_addr, f.size)
        keep(f)
        if as_json:
            print(
                '{"container":"ivf","codec":"'
                + info.fourcc
                + '","width":'
                + String(info.width)
                + ',"height":'
                + String(info.height)
                + ',"timebase":"'
                + info.timebase.to_string()
                + '","frames":'
                + String(info.frame_count)
                + ',"bytes":'
                + String(f.size)
                + "}"
            )
        else:
            print("Container:  IVF (" + info.fourcc + ")")
            print("Resolution: " + String(info.width) + "x" + String(info.height))
            print("Timebase:   " + info.timebase.to_string() + " (" + String(info.frame_count) + " frames)")
            print("File Size:  " + String(f.size) + " bytes")
        return

    if kind == "mp4":
        var res = probe_mp4_buffer(f.data_addr, f.size)
        keep(f)
        if as_json:
            var trk_json = String("[")
            for i in range(len(res.tracks)):
                if i > 0:
                    trk_json += ","
                var t = res.tracks[i].copy()
                trk_json += (
                    '{"id":'
                    + String(t.track_id)
                    + ',"handler":"'
                    + t.handler
                    + '","codec":"'
                    + t.codec_fourcc
                    + '","width":'
                    + String(t.width)
                    + ',"height":'
                    + String(t.height)
                    + ',"timescale":'
                    + String(t.timescale)
                    + ',"samples":'
                    + String(t.sample_count)
                    + ',"keyframes":'
                    + String(t.keyframe_count)
                    + "}"
                )
            trk_json += "]"
            print(
                '{"container":"mp4","major_brand":"'
                + res.major_brand
                + '","duration_s":'
                + String(res.duration_seconds())
                + ',"fragmented":'
                + ("true" if res.is_fragmented else "false")
                + ',"box_count":'
                + String(len(res.boxes))
                + ',"tracks":'
                + trk_json
                + "}"
            )
        else:
            print("Container:  ISOBMFF/MP4 (brand=" + res.major_brand + ")")
            print(
                "Duration:   "
                + String(res.duration_seconds())
                + " s (timescale="
                + String(res.movie_timescale)
                + ", fragmented="
                + ("yes" if res.is_fragmented else "no")
                + ")"
            )
            print("Tracks:     " + String(len(res.tracks)))
            for i in range(len(res.tracks)):
                var t = res.tracks[i].copy()
                print(
                    "  #"
                    + String(t.track_id)
                    + " ["
                    + t.handler
                    + "] codec="
                    + t.codec_fourcc
                    + " "
                    + String(t.width)
                    + "x"
                    + String(t.height)
                    + " samples="
                    + String(t.sample_count)
                    + " keyframes="
                    + String(t.keyframe_count)
                    + " edit_list="
                    + ("yes" if t.has_edit_list else "no")
                )
            if show_boxes:
                print("Boxes (" + String(len(res.boxes)) + "):")
                for i in range(len(res.boxes)):
                    var b = res.boxes[i].copy()
                    var indent = String("")
                    for _ in range(b.depth):
                        indent += "  "
                    print(
                        indent
                        + b.kind
                        + " @ "
                        + String(b.offset)
                        + " ("
                        + String(b.size)
                        + " B)"
                    )
        return

    if kind == "mkv" or kind == "flac":
        var fsz = f.size
        keep(f)
        cmd_probe_extra(path, kind, as_json, fsz)
        return

    raise Error("Unrecognized media container format: " + path)


def _run_video_branch(
    in_path: String,
    out_path: String,
    ref ops: List[PipelineOp],
    explain: Bool,
    dry_run: Bool,
    threads: Int,
) raises:
    var reader = Y4mReader(in_path)
    var compiled = compile_video_pipeline(
        reader.info.video_format(), reader.info.width, reader.info.height, ops
    )
    if explain or dry_run:
        print(compiled.format_explain())
    if dry_run:
        return

    var t0 = pal_time_ns()
    var out_frame = VideoFrame(
        compiled.output_format, compiled.output_w, compiled.output_h, 0
    )
    var write_y4m = compiled.output_format.pixel_format == PIX_YUV420P and out_path.byte_length() > 0
    var write_raw = (
        compiled.output_format.pixel_format == PIX_RGB24
        or compiled.output_format.pixel_format == PIX_RGBA
    ) and out_path.byte_length() > 0

    var frames_done: Int = 0
    if compiled.uses_gpu:
        var runner = GpuPipelineRunner(
            reader.info.video_format(),
            reader.info.width,
            reader.info.height,
            compiled.output_format,
            compiled.output_w,
            compiled.output_h,
        )
        var stage_in = VideoFrame(
            reader.info.video_format(), reader.info.width, reader.info.height, 0
        )
        var sw = reader.info.width
        var sh = reader.info.height
        var cw = sw // 2
        var ch_uv = sh // 2
        if write_y4m:
            var writer = Y4mWriter(
                out_path,
                compiled.output_w,
                compiled.output_h,
                reader.info.fps,
                compiled.output_format.color_range,
                compiled.output_format.chroma_location,
            )
            while True:
                var opt = reader.next_frame_view()
                if not opt:
                    break
                var v = opt.value()
                for r in range(sh):
                    copy_bytes(stage_in.plane_addr(0) + r * stage_in.p0.stride, v.y_addr + r * v.y_stride, sw)
                for r in range(ch_uv):
                    copy_bytes(stage_in.plane_addr(1) + r * stage_in.p1.stride, v.u_addr + r * v.uv_stride, cw)
                    copy_bytes(stage_in.plane_addr(2) + r * stage_in.p2.stride, v.v_addr + r * v.uv_stride, cw)
                runner.process_frame(compiled.plan, stage_in, out_frame)
                writer.write_frame(out_frame)
                frames_done += 1
            writer.close()
        elif write_raw:
            var writer = BufferedWriter(out_path)
            var ch = 4 if compiled.output_format.pixel_format == PIX_RGBA else 3
            var row_bytes = compiled.output_w * ch
            while True:
                var opt = reader.next_frame_view()
                if not opt:
                    break
                var v = opt.value()
                for r in range(sh):
                    copy_bytes(stage_in.plane_addr(0) + r * stage_in.p0.stride, v.y_addr + r * v.y_stride, sw)
                for r in range(ch_uv):
                    copy_bytes(stage_in.plane_addr(1) + r * stage_in.p1.stride, v.u_addr + r * v.uv_stride, cw)
                    copy_bytes(stage_in.plane_addr(2) + r * stage_in.p2.stride, v.v_addr + r * v.uv_stride, cw)
                runner.process_frame(compiled.plan, stage_in, out_frame)
                var base_addr = out_frame.plane_addr(0)
                if out_frame.p0.stride == row_bytes:
                    writer.write_raw(base_addr, row_bytes * compiled.output_h)
                else:
                    for row in range(compiled.output_h):
                        writer.write_raw(base_addr + row * out_frame.p0.stride, row_bytes)
                keep(out_frame)
                frames_done += 1
            writer.close()
        else:
            while True:
                var opt = reader.next_frame_view()
                if not opt:
                    break
                var v = opt.value()
                for r in range(sh):
                    copy_bytes(stage_in.plane_addr(0) + r * stage_in.p0.stride, v.y_addr + r * v.y_stride, sw)
                for r in range(ch_uv):
                    copy_bytes(stage_in.plane_addr(1) + r * stage_in.p1.stride, v.u_addr + r * v.uv_stride, cw)
                    copy_bytes(stage_in.plane_addr(2) + r * stage_in.p2.stride, v.v_addr + r * v.uv_stride, cw)
                runner.process_frame(compiled.plan, stage_in, out_frame)
                frames_done += 1
        keep(stage_in)
    elif write_y4m:
        var writer = Y4mWriter(
            out_path,
            compiled.output_w,
            compiled.output_h,
            reader.info.fps,
            compiled.output_format.color_range,
            compiled.output_format.chroma_location,
        )
        while True:
            var opt = reader.next_frame_view()
            if not opt:
                break
            var v = opt.value()
            execute_fused_yuv420_pipeline(
                v.y_addr, v.y_stride, v.u_addr, v.v_addr, v.uv_stride, out_frame, compiled.plan, threads
            )
            writer.write_frame(out_frame)
            frames_done += 1
        writer.close()
    elif write_raw:
        var writer = BufferedWriter(out_path)
        var ch = 4 if compiled.output_format.pixel_format == PIX_RGBA else 3
        var row_bytes = compiled.output_w * ch
        while True:
            var opt = reader.next_frame_view()
            if not opt:
                break
            var v = opt.value()
            if compiled.fast_int16_rgb_only:
                var cy_off = compiled.plan.crop_y >> 1
                var cx_off = compiled.plan.crop_x >> 1
                yuv420p_to_rgb24_fast(
                    v.y_addr + compiled.plan.crop_y * v.y_stride + compiled.plan.crop_x,
                    v.y_stride,
                    v.u_addr + cy_off * v.uv_stride + cx_off,
                    v.v_addr + cy_off * v.uv_stride + cx_off,
                    v.uv_stride,
                    out_frame.plane_addr(0),
                    out_frame.p0.stride,
                    compiled.output_w,
                    compiled.output_h,
                    compiled.plan.src_matrix,
                    compiled.plan.src_range,
                    threads,
                )
            else:
                execute_fused_yuv420_pipeline(
                    v.y_addr, v.y_stride, v.u_addr, v.v_addr, v.uv_stride, out_frame, compiled.plan, threads
                )
            var base_addr = out_frame.plane_addr(0)
            if out_frame.p0.stride == row_bytes:
                writer.write_raw(base_addr, row_bytes * compiled.output_h)
            else:
                for row in range(compiled.output_h):
                    writer.write_raw(base_addr + row * out_frame.p0.stride, row_bytes)
            keep(out_frame)
            frames_done += 1
        writer.close()
    else:
        while True:
            var opt = reader.next_frame_view()
            if not opt:
                break
            var v = opt.value()
            if compiled.fast_int16_rgb_only:
                yuv420p_to_rgb24_fast(
                    v.y_addr, v.y_stride, v.u_addr, v.v_addr, v.uv_stride,
                    out_frame.plane_addr(0), out_frame.p0.stride,
                    compiled.output_w, compiled.output_h,
                    compiled.plan.src_matrix, compiled.plan.src_range, threads,
                )
            else:
                execute_fused_yuv420_pipeline(
                    v.y_addr, v.y_stride, v.u_addr, v.v_addr, v.uv_stride, out_frame, compiled.plan, threads
                )
            frames_done += 1

    keep(reader)
    keep(out_frame)
    var dt_ms = Float64(pal_time_ns() - t0) / 1e6
    var fps = (Float64(frames_done) * 1000.0 / dt_ms) if dt_ms > 0.0 else 0.0
    var mpix_s = fps * Float64(compiled.output_w * compiled.output_h) / 1e6
    print(
        "DONE video | frames="
        + String(frames_done)
        + " time_ms="
        + String(dt_ms)
        + " fps="
        + String(fps)
        + " mpix_s="
        + String(mpix_s)
        + " peak_rss_kb="
        + String(pal_peak_rss_kb())
    )


def _run_audio_branch(
    in_path: String,
    out_path: String,
    ref ops: List[PipelineOp],
    explain: Bool,
    dry_run: Bool,
) raises:
    var reader = WavReader(in_path)
    var compiled = compile_audio_pipeline(reader.info.audio_format(), ops)
    if explain or dry_run:
        print(compiled.format_explain())
    if dry_run:
        return

    var t0 = pal_time_ns()
    var out_fmt = AudioFormat(
        reader.info.sample_rate,
        reader.info.channels,
        SAMPLE_F32_INTERLEAVED,
        DOMAIN_HOST_LINEAR,
    )
    var out_frame = AudioFrame(
        out_fmt,
        reader.info.num_frames,
        0,
        Rational64(1, Int64(reader.info.sample_rate)),
        False,
    )
    var metrics: AudioMetrics
    if reader.info.sample_format == SAMPLE_F32_INTERLEAVED:
        # True zero-copy direct read from mmap pages into 1-pass DSP!
        metrics = execute_fused_audio_f32(
            reader.pcm_data_addr(),
            out_frame.storage.data_addr(),
            reader.info.num_frames,
            reader.info.channels,
            reader.info.sample_rate,
            compiled.plan,
        )
        keep(reader)
    else:
        var in_frame = reader.read_all_f32_interleaved()
        metrics = execute_fused_audio_f32(
            in_frame.storage.data_addr(),
            out_frame.storage.data_addr(),
            in_frame.num_samples,
            in_frame.format.channels,
            in_frame.format.sample_rate,
            compiled.plan,
        )
        keep(in_frame)

    if out_path.byte_length() > 0:
        write_wav_file(
            out_path,
            out_frame.format.sample_rate,
            out_frame.format.channels,
            SAMPLE_F32_INTERLEAVED,
            out_frame.storage.data_addr(),
            out_frame.num_samples * out_frame.format.channels * 4,
        )
        keep(out_frame)

    var dt_ms = Float64(pal_time_ns() - t0) / 1e6
    var audio_s = Float64(out_frame.num_samples) / Float64(out_frame.format.sample_rate)
    keep(out_frame)
    var xrt = (audio_s / (dt_ms / 1000.0)) if dt_ms > 0.0 else 0.0
    print(
        "DONE audio | frames="
        + String(metrics.frames_processed)
        + " time_ms="
        + String(dt_ms)
        + " x_realtime="
        + String(xrt)
        + " peak_dbfs="
        + String(metrics.peak_dbfs)
        + " rms_dbfs="
        + String(metrics.rms_dbfs)
        + " integrated_lufs="
        + String(metrics.integrated_lufs)
        + " peak_rss_kb="
        + String(pal_peak_rss_kb())
    )


def cmd_run_inline(
    in_path: String,
    out_path: String,
    pipe_expr: String,
    explain: Bool,
    dry_run: Bool,
    threads: Int,
    force_gpu: Bool = False,
) raises:
    var raw_ops = parse_pipe_expr(pipe_expr)
    var ops = List[PipelineOp]()
    if force_gpu and len(raw_ops) > 0:
        var has_dev = False
        for i in range(len(raw_ops)):
            if raw_ops[i].kind == OP_TO_DEVICE:
                has_dev = True
                break
        if has_dev:
            ops = raw_ops^
        else:
            ops.append(PipelineOp(OP_TO_DEVICE, "to_device"))
            for i in range(len(raw_ops)):
                ops.append(raw_ops[i].copy())
            ops.append(PipelineOp(OP_TO_HOST, "to_host"))
    else:
        ops = raw_ops^
    var f = MappedFile(in_path)
    var kind = _detect_container(f.ptr(), f.size)
    if kind == "y4m":
        _run_video_branch(in_path, out_path, ops, explain, dry_run, threads)
    elif kind == "wav":
        _run_audio_branch(in_path, out_path, ops, explain, dry_run)
    else:
        raise Error("phoenix run supports .y4m video and .wav audio inputs (detected: " + kind + ")")


def cmd_run_script(script_path: String, explain: Bool, dry_run: Bool, threads: Int) raises:
    var f = MappedFile(script_path)
    var src = String()
    var ptr = f.ptr()
    for i in range(f.size):
        src += chr(Int(ptr[unsafe_offset=i]))
    var branches = parse_phx_script(src)
    for i in range(len(branches)):
        var b = branches[i].copy()
        print("--- Branch: " + b.branch_name + " (" + b.input_path + " -> " + b.output_path + ") ---")
        var mf = MappedFile(b.input_path)
        var kind = _detect_container(mf.ptr(), mf.size)
        if kind == "y4m":
            _run_video_branch(b.input_path, b.output_path, b.ops, explain, dry_run, threads)
        elif kind == "wav":
            _run_audio_branch(b.input_path, b.output_path, b.ops, explain, dry_run)
        else:
            raise Error("Unsupported input format in .phx branch: " + b.input_path)


def cmd_graph(expr_or_script: String, is_inline: Bool, width: Int, height: Int, dot: Bool) raises:
    if is_inline:
        var ops = parse_pipe_expr(expr_or_script)
        if ops[0].is_audio_op():
            var c = compile_audio_pipeline(
                AudioFormat(48000, 2, SAMPLE_F32_INTERLEAVED, DOMAIN_HOST_LINEAR), ops
            )
            print(c.format_explain())
        else:
            var c = compile_video_pipeline(VideoFormat.yuv420p_bt709(), width, height, ops)
            print(c.format_dot() if dot else c.format_explain())
    else:
        var f = MappedFile(expr_or_script)
        var src = String()
        var ptr = f.ptr()
        for i in range(f.size):
            src += chr(Int(ptr[unsafe_offset=i]))
        var branches = parse_phx_script(src)
        for i in range(len(branches)):
            var b = branches[i].copy()
            print("# Branch: " + b.branch_name)
            if len(b.ops) > 0 and b.ops[0].is_audio_op():
                var c = compile_audio_pipeline(
                    AudioFormat(48000, 2, SAMPLE_F32_INTERLEAVED, DOMAIN_HOST_LINEAR), b.ops
                )
                print(c.format_explain())
            else:
                var c = compile_video_pipeline(VideoFormat.yuv420p_bt709(), width, height, b.ops)
                print(c.format_dot() if dot else c.format_explain())
