"""Streaming O(1)-RAM bitstream transcoder (`phoenix transcode`) and hardware discovery (`phoenix devices`)."""

from std.benchmark import keep
from phx_codec import (
    Av1Decoder,
    Av1Encoder,
    H264Decoder,
    H264Encoder,
    OpusDecoder,
    OpusEncoder,
    annexb_to_avcc,
    avcc_sample_to_annexb,
    build_avcc_payload,
    codec_caps_summary,
    extract_avcc_from_stsd,
    has_dav1d,
    has_openh264,
    has_opus,
    has_svtav1,
)
from phx_core import (
    AudioFormat,
    AudioFrame,
    BufferRef,
    DOMAIN_HOST_LINEAR,
    MappedFile,
    PIX_YUV420P,
    Packet,
    Rational64,
    SAMPLE_F32_INTERLEAVED,
    VideoFormat,
    VideoFrame,
    copy_bytes,
    pal_cpu_count,
    pal_peak_rss_kb,
    pal_time_ns,
)
from phx_dsp import (
    GpuPipelineRunner,
    execute_fused_yuv420_pipeline,
    probe_gpu_device,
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
    IvfReader,
    IvfWriter,
    Mp4Demuxer,
    Mp4EncodedTrack,
    WavReader,
    Y4mReader,
    Y4mWriter,
    build_audio_stsd_entry,
    build_av1c_payload,
    build_visual_stsd_entry,
    parse_obu_packet,
    rd_fourcc,
    write_encoded_faststart_mp4,
    write_wav_file,
)


def cmd_devices(as_json: Bool):
    var cpus = pal_cpu_count()
    var ginfo = probe_gpu_device()
    var caps = codec_caps_summary()
    if as_json:
        var gpu_str = "true" if ginfo.available else "false"
        print(
            '{"cpu_threads":'
            + String(cpus)
            + ',"gpu":{"available":'
            + gpu_str
            + ',"name":"'
            + ginfo.name
            + '","sm_major":'
            + String(ginfo.sm_major)
            + ',"sm_minor":'
            + String(ginfo.sm_minor)
            + ',"sm_count":'
            + String(ginfo.sm_count)
            + ',"vram_mib":'
            + String(ginfo.vram_mib())
            + '},"codecs":{"dav1d":'
            + ("true" if has_dav1d() else "false")
            + ',"svt_av1":'
            + ("true" if has_svtav1() else "false")
            + ',"openh264":'
            + ("true" if has_openh264() else "false")
            + ',"opus":'
            + ("true" if has_opus() else "false")
            + "}}"
        )
        return
    print("CPU:    " + String(cpus) + " logical threads (Hybrid atomic strip pool + AVX2/FMA)")
    print("GPU:    " + ginfo.describe())
    print("Codecs: " + caps)


def _detect_input_kind(path: String) raises -> String:
    var f = MappedFile(path)
    var ptr = f.ptr()
    var sz = f.size
    var kind = String("unknown")
    if sz >= 10:
        var is_y4m = True
        var sig = String("YUV4MPEG2 ").as_bytes()
        for i in range(10):
            if ptr[unsafe_offset=i] != sig[i]:
                is_y4m = False
                break
        if is_y4m:
            kind = "y4m"
    if kind == "unknown" and sz >= 12 and rd_fourcc(ptr, 0) == "RIFF" and rd_fourcc(ptr, 8) == "WAVE":
        kind = "wav"
    if kind == "unknown" and sz >= 32 and rd_fourcc(ptr, 0) == "DKIF":
        kind = "ivf"
    if kind == "unknown" and sz >= 12:
        var b4 = rd_fourcc(ptr, 4)
        if b4 == "ftyp" or b4 == "moov" or b4 == "mdat" or b4 == "free" or b4 == "wide":
            kind = "mp4"
    keep(f)
    return kind


def _parse_bitrate_bps(spec: String) raises -> Int:
    var s = String(spec.strip()).lower()
    if s.byte_length() == 0:
        raise Error("Empty bitrate specification")
    if s.endswith("m"):
        return Int(Float64(String(s[byte = 0 : s.byte_length() - 1])) * 1000000.0)
    if s.endswith("k"):
        return Int(Float64(String(s[byte = 0 : s.byte_length() - 1])) * 1000.0)
    return Int(s)


def _wrap_ops_gpu(ref ops: List[PipelineOp], force_gpu: Bool) -> List[PipelineOp]:
    if not force_gpu or len(ops) == 0:
        return ops.copy()
    for i in range(len(ops)):
        if ops[i].kind == OP_TO_DEVICE:
            return ops.copy()
    var out = List[PipelineOp](capacity=len(ops) + 2)
    out.append(PipelineOp(OP_TO_DEVICE, "to_device"))
    for i in range(len(ops)):
        out.append(ops[i].copy())
    out.append(PipelineOp(OP_TO_HOST, "to_host"))
    return out^


def _infer_fps_from_mp4(ref demux: Mp4Demuxer, track_idx: Int) -> Tuple[Int, Int]:
    var ts = Int(demux.tracks[track_idx].timescale)
    if ts <= 0 or len(demux.tracks[track_idx].samples) == 0:
        return (30, 1)
    var dur = Int(demux.tracks[track_idx].samples[0].duration)
    if dur <= 0:
        return (30, 1)
    var approx = (ts + dur // 2) // dur
    if approx >= 1 and approx <= 240:
        return (approx, 1)
    return (ts, dur)


struct _StreamTranscodeSink(Movable):
    """Constant-RAM streaming filter + encoder sink (overlaps decode/filter/encode async)."""

    var out_path: String
    var out_kind: String  # "y4m", "ivf", "mp4"
    var vcodec: String  # "av1", "h264", "raw"
    var pipe_expr: String
    var use_gpu: Bool
    var preset: Int
    var crf: Int
    var bitrate_bps: Int
    var keyint: Int
    var threads: Int
    var fps_num: Int
    var fps_den: Int

    var initialized: Bool
    var has_filter: Bool
    var ran_gpu: Bool
    var out_w: Int
    var out_h: Int
    var frames_in: Int
    var pkts_out: Int

    var compiled: Optional[CompiledVideoPipeline]
    var gpu_runner: Optional[GpuPipelineRunner]
    var filter_buf: Optional[VideoFrame]

    var y4m_writer: Optional[Y4mWriter]
    var ivf_writer: Optional[IvfWriter]
    var av1_enc: Optional[Av1Encoder]
    var h264_enc: Optional[H264Encoder]

    # Encoded MP4 track accumulators
    var mp4_av1_track: Optional[Mp4EncodedTrack]
    var h264_sps: List[UInt8]
    var h264_pps: List[UInt8]
    var h264_payloads: List[BufferRef]
    var h264_lens: List[Int]
    var h264_keys: List[Bool]

    def __init__(
        out self,
        out_path: String,
        out_kind: String,
        vcodec: String,
        pipe_expr: String,
        use_gpu: Bool,
        preset: Int,
        crf: Int,
        bitrate_bps: Int,
        keyint: Int,
        threads: Int,
        fps_num: Int,
        fps_den: Int,
    ):
        self.out_path = out_path
        self.out_kind = out_kind
        self.vcodec = vcodec
        self.pipe_expr = pipe_expr
        self.use_gpu = use_gpu
        self.preset = preset
        self.crf = crf
        self.bitrate_bps = bitrate_bps
        self.keyint = keyint
        self.threads = threads
        self.fps_num = fps_num
        self.fps_den = fps_den
        self.initialized = False
        self.has_filter = pipe_expr.byte_length() > 0
        self.ran_gpu = False
        self.out_w = 0
        self.out_h = 0
        self.frames_in = 0
        self.pkts_out = 0
        self.compiled = None
        self.gpu_runner = None
        self.filter_buf = None
        self.y4m_writer = None
        self.ivf_writer = None
        self.av1_enc = None
        self.h264_enc = None
        self.mp4_av1_track = None
        self.h264_sps = List[UInt8]()
        self.h264_pps = List[UInt8]()
        self.h264_payloads = List[BufferRef]()
        self.h264_lens = List[Int]()
        self.h264_keys = List[Bool]()

    def _init_from_frame(mut self, ref frame: VideoFrame) raises:
        var out_fmt = frame.format
        self.out_w = frame.width
        self.out_h = frame.height

        if self.has_filter:
            var raw_ops = parse_pipe_expr(self.pipe_expr)
            var ops = _wrap_ops_gpu(raw_ops, self.use_gpu)
            var comp = compile_video_pipeline(frame.format, frame.width, frame.height, ops)
            if comp.output_format.pixel_format != PIX_YUV420P:
                raise Error(
                    "Transcode filter pipeline must end in YUV420p (append `|> to_yuv420(matrix=bt709, range=limited)`)"
                )
            out_fmt = comp.output_format
            self.out_w = comp.output_w
            self.out_h = comp.output_h
            self.ran_gpu = comp.uses_gpu
            if self.ran_gpu:
                self.gpu_runner = GpuPipelineRunner(
                    frame.format, frame.width, frame.height, out_fmt, self.out_w, self.out_h
                )
            self.filter_buf = VideoFrame(out_fmt, self.out_w, self.out_h, 0)
            self.compiled = comp^

        if self.out_kind == "y4m":
            self.y4m_writer = Y4mWriter(
                self.out_path,
                self.out_w,
                self.out_h,
                Rational64(Int64(self.fps_num), Int64(self.fps_den)),
                out_fmt.color_range,
                out_fmt.chroma_location,
            )
        elif self.out_kind == "ivf":
            self.av1_enc = Av1Encoder(
                self.out_w, self.out_h, self.fps_num, self.fps_den,
                self.preset, self.crf, self.keyint, self.threads,
                out_fmt.color_matrix, out_fmt.color_range,
            )
            self.ivf_writer = IvfWriter(
                self.out_path, "AV01", self.out_w, self.out_h,
                Rational64(Int64(self.fps_den), Int64(self.fps_num)), 0,
            )
        elif self.out_kind == "mp4":
            if self.vcodec == "av1":
                var enc = Av1Encoder(
                    self.out_w, self.out_h, self.fps_num, self.fps_den,
                    self.preset, self.crf, self.keyint, self.threads,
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
                var stsd = build_visual_stsd_entry("av01", self.out_w, self.out_h, "av1C", av1c)
                var ts = UInt32(self.fps_num if self.fps_num > 0 else 30)
                self.mp4_av1_track = Mp4EncodedTrack(
                    "vide", "av01", ts, self.out_w, self.out_h, stsd^
                )
                self.av1_enc = enc^
            elif self.vcodec == "h264":
                self.h264_enc = H264Encoder(
                    self.out_w, self.out_h, self.fps_num, self.fps_den,
                    self.bitrate_bps, self.keyint, self.threads,
                )
            else:
                raise Error("Unsupported --vcodec '" + self.vcodec + "' (supported: av1, h264)")

        self.initialized = True

    def _drain_av1(mut self, draining: Bool) raises:
        var step = Int32(self.fps_den if self.fps_den > 0 else 1)
        while True:
            var opt = self.av1_enc.value().receive_packet(draining=draining)
            if not opt:
                break
            var pkt = opt.take()
            if self.out_kind == "ivf":
                self.ivf_writer.value().write_packet(pkt)
            else:
                var dts = Int64(self.pkts_out) * Int64(step)
                self.mp4_av1_track.value().append_sample(
                    pkt.payload.copy(), pkt.byte_len, dts, dts, step, pkt.is_keyframe()
                )
            self.pkts_out += 1

    def _emit_encoded(mut self, ref ready_frame: VideoFrame, frame_idx: Int) raises:
        if self.out_kind == "y4m":
            self.y4m_writer.value().write_frame(ready_frame)
            self.pkts_out += 1
        elif self.vcodec == "av1":
            self.av1_enc.value().send_frame(ready_frame, Int64(frame_idx))
            self._drain_av1(draining=False)
        elif self.vcodec == "h264":
            var opt = self.h264_enc.value().encode_frame(ready_frame, Int64(frame_idx))
            if opt:
                var pkt = opt.take()
                var conv = annexb_to_avcc(pkt.data_addr(), pkt.byte_len)
                keep(pkt)
                if len(conv.sps_nal) > 0 and len(self.h264_sps) == 0:
                    self.h264_sps = conv.sps_nal.copy()
                if len(conv.pps_nal) > 0 and len(self.h264_pps) == 0:
                    self.h264_pps = conv.pps_nal.copy()
                var sample = conv^.take_sample()
                var buf = BufferRef(len(sample) if len(sample) > 0 else 1)
                if len(sample) > 0:
                    copy_bytes(buf.data_addr(), Int(sample.unsafe_ptr()), len(sample))
                keep(sample)
                self.h264_payloads.append(buf^)
                self.h264_lens.append(len(sample))
                self.h264_keys.append(pkt.is_keyframe())
                self.pkts_out += 1

    def push_frame(mut self, ref frame: VideoFrame) raises:
        if not self.initialized:
            self._init_from_frame(frame)
        var idx = self.frames_in
        self.frames_in += 1

        if not self.has_filter:
            self._emit_encoded(frame, idx)
            return

        if self.ran_gpu:
            self.gpu_runner.value().process_frame(
                self.compiled.value().plan, frame, self.filter_buf.value()
            )
        else:
            execute_fused_yuv420_pipeline(
                frame.plane_addr(0),
                frame.p0.stride,
                frame.plane_addr(1),
                frame.plane_addr(2),
                frame.p1.stride,
                self.filter_buf.value(),
                self.compiled.value().plan,
                self.threads,
            )
            keep(frame)
        var ready = self.filter_buf.value().copy()
        self._emit_encoded(ready, idx)

    def finish_to_tracks(mut self, mut out_tracks: List[Mp4EncodedTrack]) raises:
        if not self.initialized:
            raise Error("Decoder produced zero video frames")
        if self.out_kind == "y4m":
            self.y4m_writer.value().close()
            return
        if self.vcodec == "av1":
            self.av1_enc.value().flush()
            self._drain_av1(draining=True)
            if self.out_kind == "ivf":
                self.ivf_writer.value().close()
            else:
                out_tracks.append(self.mp4_av1_track.take())
            return
        if self.vcodec == "h264":
            var avcc = build_avcc_payload(self.h264_sps, self.h264_pps)
            var stsd = build_visual_stsd_entry("avc1", self.out_w, self.out_h, "avcC", avcc)
            var ts = UInt32(self.fps_num if self.fps_num > 0 else 30)
            var step = Int32(self.fps_den if self.fps_den > 0 else 1)
            var trk = Mp4EncodedTrack("vide", "avc1", ts, self.out_w, self.out_h, stsd^)
            for i in range(len(self.h264_payloads)):
                var dts = Int64(i) * Int64(step)
                trk.append_sample(
                    self.h264_payloads[i].copy(),
                    self.h264_lens[i],
                    dts,
                    dts,
                    step,
                    self.h264_keys[i],
                )
            out_tracks.append(trk^)


def _transcode_audio_only(
    in_path: String,
    in_kind: String,
    out_path: String,
    abitrate_bps: Int,
) raises:
    var t0 = pal_time_ns()
    if in_kind == "wav" and out_path.endswith(".mp4"):
        var reader = WavReader(in_path)
        var sr = reader.info.sample_rate
        var ch = reader.info.channels
        if sr != 48000 and sr != 24000 and sr != 16000 and sr != 12000 and sr != 8000:
            raise Error("Opus encoder requires 48000/24000/16000/12000/8000 Hz input, got " + String(sr))
        var frame = reader.read_all_f32_interleaved()
        keep(reader)

        var enc = OpusEncoder(sr, ch, abitrate_bps)
        var dops = enc.dops_payload()
        var stsd = build_audio_stsd_entry("Opus", sr, ch, "dOps", dops)
        var trk = Mp4EncodedTrack("soun", "Opus", UInt32(sr), 0, 0, stsd^)

        var frame_sz = sr // 50  # 20ms standard Opus frame
        var pos = 0
        var pad_buf = List[Float32](length=frame_sz * ch, fill=0.0)
        var src_p = frame.f32_ptr()
        while pos < frame.num_samples:
            var rem = frame.num_samples - pos
            var pkt: Packet
            if rem >= frame_sz:
                pkt = enc.encode_frame_f32(
                    frame.storage.data_addr() + pos * ch * 4, frame_sz, Int64(pos)
                )
            else:
                for k in range(frame_sz * ch):
                    pad_buf[k] = src_p[unsafe_offset=pos * ch + k] if k < rem * ch else Float32(0.0)
                pkt = enc.encode_frame_f32(Int(pad_buf.unsafe_ptr()), frame_sz, Int64(pos))
                keep(pad_buf)
            trk.append_sample(
                pkt.payload.copy(), pkt.byte_len, Int64(pos), Int64(pos), Int32(frame_sz), True
            )
            pos += frame_sz
        keep(frame)

        var tracks = List[Mp4EncodedTrack]()
        tracks.append(trk^)
        var npkts = write_encoded_faststart_mp4(out_path, tracks)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE transcode | wav->mp4(Opus faststart) packets="
            + String(npkts)
            + " sr="
            + String(sr)
            + " ch="
            + String(ch)
            + " time_ms="
            + String(dt_ms)
        )
        return

    if in_kind == "mp4" and out_path.endswith(".wav"):
        var demux = Mp4Demuxer(in_path)
        var a_idx = demux.find_audio_track()
        if a_idx < 0:
            raise Error("Input MP4 contains no audio track: " + in_path)
        var cc = demux.tracks[a_idx].codec_fourcc
        if cc != "Opus":
            raise Error("Unsupported MP4 audio codec for software decode: '" + cc + "' (supported: Opus)")
        var sr = demux.tracks[a_idx].audio_sample_rate
        if sr != 48000 and sr != 24000 and sr != 16000 and sr != 12000 and sr != 8000:
            sr = Int(demux.tracks[a_idx].timescale)
        if sr != 48000 and sr != 24000 and sr != 16000 and sr != 12000 and sr != 8000:
            sr = 48000
        var ch = demux.tracks[a_idx].audio_channels if demux.tracks[a_idx].audio_channels > 0 else 2
        var dec = OpusDecoder(sr, ch)
        var ns = len(demux.tracks[a_idx].samples)
        var pcm_all = List[Float32](capacity=ns * (sr // 50) * ch)
        for si in range(ns):
            var pkt = demux.read_packet(a_idx, si)
            var af = dec.decode_packet(pkt.data_addr(), pkt.byte_len, pkt.pts)
            keep(pkt)
            var fp = af.f32_ptr()
            for k in range(af.num_samples * ch):
                pcm_all.append(fp[unsafe_offset=k])
            keep(af)
        keep(demux)

        var total_samples = len(pcm_all) // ch
        var fmt = AudioFormat(sr, ch, SAMPLE_F32_INTERLEAVED, DOMAIN_HOST_LINEAR)
        var out_af = AudioFrame(fmt, total_samples if total_samples > 0 else 1)
        if total_samples > 0:
            copy_bytes(out_af.storage.data_addr(), Int(pcm_all.unsafe_ptr()), total_samples * ch * 4)
        keep(pcm_all)
        write_wav_file(
            out_path,
            sr,
            ch,
            SAMPLE_F32_INTERLEAVED,
            out_af.storage.data_addr(),
            total_samples * ch * 4,
        )
        keep(out_af)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE transcode | mp4(Opus)->wav samples="
            + String(total_samples)
            + " sr="
            + String(sr)
            + " ch="
            + String(ch)
            + " time_ms="
            + String(dt_ms)
        )
        return

    raise Error("Unsupported audio transcode combination: " + in_kind + " -> " + out_path)


def cmd_transcode(
    in_path: String,
    out_path: String,
    vcodec: String,
    acodec: String,
    pipe_expr: String,
    use_gpu: Bool,
    preset: Int,
    crf: Int,
    bitrate_spec: String,
    abitrate_spec: String,
    keyint: Int,
    threads: Int,
    max_frames: Int,
) raises:
    if out_path.byte_length() == 0:
        raise Error("phoenix transcode requires -o <output>")

    var in_kind = _detect_input_kind(in_path)
    var bitrate_bps = _parse_bitrate_bps(bitrate_spec)
    var abitrate_bps = _parse_bitrate_bps(abitrate_spec)

    if in_kind == "wav" or out_path.endswith(".wav"):
        _transcode_audio_only(in_path, in_kind, out_path, abitrate_bps)
        return

    var out_kind: String
    if out_path.endswith(".y4m"):
        out_kind = "y4m"
    elif out_path.endswith(".ivf"):
        out_kind = "ivf"
    elif out_path.endswith(".mp4"):
        out_kind = "mp4"
    else:
        raise Error("Unsupported transcode output extension: " + out_path + " (use .mp4, .ivf, .y4m, or .wav)")

    var vc = String(vcodec.strip()).lower()
    if vc.byte_length() == 0:
        vc = "raw" if out_kind == "y4m" else "av1"
    if out_kind == "ivf" and vc != "av1":
        raise Error("IVF output only supports --vcodec av1")

    var t0 = pal_time_ns()
    var out_tracks = List[Mp4EncodedTrack]()
    var ran_gpu: Bool
    var nf: Int
    var out_w: Int
    var out_h: Int

    if in_kind == "y4m":
        var reader = Y4mReader(in_path)
        var fps_num = Int(reader.info.fps.num) if reader.info.fps.num > 0 else 30
        var fps_den = Int(reader.info.fps.den) if reader.info.fps.den > 0 else 1
        var sink = _StreamTranscodeSink(
            out_path, out_kind, vc, pipe_expr, use_gpu, preset, crf, bitrate_bps, keyint, threads, fps_num, fps_den
        )
        var fmt = reader.info.video_format()
        var w = reader.info.width
        var h = reader.info.height
        var cw = w // 2
        var ch = h // 2
        var reusable = VideoFrame(fmt, w, h, 0)
        while True:
            if max_frames > 0 and sink.frames_in >= max_frames:
                break
            var opt = reader.next_frame_view()
            if not opt:
                break
            var v = opt.value()
            for r in range(h):
                copy_bytes(reusable.plane_addr(0) + r * reusable.p0.stride, v.y_addr + r * v.y_stride, w)
            for r in range(ch):
                copy_bytes(reusable.plane_addr(1) + r * reusable.p1.stride, v.u_addr + r * v.uv_stride, cw)
                copy_bytes(reusable.plane_addr(2) + r * reusable.p2.stride, v.v_addr + r * v.uv_stride, cw)
            sink.push_frame(reusable)
        keep(reader)
        sink.finish_to_tracks(out_tracks)
        ran_gpu = sink.ran_gpu
        nf = sink.frames_in
        out_w = sink.out_w
        out_h = sink.out_h

    elif in_kind == "ivf":
        var reader = IvfReader(in_path)
        if reader.info.fourcc != "AV01":
            raise Error("Unsupported IVF codec for decode: " + reader.info.fourcc + " (expected AV01)")
        var fps_num = Int(reader.info.timebase.den) if reader.info.timebase.den > 0 else 30
        var fps_den = Int(reader.info.timebase.num) if reader.info.timebase.num > 0 else 1
        var sink = _StreamTranscodeSink(
            out_path, out_kind, vc, pipe_expr, use_gpu, preset, crf, bitrate_bps, keyint, threads, fps_num, fps_den
        )
        var dec = Av1Decoder(threads=threads)
        while True:
            if max_frames > 0 and sink.frames_in >= max_frames:
                break
            var opt = reader.next_packet()
            if not opt:
                break
            var pkt = opt.take()
            while True:
                var ok = dec.send_packet(pkt.data_addr(), pkt.byte_len, pkt.pts)
                keep(pkt)
                while True:
                    var fopt = dec.receive_frame()
                    if not fopt:
                        break
                    if max_frames <= 0 or sink.frames_in < max_frames:
                        var fr = fopt.take()
                        sink.push_frame(fr)
                if ok:
                    break
        while True:
            var fopt = dec.receive_frame()
            if not fopt:
                break
            if max_frames <= 0 or sink.frames_in < max_frames:
                var fr = fopt.take()
                sink.push_frame(fr)
        keep(reader)
        sink.finish_to_tracks(out_tracks)
        ran_gpu = sink.ran_gpu
        nf = sink.frames_in
        out_w = sink.out_w
        out_h = sink.out_h

    elif in_kind == "mp4":
        var demux = Mp4Demuxer(in_path)
        var v_idx = demux.find_video_track()
        if v_idx < 0:
            raise Error("Input MP4 has no video track: " + in_path)
        var fps = _infer_fps_from_mp4(demux, v_idx)
        var sink = _StreamTranscodeSink(
            out_path, out_kind, vc, pipe_expr, use_gpu, preset, crf, bitrate_bps, keyint, threads, fps[0], fps[1]
        )
        var cc = demux.tracks[v_idx].codec_fourcc
        var ns = len(demux.tracks[v_idx].samples)

        if cc == "av01":
            var dec = Av1Decoder(threads=threads)
            for si in range(ns):
                if max_frames > 0 and sink.frames_in >= max_frames:
                    break
                var s_addr = demux.sample_data_addr(v_idx, si)
                var s_rec = demux.tracks[v_idx].samples[si]
                while True:
                    var ok = dec.send_packet(s_addr, Int(s_rec.byte_size), s_rec.pts)
                    while True:
                        var fopt = dec.receive_frame()
                        if not fopt:
                            break
                        if max_frames <= 0 or sink.frames_in < max_frames:
                            var fr = fopt.take()
                            sink.push_frame(fr)
                    if ok:
                        break
            while True:
                var fopt = dec.receive_frame()
                if not fopt:
                    break
                if max_frames <= 0 or sink.frames_in < max_frames:
                    var fr = fopt.take()
                    sink.push_frame(fr)
        elif cc == "avc1" or cc == "avc3":
            var avcc = extract_avcc_from_stsd(demux.tracks[v_idx].stsd_entry_bytes)
            var dec = H264Decoder(threads=threads)
            for si in range(ns):
                if max_frames > 0 and sink.frames_in >= max_frames:
                    break
                var s_addr = demux.sample_data_addr(v_idx, si)
                var s_rec = demux.tracks[v_idx].samples[si]
                var annexb = avcc_sample_to_annexb(
                    s_addr,
                    Int(s_rec.byte_size),
                    avcc.nal_length_size,
                    avcc.annexb_param_sets,
                    si == 0 or s_rec.is_keyframe,
                )
                var fopt = dec.decode_annexb(Int(annexb.unsafe_ptr()), len(annexb), Int64(si))
                keep(annexb)
                if fopt:
                    var fr = fopt.take()
                    sink.push_frame(fr)
            while True:
                var fopt = dec.flush()
                if not fopt:
                    break
                if max_frames <= 0 or sink.frames_in < max_frames:
                    var fr = fopt.take()
                    sink.push_frame(fr)
        else:
            raise Error("Unsupported MP4 video codec for software decode: '" + cc + "' (supported: av01, avc1/avc3)")

        sink.finish_to_tracks(out_tracks)
        ran_gpu = sink.ran_gpu
        nf = sink.frames_in
        out_w = sink.out_w
        out_h = sink.out_h

        # Lossless audio passthrough when transcoding MP4 -> MP4 unless --acodec none
        var ac = String(acodec.strip()).lower()
        if ac.byte_length() == 0:
            ac = "copy"
        if out_kind == "mp4" and ac == "copy":
            var a_idx = demux.find_audio_track()
            if a_idx >= 0 and len(demux.tracks[a_idx].samples) > 0:
                var at = Mp4EncodedTrack(
                    "soun",
                    demux.tracks[a_idx].codec_fourcc,
                    demux.tracks[a_idx].timescale,
                    0,
                    0,
                    demux.tracks[a_idx].stsd_entry_bytes.copy(),
                )
                var na = len(demux.tracks[a_idx].samples)
                for si in range(na):
                    var srec = demux.tracks[a_idx].samples[si]
                    var pkt = demux.read_packet(a_idx, si)
                    at.append_sample(
                        pkt.payload.copy(), pkt.byte_len, srec.dts, srec.pts, srec.duration, srec.is_keyframe
                    )
                out_tracks.append(at^)
        keep(demux)
    else:
        raise Error("Unsupported video input container for transcode: " + in_path)

    if out_kind == "mp4":
        var total_pkts = write_encoded_faststart_mp4(out_path, out_tracks)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        var fps = (Float64(nf) * 1000.0 / dt_ms) if dt_ms > 0.0 else 0.0
        print(
            "DONE transcode | "
            + in_kind
            + "->mp4("
            + vc
            + " faststart) tracks="
            + String(len(out_tracks))
            + " frames="
            + String(nf)
            + " packets="
            + String(total_pkts)
            + " "
            + String(out_w)
            + "x"
            + String(out_h)
            + " gpu="
            + ("yes" if ran_gpu else "no")
            + " time_ms="
            + String(dt_ms)
            + " fps="
            + String(fps)
            + " peak_rss_kb="
            + String(pal_peak_rss_kb())
        )
    else:
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE transcode | "
            + in_kind
            + "->"
            + out_kind
            + ("(av1)" if out_kind == "ivf" else "")
            + " frames="
            + String(nf)
            + " "
            + String(out_w)
            + "x"
            + String(out_h)
            + " gpu="
            + ("yes" if ran_gpu else "no")
            + " time_ms="
            + String(dt_ms)
        )
