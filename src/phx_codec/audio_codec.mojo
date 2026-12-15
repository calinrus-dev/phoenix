"""Clean-room Mojo 1.2 RAII Opus Audio Codec (libopus, BSD-3-Clause) and ISO BMFF dOps builder."""

from std.benchmark import keep
from phx_core import (
    AudioFormat,
    AudioFrame,
    BufferRef,
    DOMAIN_HOST_LINEAR,
    PHX_CODEC_OK,
    PKT_FLAG_KEYFRAME,
    Packet,
    Rational64,
    SAMPLE_F32_INTERLEAVED,
    copy_bytes,
    pal_flac_decode_file,
    pal_flac_decode_mem,
    pal_flac_encode_file,
    pal_free_aligned,
    pal_opusdec_close,
    pal_opusdec_decode_f32,
    pal_opusdec_open,
    pal_opusenc_close,
    pal_opusenc_encode_f32,
    pal_opusenc_lookahead,
    pal_opusenc_open,
)


def build_dops_payload(
    sample_rate: Int, channels: Int, pre_skip: Int = 312
) -> List[UInt8]:
    """Builds a standards-compliant Opus-in-ISOBMFF `dOps` box payload (version 0)."""
    var out = List[UInt8](capacity=11)
    out.append(0)  # Version = 0
    out.append(UInt8(channels & 0xFF))  # OutputChannelCount
    out.append(UInt8((pre_skip >> 8) & 0xFF))  # PreSkip (BE16)
    out.append(UInt8(pre_skip & 0xFF))
    # InputSampleRate (BE32)
    out.append(UInt8((sample_rate >> 24) & 0xFF))
    out.append(UInt8((sample_rate >> 16) & 0xFF))
    out.append(UInt8((sample_rate >> 8) & 0xFF))
    out.append(UInt8(sample_rate & 0xFF))
    # OutputGain (BE16) = 0
    out.append(0)
    out.append(0)
    # ChannelMappingFamily = 0 (mono/stereo RTP mapping)
    out.append(0)
    return out^


struct OpusDecoder(Movable):
    """RAII Opus audio decoder outputting Float32 interleaved AudioFrames."""

    var handle: Int
    var sample_rate: Int
    var channels: Int

    def __init__(out self, sample_rate: Int = 48000, channels: Int = 2) raises:
        var h = pal_opusdec_open(Int32(sample_rate), Int32(channels))
        if h == 0:
            raise Error("Failed to initialize Opus decoder (libopus unavailable or invalid rate/ch)")
        self.handle = h
        self.sample_rate = sample_rate
        self.channels = channels

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.sample_rate = move.sample_rate
        self.channels = move.channels

    def __deinit__(deinit self):
        pal_opusdec_close(self.handle)

    def decode_packet(
        self, pkt_addr: Int, pkt_len: Int, pts: Int64 = 0, max_samples: Int = 5760
    ) raises -> AudioFrame:
        var tmp = List[Float32](length=max_samples * self.channels, fill=0.0)
        var n = Int(
            pal_opusdec_decode_f32(
                self.handle,
                pkt_addr,
                UInt32(pkt_len),
                Int(tmp.unsafe_ptr()),
                Int32(max_samples),
            )
        )
        if n < 0:
            keep(tmp)
            raise Error("Opus decode failed (code=" + String(n) + ")")
        var fmt = AudioFormat(
            self.sample_rate,
            self.channels,
            SAMPLE_F32_INTERLEAVED,
            DOMAIN_HOST_LINEAR,
        )
        var frame = AudioFrame(
            fmt,
            n if n > 0 else 1,
            pts=pts,
            timebase=Rational64(1, Int64(self.sample_rate)),
        )
        if n > 0:
            copy_bytes(
                frame.storage.data_addr(),
                Int(tmp.unsafe_ptr()),
                n * self.channels * 4,
            )
        keep(tmp)
        keep(frame)
        return frame^


struct OpusEncoder(Movable):
    """RAII Opus audio encoder consuming 48kHz/24kHz/16kHz Float32 interleaved frames."""

    var handle: Int
    var sample_rate: Int
    var channels: Int
    var object_id: UInt64

    def __init__(
        out self,
        sample_rate: Int = 48000,
        channels: Int = 2,
        bitrate_bps: Int = 128000,
    ) raises:
        var h = pal_opusenc_open(
            Int32(sample_rate), Int32(channels), Int32(bitrate_bps)
        )
        if h == 0:
            raise Error("Failed to initialize Opus encoder (libopus unavailable or invalid params)")
        self.handle = h
        self.sample_rate = sample_rate
        self.channels = channels
        self.object_id = 0

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.sample_rate = move.sample_rate
        self.channels = move.channels
        self.object_id = move.object_id

    def __deinit__(deinit self):
        pal_opusenc_close(self.handle)

    def lookahead(self) -> Int:
        return Int(pal_opusenc_lookahead(self.handle))

    def dops_payload(self) -> List[UInt8]:
        # PreSkip is specified at 48 kHz in ISO BMFF dOps.
        var pre_skip = (self.lookahead() * 48000) // self.sample_rate
        return build_dops_payload(self.sample_rate, self.channels, pre_skip)

    def encode_frame_f32(
        mut self, pcm_addr: Int, frame_samples: Int, pts: Int64
    ) raises -> Packet:
        var max_out = 4000
        var tmp = List[UInt8](length=max_out, fill=0)
        var n = Int(
            pal_opusenc_encode_f32(
                self.handle,
                pcm_addr,
                Int32(frame_samples),
                Int(tmp.unsafe_ptr()),
                Int32(max_out),
            )
        )
        if n < 0:
            keep(tmp)
            raise Error("Opus encode failed (code=" + String(n) + ")")
        var buf = BufferRef(n if n > 0 else 1)
        if n > 0:
            copy_bytes(buf.data_addr(), Int(tmp.unsafe_ptr()), n)
        keep(tmp)
        var oid = self.object_id
        self.object_id += 1
        return Packet(
            buf^,
            n,
            pts=pts,
            dts=pts,
            duration=Int64(frame_samples),
            timebase=Rational64(1, Int64(self.sample_rate)),
            stream_index=1,
            group_id=oid,
            object_id=0,
            flags=PKT_FLAG_KEYFRAME,
        )


def encode_flac_file(
    out_path: String,
    ref frame: AudioFrame,
    bits_per_sample: Int = 16,
    compression_level: Int = 5,
) raises:
    """Writes an AudioFrame (F32 interleaved) as a lossless native `.flac` file via libFLAC."""
    if frame.format.sample_format != SAMPLE_F32_INTERLEAVED:
        raise Error("FLAC encoder requires Float32 interleaved AudioFrame")
    var rc = pal_flac_encode_file(
        out_path,
        frame.storage.data_addr(),
        UInt64(frame.num_samples),
        Int32(frame.format.sample_rate),
        Int32(frame.format.channels),
        Int32(bits_per_sample),
        Int32(compression_level),
    )
    keep(frame)
    if rc != PHX_CODEC_OK:
        raise Error("FLAC encode failed (libFLAC unavailable or invalid path): " + out_path)


def _unpack_decoded_flac(ref slots: List[Int64]) raises -> AudioFrame:
    var pcm_addr = Int(slots[0])
    var n_samples = Int(slots[1])
    var p32 = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=Int(slots.unsafe_ptr()))
    var sr = Int(p32[unsafe_offset=4])
    var ch = Int(p32[unsafe_offset=5])
    keep(slots)
    if pcm_addr == 0 or n_samples <= 0 or sr <= 0 or ch <= 0:
        pal_free_aligned(pcm_addr)
        raise Error("FLAC decoder produced empty audio stream")
    var fmt = AudioFormat(sr, ch, SAMPLE_F32_INTERLEAVED, DOMAIN_HOST_LINEAR)
    var out = AudioFrame(fmt, n_samples, pts=0, timebase=Rational64(1, Int64(sr)))
    copy_bytes(out.storage.data_addr(), pcm_addr, n_samples * ch * 4)
    pal_free_aligned(pcm_addr)
    keep(out)
    return out^


def decode_flac_file(in_path: String) raises -> AudioFrame:
    """Decodes a native `.flac` file into a 64B-aligned Float32 interleaved AudioFrame."""
    var slots = List[Int64](length=4, fill=0)  # 32 bytes = sizeof(PhxDecodedFlac)
    var rc = pal_flac_decode_file(in_path, Int(slots.unsafe_ptr()))
    if rc != PHX_CODEC_OK:
        keep(slots)
        raise Error("FLAC decode failed for: " + in_path)
    return _unpack_decoded_flac(slots)


def decode_flac_mem(data_addr: Int, byte_len: Int) raises -> AudioFrame:
    """Decodes an in-memory FLAC stream (e.g., extracted from MKV) into Float32 AudioFrame."""
    var slots = List[Int64](length=4, fill=0)
    var rc = pal_flac_decode_mem(data_addr, UInt64(byte_len), Int(slots.unsafe_ptr()))
    if rc != PHX_CODEC_OK:
        keep(slots)
        raise Error("In-memory FLAC decode failed")
    return _unpack_decoded_flac(slots)
