"""Zero-copy RIFF/WAVE (.wav) demuxer and streaming muxer (PCM16 + IEEE Float32)."""

from std.benchmark import keep
from phx_core import (
    AudioFormat,
    AudioFrame,
    BufferedWriter,
    DOMAIN_HOST_LINEAR,
    MappedFile,
    Rational64,
    SAMPLE_F32_INTERLEAVED,
    SAMPLE_PCM_S16,
)
from .bitstream import BitWriter, rd_fourcc, rd_u16_le, rd_u32_le


@fieldwise_init
struct WavInfo(Copyable, Movable, TrivialRegisterPassable):
    var sample_rate: Int
    var channels: Int
    var bits_per_sample: Int
    var sample_format: Int32
    var data_offset: Int
    var data_bytes: Int
    var num_frames: Int

    def audio_format(self) -> AudioFormat:
        return AudioFormat(
            self.sample_rate, self.channels, self.sample_format, DOMAIN_HOST_LINEAR
        )


def parse_wav_header(data_addr: Int, size: Int) raises -> WavInfo:
    if size < 44:
        raise Error("File too small to be a RIFF/WAVE stream")
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    if rd_fourcc(ptr, 0) != "RIFF" or rd_fourcc(ptr, 8) != "WAVE":
        raise Error("Invalid RIFF/WAVE magic header")

    var has_fmt = False
    var has_data = False
    var audio_fmt: UInt16 = 0
    var channels: Int = 0
    var sample_rate: Int = 0
    var bits_per_sample: Int = 0
    var data_offset: Int = 0
    var data_bytes: Int = 0

    var pos = 12
    while pos + 8 <= size:
        var tag = rd_fourcc(ptr, pos)
        var chunk_sz = Int(rd_u32_le(ptr, pos + 4))
        var body = pos + 8
        if body + chunk_sz > size:
            chunk_sz = size - body

        if tag == "fmt " and chunk_sz >= 16:
            audio_fmt = rd_u16_le(ptr, body)
            channels = Int(rd_u16_le(ptr, body + 2))
            sample_rate = Int(rd_u32_le(ptr, body + 4))
            bits_per_sample = Int(rd_u16_le(ptr, body + 14))
            if audio_fmt == 0xFFFE and chunk_sz >= 26:
                audio_fmt = rd_u16_le(ptr, body + 24)
            has_fmt = True
        elif tag == "data":
            data_offset = body
            data_bytes = chunk_sz
            has_data = True
            break

        # RIFF chunks are word-aligned (padded to even byte boundary).
        var advance = chunk_sz + (chunk_sz & 1)
        pos = body + advance

    if not has_fmt or not has_data:
        raise Error("WAV missing required fmt or data chunk")
    if channels <= 0 or sample_rate <= 0:
        raise Error("Invalid WAV channels or sample_rate")

    var sfmt: Int32
    var frame_bytes: Int
    if audio_fmt == 1 and bits_per_sample == 16:
        sfmt = SAMPLE_PCM_S16
        frame_bytes = channels * 2
    elif audio_fmt == 3 and bits_per_sample == 32:
        sfmt = SAMPLE_F32_INTERLEAVED
        frame_bytes = channels * 4
    else:
        raise Error("Unsupported WAV encoding (v0.1 supports PCM16 and IEEE Float32)")

    var num_frames = data_bytes // frame_bytes
    return WavInfo(
        sample_rate,
        channels,
        bits_per_sample,
        sfmt,
        data_offset,
        data_bytes,
        num_frames,
    )


struct WavReader(Movable):
    """Zero-copy mmap-backed WAV reader."""

    var file: MappedFile
    var info: WavInfo

    def __init__(out self, path: String) raises:
        var f = MappedFile(path)
        var info = parse_wav_header(f.data_addr, f.size)
        self.file = f^
        self.info = info

    def __init__(out self, *, deinit move: Self):
        self.file = move.file^
        self.info = move.info

    @always_inline
    def pcm_data_addr(self) -> Int:
        return self.file.data_addr + self.info.data_offset

    def read_all_f32_interleaved(self) raises -> AudioFrame:
        var afmt = AudioFormat(
            self.info.sample_rate,
            self.info.channels,
            SAMPLE_F32_INTERLEAVED,
            DOMAIN_HOST_LINEAR,
        )
        var frame = AudioFrame(
            afmt,
            self.info.num_frames,
            0,
            Rational64(1, Int64(self.info.sample_rate)),
            False,
        )
        var total_samples = self.info.num_frames * self.info.channels
        var dst = frame.f32_ptr()

        if self.info.sample_format == SAMPLE_F32_INTERLEAVED:
            var src = Pointer[Float32, ImmutAnyOrigin](
                unsafe_from_address=self.pcm_data_addr()
            )
            var i = 0
            while i + 8 <= total_samples:
                dst.unsafe_offset(i).unsafe_store(
                    src.unsafe_offset(i).unsafe_load[width=8]()
                )
                i += 8
            while i < total_samples:
                dst[unsafe_offset=i] = src[unsafe_offset=i]
                i += 1
        else:
            var src16 = Pointer[Int16, ImmutAnyOrigin](
                unsafe_from_address=self.pcm_data_addr()
            )
            comptime INV_32768 = Float32(1.0 / 32768.0)
            var i = 0
            while i + 8 <= total_samples:
                var v16 = src16.unsafe_offset(i).unsafe_load[width=8]()
                var vf = v16.cast[DType.float32]() * INV_32768
                dst.unsafe_offset(i).unsafe_store(vf)
                i += 8
            while i < total_samples:
                dst[unsafe_offset=i] = Float32(src16[unsafe_offset=i]) * INV_32768
                i += 1
        return frame^


def write_wav_file(
    path: String,
    sample_rate: Int,
    channels: Int,
    sample_format: Int32,
    data_addr: Int,
    data_bytes: Int,
) raises:
    var is_float = sample_format == SAMPLE_F32_INTERLEAVED
    var bits: UInt16 = 32 if is_float else 16
    var fmt_code: UInt16 = 3 if is_float else 1
    var block_align = UInt16(channels * (Int(bits) // 8))
    var byte_rate = UInt32(sample_rate * Int(block_align))

    var hdr = BitWriter(44)
    hdr.write_ascii("RIFF")
    hdr.write_u32_le(UInt32(36 + data_bytes))
    hdr.write_ascii("WAVE")
    hdr.write_ascii("fmt ")
    hdr.write_u32_le(16)
    hdr.write_u16_le(fmt_code)
    hdr.write_u16_le(UInt16(channels))
    hdr.write_u32_le(UInt32(sample_rate))
    hdr.write_u32_le(byte_rate)
    hdr.write_u16_le(block_align)
    hdr.write_u16_le(bits)
    hdr.write_ascii("data")
    hdr.write_u32_le(UInt32(data_bytes))

    var w = BufferedWriter(path)
    w.write_raw(hdr.data_addr(), hdr.byte_len())
    keep(hdr)
    w.write_raw(data_addr, data_bytes)
    w.close()
