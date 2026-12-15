"""Zero-copy RIFF/WAVE (.wav) demuxer and streaming muxer (PCM16 + IEEE Float32).

Delegates pure in-memory RIFF/WAVE header parsing and serialization to freestanding `phx_audio`.
"""

from std.benchmark import keep
from phx_audio import (
    WAV_FORMAT_F32,
    WAV_HEADER_SIZE,
    decode_wav_memory_to_f32,
    parse_wav_memory,
    write_wav_header_memory,
)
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
    var hdr = parse_wav_memory(data_addr, size)
    if not hdr.is_ok():
        raise Error("Invalid or unsupported RIFF/WAVE header (code=" + String(hdr.status) + ")")
    var sfmt = SAMPLE_F32_INTERLEAVED if hdr.audio_format == WAV_FORMAT_F32 else SAMPLE_PCM_S16
    return WavInfo(
        hdr.sample_rate,
        hdr.channels,
        hdr.bits_per_sample,
        sfmt,
        hdr.data_offset,
        hdr.data_bytes,
        hdr.num_frames,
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
        var dec_hdr = decode_wav_memory_to_f32(
            self.file.data_addr,
            self.file.size,
            Int(frame.f32_ptr()),
            total_samples,
        )
        if not dec_hdr.is_ok():
            raise Error("Failed to decode WAV memory buffer (code=" + String(dec_hdr.status) + ")")
        return frame^


def write_wav_file(
    path: String,
    sample_rate: Int,
    channels: Int,
    sample_format: Int32,
    data_addr: Int,
    data_bytes: Int,
) raises:
    var bits = 32 if sample_format == SAMPLE_F32_INTERLEAVED else 16
    var hdr = List[UInt8](length=WAV_HEADER_SIZE, fill=0)
    var hrc = write_wav_header_memory(
        Int(hdr.unsafe_ptr()), WAV_HEADER_SIZE, sample_rate, channels, bits, data_bytes
    )
    if hrc < 0:
        raise Error("Failed to serialize WAV header (code=" + String(hrc) + ")")

    var w = BufferedWriter(path)
    w.write_raw(Int(hdr.unsafe_ptr()), WAV_HEADER_SIZE)
    keep(hdr)
    w.write_raw(data_addr, data_bytes)
    w.close()
