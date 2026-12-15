"""Freestanding Zero-Heap in-memory RIFF/WAVE PCM16 & IEEE Float32 parser and writer (zero OS I/O)."""

from .arena import (
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_FORMAT,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_OK,
)

comptime WAV_FORMAT_PCM_S16: Int32 = 1
comptime WAV_FORMAT_F32: Int32 = 3
comptime WAV_HEADER_SIZE: Int = 44


@always_inline
def _rd_u16_le(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt16:
    return UInt16(ptr[unsafe_offset=off]) | (UInt16(ptr[unsafe_offset=off + 1]) << 8)


@always_inline
def _rd_u32_le(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt32:
    return (
        UInt32(ptr[unsafe_offset=off])
        | (UInt32(ptr[unsafe_offset=off + 1]) << 8)
        | (UInt32(ptr[unsafe_offset=off + 2]) << 16)
        | (UInt32(ptr[unsafe_offset=off + 3]) << 24)
    )


@always_inline
def _match_tag(
    ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int, a: UInt8, b: UInt8, c: UInt8, d: UInt8
) -> Bool:
    return (
        ptr[unsafe_offset=off] == a
        and ptr[unsafe_offset=off + 1] == b
        and ptr[unsafe_offset=off + 2] == c
        and ptr[unsafe_offset=off + 3] == d
    )


@always_inline
def _wr_u16_le(dst: Pointer[UInt8, MutUntrackedOrigin], off: Int, v: UInt16):
    dst[unsafe_offset=off] = UInt8(v & 0xFF)
    dst[unsafe_offset=off + 1] = UInt8((v >> 8) & 0xFF)


@always_inline
def _wr_u32_le(dst: Pointer[UInt8, MutUntrackedOrigin], off: Int, v: UInt32):
    dst[unsafe_offset=off] = UInt8(v & 0xFF)
    dst[unsafe_offset=off + 1] = UInt8((v >> 8) & 0xFF)
    dst[unsafe_offset=off + 2] = UInt8((v >> 16) & 0xFF)
    dst[unsafe_offset=off + 3] = UInt8((v >> 24) & 0xFF)


@fieldwise_init
struct WavHeader(Copyable, Movable, TrivialRegisterPassable):
    """Parsed RIFF/WAVE stream descriptor pointing into caller-owned memory (zero heap/raises)."""

    var sample_rate: Int
    var channels: Int
    var bits_per_sample: Int
    var audio_format: Int32  # WAV_FORMAT_PCM_S16 (1) or WAV_FORMAT_F32 (3)
    var data_offset: Int
    var data_bytes: Int
    var num_frames: Int
    var status: Int32

    @staticmethod
    def error(code: Int32) -> Self:
        return Self(0, 0, 0, 0, 0, 0, 0, code)

    @always_inline
    def is_ok(self) -> Bool:
        return self.status == PHX_AUD_OK

    @always_inline
    def is_float32(self) -> Bool:
        return self.audio_format == WAV_FORMAT_F32


def parse_wav_memory(data_addr: Int, size: Int) -> WavHeader:
    """Parses a RIFF/WAVE PCM16 or IEEE Float32 buffer strictly in memory (zero OS I/O, zero raises)."""
    if data_addr == 0 or size < WAV_HEADER_SIZE:
        return WavHeader.error(PHX_AUD_ERR_FORMAT)
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    if not _match_tag(ptr, 0, 0x52, 0x49, 0x46, 0x46) or not _match_tag(ptr, 8, 0x57, 0x41, 0x56, 0x45):
        return WavHeader.error(PHX_AUD_ERR_FORMAT)

    var has_fmt = False
    var has_data = False
    var fmt_code: UInt16 = 0
    var channels: Int = 0
    var sample_rate: Int = 0
    var bits_per_sample: Int = 0
    var data_offset: Int = 0
    var data_bytes: Int = 0

    var pos = 12
    while pos + 8 <= size:
        var chunk_sz = Int(_rd_u32_le(ptr, pos + 4))
        var body = pos + 8
        if chunk_sz < 0 or body > size:
            break
        if body + chunk_sz > size:
            chunk_sz = size - body

        if _match_tag(ptr, pos, 0x66, 0x6D, 0x74, 0x20) and chunk_sz >= 16:  # "fmt "
            fmt_code = _rd_u16_le(ptr, body)
            channels = Int(_rd_u16_le(ptr, body + 2))
            sample_rate = Int(_rd_u32_le(ptr, body + 4))
            bits_per_sample = Int(_rd_u16_le(ptr, body + 14))
            if fmt_code == 0xFFFE and chunk_sz >= 26:
                fmt_code = _rd_u16_le(ptr, body + 24)
            has_fmt = True
        elif _match_tag(ptr, pos, 0x64, 0x61, 0x74, 0x61):  # "data"
            data_offset = body
            data_bytes = chunk_sz
            has_data = True
            break

        var advance = chunk_sz + (chunk_sz & 1)
        if advance <= 0 and chunk_sz > 0:
            break
        pos = body + advance

    if not has_fmt or not has_data:
        return WavHeader.error(PHX_AUD_ERR_FORMAT)
    if channels <= 0 or sample_rate <= 0:
        return WavHeader.error(PHX_AUD_ERR_FORMAT)

    var afmt: Int32
    var frame_bytes: Int
    if fmt_code == 1 and bits_per_sample == 16:
        afmt = WAV_FORMAT_PCM_S16
        frame_bytes = channels * 2
    elif fmt_code == 3 and bits_per_sample == 32:
        afmt = WAV_FORMAT_F32
        frame_bytes = channels * 4
    else:
        return WavHeader.error(PHX_AUD_ERR_FORMAT)

    var num_frames = data_bytes // frame_bytes
    return WavHeader(
        sample_rate,
        channels,
        bits_per_sample,
        afmt,
        data_offset,
        data_bytes,
        num_frames,
        PHX_AUD_OK,
    )


def decode_wav_memory_to_f32(
    wav_addr: Int,
    wav_size: Int,
    dst_f32_addr: Int,
    dst_cap_samples: Int,
) -> WavHeader:
    """Decodes an in-memory WAV (PCM16 or Float32) into caller-provided Float32 memory (zero raises)."""
    var hdr = parse_wav_memory(wav_addr, wav_size)
    if not hdr.is_ok():
        return hdr
    var total_samples = hdr.num_frames * hdr.channels
    if dst_f32_addr == 0 or total_samples > dst_cap_samples:
        return WavHeader.error(PHX_AUD_ERR_CAPACITY)
    var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_f32_addr)
    var pcm_addr = wav_addr + hdr.data_offset

    if hdr.audio_format == WAV_FORMAT_F32:
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=pcm_addr)
        var i = 0
        while i + 8 <= total_samples:
            dst.unsafe_offset(i).unsafe_store(src.unsafe_offset(i).unsafe_load[width=8]())
            i += 8
        while i < total_samples:
            dst[unsafe_offset=i] = src[unsafe_offset=i]
            i += 1
    else:
        var src16 = Pointer[Int16, ImmutAnyOrigin](unsafe_from_address=pcm_addr)
        comptime INV_32768 = Float32(1.0 / 32768.0)
        var i = 0
        while i + 8 <= total_samples:
            var v16 = src16.unsafe_offset(i).unsafe_load[width=8]()
            dst.unsafe_offset(i).unsafe_store(v16.cast[DType.float32]() * INV_32768)
            i += 8
        while i < total_samples:
            dst[unsafe_offset=i] = Float32(src16[unsafe_offset=i]) * INV_32768
            i += 1

    return hdr


def wav_encoded_size(num_frames: Int, channels: Int, bits_per_sample: Int) -> Int:
    """Returns exact byte size required to serialize a WAV buffer."""
    return WAV_HEADER_SIZE + num_frames * channels * (bits_per_sample // 8)


def write_wav_header_memory(
    dst_addr: Int,
    dst_cap: Int,
    sample_rate: Int,
    channels: Int,
    bits_per_sample: Int,
    data_bytes: Int,
) -> Int:
    """Writes a standard 44-byte RIFF/WAVE header into caller-owned memory. Returns 44 or negative error."""
    if dst_addr == 0 or dst_cap < WAV_HEADER_SIZE:
        return Int(PHX_AUD_ERR_CAPACITY)
    if sample_rate <= 0 or channels <= 0 or (bits_per_sample != 16 and bits_per_sample != 32):
        return Int(PHX_AUD_ERR_INVALID)
    var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst_addr)
    var fmt_code: UInt16 = 3 if bits_per_sample == 32 else 1
    var block_align = UInt16(channels * (bits_per_sample // 8))
    var byte_rate = UInt32(sample_rate * Int(block_align))

    dst[unsafe_offset=0] = 0x52
    dst[unsafe_offset=1] = 0x49
    dst[unsafe_offset=2] = 0x46
    dst[unsafe_offset=3] = 0x46
    _wr_u32_le(dst, 4, UInt32(36 + data_bytes))
    dst[unsafe_offset=8] = 0x57
    dst[unsafe_offset=9] = 0x41
    dst[unsafe_offset=10] = 0x56
    dst[unsafe_offset=11] = 0x45
    dst[unsafe_offset=12] = 0x66
    dst[unsafe_offset=13] = 0x6D
    dst[unsafe_offset=14] = 0x74
    dst[unsafe_offset=15] = 0x20
    _wr_u32_le(dst, 16, 16)
    _wr_u16_le(dst, 20, fmt_code)
    _wr_u16_le(dst, 22, UInt16(channels))
    _wr_u32_le(dst, 24, UInt32(sample_rate))
    _wr_u32_le(dst, 28, byte_rate)
    _wr_u16_le(dst, 32, block_align)
    _wr_u16_le(dst, 34, UInt16(bits_per_sample))
    dst[unsafe_offset=36] = 0x64
    dst[unsafe_offset=37] = 0x61
    dst[unsafe_offset=38] = 0x74
    dst[unsafe_offset=39] = 0x61
    _wr_u32_le(dst, 40, UInt32(data_bytes))
    return WAV_HEADER_SIZE


def encode_wav_f32_to_memory(
    src_f32_addr: Int,
    num_frames: Int,
    channels: Int,
    sample_rate: Int,
    bits_per_sample: Int,
    dst_addr: Int,
    dst_cap: Int,
) -> Int:
    """Encodes interleaved Float32 samples into a WAV buffer in memory. Returns bytes written or < 0."""
    if num_frames < 0 or channels <= 0 or src_f32_addr == 0 or dst_addr == 0:
        return Int(PHX_AUD_ERR_INVALID)
    var total_samples = num_frames * channels
    var data_bytes = total_samples * (bits_per_sample // 8)
    var need = WAV_HEADER_SIZE + data_bytes
    if dst_cap < need:
        return Int(PHX_AUD_ERR_CAPACITY)

    var hrc = write_wav_header_memory(
        dst_addr, dst_cap, sample_rate, channels, bits_per_sample, data_bytes
    )
    if hrc < 0:
        return hrc
    var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_f32_addr)
    var payload_addr = dst_addr + WAV_HEADER_SIZE

    if bits_per_sample == 32:
        var dst32 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=payload_addr)
        var i = 0
        while i + 8 <= total_samples:
            dst32.unsafe_offset(i).unsafe_store(src.unsafe_offset(i).unsafe_load[width=8]())
            i += 8
        while i < total_samples:
            dst32[unsafe_offset=i] = src[unsafe_offset=i]
            i += 1
    else:
        var dst16 = Pointer[Int16, MutUntrackedOrigin](unsafe_from_address=payload_addr)
        for i in range(total_samples):
            var v = src[unsafe_offset=i]
            if v > 1.0:
                v = 1.0
            elif v < -1.0:
                v = -1.0
            var scaled = Int(v * Float32(32767.0) + (Float32(0.5) if v >= 0.0 else Float32(-0.5)))
            if scaled > 32767:
                scaled = 32767
            elif scaled < -32768:
                scaled = -32768
            dst16[unsafe_offset=i] = Int16(scaled)

    return need
