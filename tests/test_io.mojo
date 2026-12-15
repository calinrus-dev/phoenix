from std.benchmark import keep
from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_core import (
    BufferRef,
    CHROMA_LEFT,
    Packet,
    RANGE_LIMITED,
    Rational64,
    SAMPLE_F32_INTERLEAVED,
    VideoFormat,
    VideoFrame,
)
from phx_io import (
    BitReader,
    BitWriter,
    IvfReader,
    IvfWriter,
    WavReader,
    Y4mReader,
    Y4mWriter,
    probe_mp4_buffer,
    write_wav_file,
)


def test_bitstream_primitives() raises:
    var bw = BitWriter(32)
    bw.write_bits(0b10110, 5)
    bw.write_bits(0b11001101, 8)
    bw.align_zero()
    bw.write_leb128(300)
    bw.write_u32_be(0xDEADBEEF)

    var br = BitReader(bw.data_addr(), bw.byte_len())
    assert_equal(br.read_bits(5), 0b10110)
    assert_equal(br.read_bits(8), 0b11001101)
    assert_equal(br.read_leb128(), 300)
    assert_equal(br.read_bits(32), 0xDEADBEEF)

    # Bounds-check safety on truncated read.
    var truncated = False
    try:
        _ = br.read_bits(8)
    except:
        truncated = True
    assert_true(truncated)
    keep(bw)


def test_y4m_roundtrip() raises:
    var path = "/tmp/phx_test_io.y4m"
    var f = VideoFrame(VideoFormat.yuv420p_bt709(), 32, 16, 0, Rational64(1, 30), True)
    var yptr = f.plane_write_ptr(0)
    for r in range(16):
        for c in range(32):
            yptr[unsafe_offset = r * f.p0.stride + c] = UInt8(16 + ((r * 7 + c * 3) & 127))

    var w = Y4mWriter(path, 32, 16, Rational64(30, 1), RANGE_LIMITED, CHROMA_LEFT)
    w.write_frame(f)
    w.write_frame(f)
    w.close()

    var rd = Y4mReader(path)
    assert_equal(rd.info.width, 32)
    assert_equal(rd.info.height, 16)
    assert_equal(rd.info.frame_count, 2)
    var view0 = rd.next_frame_view().value()
    var p0 = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=view0.y_addr)
    assert_equal(Int(p0[unsafe_offset = 5 * 32 + 7]), 16 + ((5 * 7 + 7 * 3) & 127))


def test_wav_roundtrip() raises:
    var path = "/tmp/phx_test_io.wav"
    var samples = List[Float32](length=64, fill=0.0)
    for i in range(64):
        samples[i] = Float32(i - 32) * 0.015625
    write_wav_file(path, 48000, 2, SAMPLE_F32_INTERLEAVED, Int(samples.unsafe_ptr()), 64 * 4)
    keep(samples)

    var rd = WavReader(path)
    assert_equal(rd.info.sample_rate, 48000)
    assert_equal(rd.info.channels, 2)
    assert_equal(rd.info.num_frames, 32)
    var af = rd.read_all_f32_interleaved()
    assert_almost_equal(Float64(af.f32_ptr()[unsafe_offset=0]), -0.5, atol=1e-6)
    assert_almost_equal(Float64(af.f32_ptr()[unsafe_offset=63]), 31.0 * 0.015625, atol=1e-6)


def test_ivf_roundtrip() raises:
    var path = "/tmp/phx_test_io.ivf"
    var buf = BufferRef(16, 64, True)
    buf.write_ptr()[unsafe_offset=0] = 0x12
    buf.write_ptr()[unsafe_offset=15] = 0xAB
    var pkt = Packet(buf^, 16, pts=42, dts=42, timebase=Rational64(1, 30))

    var w = IvfWriter(path, "AV02", 1920, 1080, Rational64(1, 30), 1)
    w.write_packet(pkt)
    w.close()

    var rd = IvfReader(path)
    assert_equal(rd.info.fourcc, "AV02")
    assert_equal(rd.info.width, 1920)
    assert_equal(rd.info.height, 1080)
    var opt_pkt = rd.next_packet()
    var out_pkt = opt_pkt.take()
    assert_equal(out_pkt.pts, 42)
    assert_equal(out_pkt.byte_len, 16)
    assert_equal(Int(out_pkt.payload.read_ptr()[unsafe_offset=15]), 0xAB)


def test_mp4_probe_synthetic() raises:
    # Build minimal spec-compliant MP4: ftyp + moov(mvhd + trak(tkhd, mdia(mdhd, hdlr, minf(stbl(stsd)))))
    var stsd = BitWriter(32)
    stsd.write_u32_be(32)
    stsd.write_ascii("stsd")
    stsd.write_u32_be(0)  # version+flags
    stsd.write_u32_be(1)  # entry_count
    stsd.write_u32_be(16)  # entry size
    stsd.write_ascii("av02")  # AV2 codec fourcc
    stsd.write_u32_be(0)
    stsd.write_u32_be(0)

    var hdlr = BitWriter(24)
    hdlr.write_u32_be(24)
    hdlr.write_ascii("hdlr")
    hdlr.write_u32_be(0)
    hdlr.write_u32_be(0)
    hdlr.write_ascii("vide")
    hdlr.write_u32_be(0)

    var mdhd = BitWriter(32)
    mdhd.write_u32_be(32)
    mdhd.write_ascii("mdhd")
    mdhd.write_u32_be(0)  # v0
    mdhd.write_u32_be(0)
    mdhd.write_u32_be(0)
    mdhd.write_u32_be(90000)  # timescale
    mdhd.write_u32_be(180000)  # duration = 2s
    mdhd.write_u32_be(0)

    var stbl_sz = 8 + stsd.byte_len()
    var minf_sz = 8 + stbl_sz
    var mdia_sz = 8 + mdhd.byte_len() + hdlr.byte_len() + minf_sz
    var trak_sz = 8 + mdia_sz
    var mvhd_sz = 32
    var moov_sz = 8 + mvhd_sz + trak_sz

    var mp4 = BitWriter(256)
    mp4.write_u32_be(20)
    mp4.write_ascii("ftyp")
    mp4.write_ascii("isom")
    mp4.write_u32_be(512)
    mp4.write_ascii("av02")

    mp4.write_u32_be(UInt32(moov_sz))
    mp4.write_ascii("moov")

    mp4.write_u32_be(UInt32(mvhd_sz))
    mp4.write_ascii("mvhd")
    mp4.write_u32_be(0)
    mp4.write_u32_be(0)
    mp4.write_u32_be(0)
    mp4.write_u32_be(1000)
    mp4.write_u32_be(2500)
    mp4.write_u32_be(0)

    mp4.write_u32_be(UInt32(trak_sz))
    mp4.write_ascii("trak")
    mp4.write_u32_be(UInt32(mdia_sz))
    mp4.write_ascii("mdia")
    for i in range(mdhd.byte_len()):
        mp4.write_u8(mdhd.buf[i])
    for i in range(hdlr.byte_len()):
        mp4.write_u8(hdlr.buf[i])
    mp4.write_u32_be(UInt32(minf_sz))
    mp4.write_ascii("minf")
    mp4.write_u32_be(UInt32(stbl_sz))
    mp4.write_ascii("stbl")
    for i in range(stsd.byte_len()):
        mp4.write_u8(stsd.buf[i])

    var res = probe_mp4_buffer(mp4.data_addr(), mp4.byte_len())
    keep(mp4)
    assert_equal(res.major_brand, "isom")
    assert_almost_equal(res.duration_seconds(), 2.5, atol=1e-6)
    assert_equal(len(res.tracks), 1)
    assert_equal(res.tracks[0].handler, "vide")
    assert_equal(res.tracks[0].codec_fourcc, "av02")
    assert_equal(Int(res.tracks[0].timescale), 90000)


def main() raises:
    test_bitstream_primitives()
    test_y4m_roundtrip()
    test_wav_roundtrip()
    test_ivf_roundtrip()
    test_mp4_probe_synthetic()
    print("PASS test_io | BitReader/Writer, Y4M zero-copy, WAV PCM/F32, IVF, ISOBMFF/MP4 probe")
