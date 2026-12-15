from std.testing import assert_equal, assert_false, assert_true
from phx_core import (
    AudioFormat,
    AudioFrame,
    BufferRef,
    PKT_FLAG_DISCARDABLE,
    PKT_FLAG_KEYFRAME,
    Packet,
    ROUND_CEIL,
    ROUND_FLOOR,
    ROUND_NEAREST,
    Rational64,
    SAMPLE_F32_PLANAR,
    SIDEDATA_C2PA_MANIFEST,
    SideData,
    TB_48KHZ,
    TB_90KHZ,
    TB_NSEC,
    TB_NTSC_30,
    VideoFormat,
    VideoFrame,
    pal_pool_shutdown,
    rescale_ts,
)


def test_rational_int128_no_overflow() raises:
    var r = Rational64.normalized(30000, 1001)
    assert_equal(r.num, 30000)
    assert_equal(r.den, 1001)
    var r2 = Rational64.normalized(60, 24)
    assert_equal(r2.num, 5)
    assert_equal(r2.den, 2)

    # Large timestamp that overflows Int64 if rescaled naively without Int128.
    var ts_ns: Int64 = 3600 * 1000000000 * 24 * 30  # 30 days in nanoseconds (~2.59e15)
    var pts_90k = rescale_ts(ts_ns, TB_NSEC, TB_90KHZ, ROUND_NEAREST)
    assert_equal(pts_90k, Int64(3600) * 90000 * 24 * 30)

    # Exact rounding modes on 1 frame at 29.97fps -> 48kHz audio samples (1601.6 samples)
    var f_floor = rescale_ts(1, TB_NTSC_30, TB_48KHZ, ROUND_FLOOR)
    var f_near = rescale_ts(1, TB_NTSC_30, TB_48KHZ, ROUND_NEAREST)
    var f_ceil = rescale_ts(1, TB_NTSC_30, TB_48KHZ, ROUND_CEIL)
    assert_equal(f_floor, 1601)
    assert_equal(f_near, 1602)
    assert_equal(f_ceil, 1602)


def test_cow_frame_crop_and_dlpack() raises:
    var fmt = VideoFormat.yuv420p_bt709()
    var frame = VideoFrame(fmt, 64, 48, 9000, TB_90KHZ, True)
    assert_equal(frame.storage.refcount(), 1)
    assert_true((frame.plane_addr(0) & 63) == 0)
    assert_true((frame.plane_addr(1) & 63) == 0)

    var yptr = frame.plane_write_ptr(0)
    yptr[unsafe_offset = 10 * frame.p0.stride + 8] = 213

    # Even zero-copy crop shares storage without allocating.
    var view = frame.crop_view(8, 10, 32, 24)
    assert_equal(frame.storage.refcount(), 2)
    assert_equal(Int(view.plane_read_ptr(0)[unsafe_offset=0]), 213)

    # Odd YUV420p crop must fail to protect chroma subsampling phase.
    var odd_failed = False
    try:
        _ = frame.crop_view(9, 10, 32, 24)
    except:
        odd_failed = True
    assert_true(odd_failed)

    # Copy-on-Write isolates mutation on shared view.
    view.make_writable()
    assert_equal(frame.storage.refcount(), 1)
    assert_equal(view.storage.refcount(), 1)
    view.plane_write_ptr(0)[unsafe_offset=0] = 77
    assert_equal(Int(frame.plane_read_ptr(0)[unsafe_offset = 10 * frame.p0.stride + 8]), 213)

    # Per-plane DLPack v1.0 increments refcount and releases cleanly on drop.
    var dl_y = frame.export_plane_dlpack(0)
    assert_true(dl_y.is_valid())
    assert_equal(frame.storage.refcount(), 2)
    dl_y.release()
    assert_equal(frame.storage.refcount(), 1)

    # SideData bag & MoQ-ready Packet contracts.
    var c2pa_buf = BufferRef(32, 64, True)
    frame.attach_side_data(SideData(SIDEDATA_C2PA_MANIFEST, "c2pa.manifest", c2pa_buf^))
    assert_equal(len(frame.side_data), 1)

    var pkt_buf = BufferRef(128, 64, True)
    var pkt = Packet(
        pkt_buf^,
        128,
        pts=100,
        dts=100,
        duration=3000,
        timebase=TB_90KHZ,
        stream_index=0,
        group_id=7,
        object_id=0,
        flags=PKT_FLAG_KEYFRAME,
    )
    assert_true(pkt.is_keyframe())
    assert_false(pkt.is_discardable())
    assert_equal(pkt.group_id, 7)

    # AudioFrame planar + DLPack export.
    var afmt = AudioFormat(48000, 2, SAMPLE_F32_PLANAR, 0)
    var aframe = AudioFrame(afmt, 1024, 0, TB_48KHZ, True)
    var dl_a = aframe.export_dlpack()
    assert_true(dl_a.is_valid())
    assert_equal(aframe.storage.refcount(), 2)
    dl_a.release()
    assert_equal(aframe.storage.refcount(), 1)


def main() raises:
    test_rational_int128_no_overflow()
    test_cow_frame_crop_and_dlpack()
    pal_pool_shutdown()
    print("PASS test_core | Rational64(Int128), VideoFormat(6-field), CoW, crop_view, DLPack v1.0, MoQ Packet")
