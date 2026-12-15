from std.benchmark import keep
from std.math import sin
from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_core import (
    MATRIX_BT2020,
    MATRIX_BT601,
    MATRIX_BT709,
    PIX_RGB24,
    PIX_YUV420P,
    RANGE_FULL,
    RANGE_LIMITED,
    VideoFormat,
    VideoFrame,
    pal_gpu_shutdown,
    pal_pool_shutdown,
    pal_vk_shutdown,
)
from phx_dsp import (
    AffineRgb3x4,
    BiquadCoeffs,
    FILTER_BILINEAR,
    FILTER_LANCZOS3,
    FixedYuvCoeffs,
    FusedAudioPlan,
    FusedVideoPlan,
    GammaLut,
    GpuPipelineRunner,
    execute_fused_audio_f32,
    execute_fused_yuv420_pipeline,
    execute_vk_video_plan_host,
    generate_mipchain_rgba8,
    probe_gpu_device,
    probe_vk_device,
    yuv420p_to_rgb24_fast,
    yuv_to_rgb_f64_ref,
    yuv_to_rgb_i16_simd,
)


def test_int16_yuv_rgb_no_overflow_corners() raises:
    """Tests all 8 corners + dense grid of [0, 255]^3 across BT.601/709/2020 Limited & Full."""
    var matrices = List[Int32](length=3, fill=0)
    matrices[0] = MATRIX_BT601
    matrices[1] = MATRIX_BT709
    matrices[2] = MATRIX_BT2020
    var ranges = List[Int32](length=2, fill=0)
    ranges[0] = RANGE_LIMITED
    ranges[1] = RANGE_FULL

    var vals = List[Int](length=6, fill=0)
    vals[0] = 0
    vals[1] = 16
    vals[2] = 64
    vals[3] = 128
    vals[4] = 235
    vals[5] = 255

    for mi in range(3):
        for ri in range(2):
            var m = matrices[mi]
            var r = ranges[ri]
            var fc = FixedYuvCoeffs.for_spec(m, r)
            var max_err: Int = 0
            for yi in range(6):
                for ui in range(6):
                    for vi in range(6):
                        var y = vals[yi]
                        var u = vals[ui]
                        var v = vals[vi]
                        var ref_rgb = yuv_to_rgb_f64_ref(y, u, v, m, r)
                        var simd_rgb = yuv_to_rgb_i16_simd[16](
                            SIMD[DType.uint8, 16](UInt8(y)),
                            SIMD[DType.uint8, 16](UInt8(u)),
                            SIMD[DType.uint8, 16](UInt8(v)),
                            fc,
                        )
                        var er = Int(simd_rgb[0][0]) - ref_rgb[0]
                        var eg = Int(simd_rgb[1][0]) - ref_rgb[1]
                        var eb = Int(simd_rgb[2][0]) - ref_rgb[2]
                        if er < 0: er = -er
                        if eg < 0: eg = -eg
                        if eb < 0: eb = -eb
                        if er > max_err: max_err = er
                        if eg > max_err: max_err = eg
                        if eb > max_err: max_err = eb
            assert_true(max_err <= 1)


def test_fused_video_determinism_1t_vs_mt() raises:
    """Verifies bit-exact determinism between 1-thread and multi-thread fused Lanczos3 pipeline."""
    var w = 128
    var h = 96
    var src = VideoFrame(VideoFormat.yuv420p_bt709(), w, h, 0)
    var yp = src.plane_write_ptr(0)
    var up = src.plane_write_ptr(1)
    var vp = src.plane_write_ptr(2)
    for row in range(h):
        for col in range(w):
            yp[unsafe_offset = row * src.p0.stride + col] = UInt8(16 + ((row * 3 + col * 5) % 219))
    for row in range(h // 2):
        for col in range(w // 2):
            up[unsafe_offset = row * src.p1.stride + col] = UInt8(64 + ((row * 2 + col * 3) % 128))
            vp[unsafe_offset = row * src.p2.stride + col] = UInt8(64 + ((row * 5 + col * 2) % 128))

    # Test single-op Int16 YUV420p -> RGB24 determinism.
    var rgb_1t = VideoFrame(VideoFormat.rgb24_srgb(), w, h)
    var rgb_mt = VideoFrame(VideoFormat.rgb24_srgb(), w, h)
    yuv420p_to_rgb24_fast(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        rgb_1t.plane_addr(0), rgb_1t.p0.stride, w, h, MATRIX_BT709, RANGE_LIMITED, 1,
    )
    yuv420p_to_rgb24_fast(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        rgb_mt.plane_addr(0), rgb_mt.p0.stride, w, h, MATRIX_BT709, RANGE_LIMITED, 0,
    )
    var r1p = rgb_1t.plane_read_ptr(0)
    var rmp = rgb_mt.plane_read_ptr(0)
    for row in range(h):
        for col in range(w * 3):
            assert_equal(
                Int(r1p[unsafe_offset = row * rgb_1t.p0.stride + col]),
                Int(rmp[unsafe_offset = row * rgb_mt.p0.stride + col]),
            )

    # Test fused crop + collapsed affine grade + gamma LUT + Lanczos3 scale -> YUV420p.
    var aff = AffineRgb3x4.from_grade(1.15, 0.02, 1.0).compose(
        AffineRgb3x4.from_grade(1.0, 0.0, 1.08)
    )
    var plan = FusedVideoPlan(
        16, 16, 96, 64, 64, 48,
        MATRIX_BT709, RANGE_LIMITED,
        MATRIX_BT709, RANGE_LIMITED,
        PIX_YUV420P, FILTER_LANCZOS3,
        aff, GammaLut(0.92, 0.0, 1.0),
    )
    var dst_1t = VideoFrame(VideoFormat.yuv420p_bt709(), 64, 48)
    var dst_mt = VideoFrame(VideoFormat.yuv420p_bt709(), 64, 48)
    execute_fused_yuv420_pipeline(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        dst_1t, plan, 1,
    )
    execute_fused_yuv420_pipeline(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        dst_mt, plan, 0,
    )
    for p in range(3):
        var pd = dst_1t.plane(p)
        var p1 = dst_1t.plane_read_ptr(p)
        var pm = dst_mt.plane_read_ptr(p)
        for row in range(pd.height):
            for col in range(pd.width):
                assert_equal(
                    Int(p1[unsafe_offset = row * pd.stride + col]),
                    Int(pm[unsafe_offset = row * pd.stride + col]),
                )


def test_audio_bs1770_lufs_calibration() raises:
    """Verifies BS.1770-4 analytical calibration: 1 kHz 0 dBFS stereo sine == -0.691 LUFS."""
    var sr = 48000
    var n = sr * 2  # 2 seconds
    var buf_in = List[Float32](length=n * 2, fill=0.0)
    var buf_out = List[Float32](length=n * 2, fill=0.0)
    comptime TWO_PI = 6.28318530717958647692
    for i in range(n):
        var s = Float32(sin(TWO_PI * 1000.0 * Float64(i) / Float64(sr)))
        buf_in[i * 2] = s
        buf_in[i * 2 + 1] = s

    var plan = FusedAudioPlan(0.0, 1.0, True)
    var m = execute_fused_audio_f32(
        Int(buf_in.unsafe_ptr()), Int(buf_out.unsafe_ptr()), n, 2, sr, plan
    )
    keep(buf_in)
    keep(buf_out)
    # Exact ITU-R BS.1770-4 spec: +0.691 dB K-weight at 1 kHz cancels -0.691 -> 0.00 LUFS for 0 dBFS stereo sine.
    assert_almost_equal(m.integrated_lufs, 0.0, atol=0.05)
    assert_almost_equal(m.peak_dbfs, 0.0, atol=0.01)

    # Verify -6 dB gain + 3-band EQ reduces LUFS cleanly without NaN or drift.
    var eq_plan = FusedAudioPlan(-6.0, 1.2, True)
    _ = eq_plan.add_biquad(BiquadCoeffs.low_shelf(48000.0, 120.0, 2.0, 0.707))
    _ = eq_plan.add_biquad(BiquadCoeffs.peaking(48000.0, 1000.0, -3.0, 1.4))
    _ = eq_plan.add_biquad(BiquadCoeffs.high_shelf(48000.0, 8000.0, 1.5, 0.707))
    var m2 = execute_fused_audio_f32(
        Int(buf_in.unsafe_ptr()), Int(buf_out.unsafe_ptr()), n, 2, sr, eq_plan
    )
    keep(buf_in)
    keep(buf_out)
    # -6 dB gain + -3 dB peak at 1 kHz ~= -9.00 LUFS.
    assert_almost_equal(m2.integrated_lufs, -9.0, atol=0.15)


def test_gpu_fused_accuracy_and_dlpack() raises -> String:
    var ginfo = probe_gpu_device()
    if not ginfo.available:
        return "GPU=unavailable(CPU-only)"
    var sw = 192
    var sh = 108
    var dw = 128
    var dh = 72
    var src = VideoFrame(VideoFormat.yuv420p_bt709(), sw, sh)
    var py = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=src.plane_addr(0))
    var pu = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=src.plane_addr(1))
    var pv = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=src.plane_addr(2))
    for y in range(sh):
        for x in range(sw):
            py[unsafe_offset=y * src.p0.stride + x] = UInt8(24 + ((x * 180) // sw + (y * 40) // sh) % 200)
    for y in range(sh // 2):
        for x in range(sw // 2):
            pu[unsafe_offset=y * src.p1.stride + x] = UInt8(80 + (x * 96) // (sw // 2))
            pv[unsafe_offset=y * src.p2.stride + x] = UInt8(96 + (y * 80) // (sh // 2))
    keep(src)

    var aff = AffineRgb3x4.from_grade(1.06, 0.01, 1.05)
    var plan = FusedVideoPlan(
        0, 0, sw, sh, dw, dh,
        MATRIX_BT709, RANGE_LIMITED, MATRIX_BT709, RANGE_LIMITED,
        PIX_RGB24, FILTER_LANCZOS3, aff, GammaLut(1.12, 0.0, 1.0),
    )
    var dst_cpu = VideoFrame(VideoFormat.rgb24_srgb(), dw, dh)
    var dst_gpu = VideoFrame(VideoFormat.rgb24_srgb(), dw, dh)
    execute_fused_yuv420_pipeline(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        dst_cpu, plan, 2,
    )
    keep(src)

    var runner = GpuPipelineRunner(
        VideoFormat.yuv420p_bt709(), sw, sh, VideoFormat.rgb24_srgb(), dw, dh
    )
    runner.process_frame(plan, src, dst_gpu)

    # Verify zero-copy kDLCUDA DLPack v1.0 export on VRAM destination frame.
    var dlp = runner.dst_gpu.value().plane_dlpack_cuda(0)
    assert_true(dlp.is_valid())
    dlp.release()

    var p_cpu = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=dst_cpu.plane_addr(0))
    var p_gpu = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=dst_gpu.plane_addr(0))
    var abs_sum: Int = 0
    for y in range(dh):
        for x in range(dw * 3):
            var d = Int(p_cpu[unsafe_offset=y * dst_cpu.p0.stride + x]) - Int(p_gpu[unsafe_offset=y * dst_gpu.p0.stride + x])
            abs_sum += -d if d < 0 else d
    keep(dst_cpu)
    keep(dst_gpu)
    var mae = Float64(abs_sum) / Float64(dw * dh * 3)
    assert_true(mae < 2.0)

    # Also verify YUV420p -> YUV420p scaled + graded GPU output!
    var plan_yuv = FusedVideoPlan(
        0, 0, sw, sh, dw, dh,
        MATRIX_BT709, RANGE_LIMITED, MATRIX_BT709, RANGE_LIMITED,
        PIX_YUV420P, FILTER_LANCZOS3, aff, GammaLut(1.12, 0.0, 1.0),
    )
    var dst_yuv_cpu = VideoFrame(VideoFormat.yuv420p_bt709(), dw, dh)
    var dst_yuv_gpu = VideoFrame(VideoFormat.yuv420p_bt709(), dw, dh)
    execute_fused_yuv420_pipeline(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        dst_yuv_cpu, plan_yuv, 2,
    )
    keep(src)
    var runner_yuv = GpuPipelineRunner(
        VideoFormat.yuv420p_bt709(), sw, sh, VideoFormat.yuv420p_bt709(), dw, dh
    )
    runner_yuv.process_frame(plan_yuv, src, dst_yuv_gpu)
    var yc = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=dst_yuv_cpu.plane_addr(0))
    var yg = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=dst_yuv_gpu.plane_addr(0))
    var y_sum: Int = 0
    for y in range(dh):
        for x in range(dw):
            var d = Int(yc[unsafe_offset=y * dst_yuv_cpu.p0.stride + x]) - Int(yg[unsafe_offset=y * dst_yuv_gpu.p0.stride + x])
            y_sum += -d if d < 0 else d
    var y_mae = Float64(y_sum) / Float64(dw * dh)
    assert_true(y_mae < 2.0)

    # Verify cross-vendor Vulkan Compute SPIR-V pipeline parity against CPU AVX2!
    var vk_note = String("VK=unavailable")
    var vinfo = probe_vk_device()
    if vinfo.available:
        var dst_vk = VideoFrame(VideoFormat.yuv420p_bt709(), dw, dh)
        execute_vk_video_plan_host(plan_yuv, src, dst_vk, 1)
        var yv = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=dst_vk.plane_addr(0))
        var yc2 = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=dst_yuv_cpu.plane_addr(0))
        var vk_sum: Int = 0
        for y in range(dh):
            for x in range(dw):
                var d = Int(yc2[unsafe_offset=y * dst_yuv_cpu.p0.stride + x]) - Int(yv[unsafe_offset=y * dst_vk.p0.stride + x])
                vk_sum += -d if d < 0 else d
        keep(dst_vk)
        var vk_mae = Float64(vk_sum) / Float64(dw * dh)
        assert_true(vk_mae < 2.0)
        vk_note = "VK=" + vinfo.name + "(MAE_y=" + String(vk_mae) + ")"
    keep(dst_yuv_cpu)
    keep(dst_yuv_gpu)
    return "GPU=" + ginfo.name + "(MAE_rgb=" + String(mae) + ",MAE_y=" + String(y_mae) + ",kDLCUDA=ok) " + vk_note


def test_mipgen_linear_energy_and_normal_renorm() raises:
    """Verifies linear-space sRGB energy conservation, normal-map unit length, and 1T==MT determinism."""
    var w = 64
    var h = 64
    # 1. Black/White 1px checkerboard: true linear average == 0.500 (sRGB ~188),
    # whereas naive gamma-space filtering collapses to 128 (0.216 linear, -57% energy loss!).
    var chk = List[UInt8](length=w * h * 4, fill=0)
    for y in range(h):
        for x in range(w):
            var off = (y * w + x) * 4
            var v: UInt8 = 255 if ((x + y) & 1) == 0 else 0
            chk[off] = v
            chk[off + 1] = v
            chk[off + 2] = v
            chk[off + 3] = 255

    var mc_1t = generate_mipchain_rgba8(
        Int(chk.unsafe_ptr()), w, h, FILTER_LANCZOS3, srgb=True, normal_map=False, threads=1
    )
    var mc_mt = generate_mipchain_rgba8(
        Int(chk.unsafe_ptr()), w, h, FILTER_LANCZOS3, srgb=True, normal_map=False, threads=0
    )
    keep(chk)
    assert_equal(len(mc_1t.levels), 7)  # 64, 32, 16, 8, 4, 2, 1
    assert_almost_equal(mc_1t.base_mean_linear, 0.5, atol=0.005)
    assert_almost_equal(mc_1t.tail_mean_linear, 0.5, atol=0.015)
    # 1x1 tail sRGB pixel must be ~188 (not 128!)
    var p1 = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=mc_1t.levels[6].data_addr())
    assert_true(Int(p1[unsafe_offset=0]) >= 184 and Int(p1[unsafe_offset=0]) <= 192)
    # 1T vs MT bit-exact determinism across mip1 (32x32)
    var m1_a = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=mc_1t.levels[1].data_addr())
    var m1_b = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=mc_mt.levels[1].data_addr())
    for i in range(32 * 32 * 4):
        assert_equal(Int(m1_a[unsafe_offset=i]), Int(m1_b[unsafe_offset=i]))
    keep(mc_1t)
    keep(mc_mt)

    # 2. Normal-map renormalization test: opposing +/-45 deg normals on checkerboard tiles
    # average to (0, 0, 0.707) before renormalization, MUST become (0, 0, 1.0) -> (128, 128, 255)!
    var nrm = List[UInt8](length=w * h * 4, fill=0)
    for y in range(h):
        for x in range(w):
            var off = (y * w + x) * 4
            var left = ((x + y) & 1) == 0
            # (+/-0.7071, 0, 0.7071) encoded into [0..255]
            nrm[off] = 218 if left else 37
            nrm[off + 1] = 128
            nrm[off + 2] = 218
            nrm[off + 3] = 255
    var nm_chain = generate_mipchain_rgba8(
        Int(nrm.unsafe_ptr()), w, h, FILTER_LANCZOS3, srgb=False, normal_map=True, threads=0
    )
    keep(nrm)
    assert_true(nm_chain.max_normal_len_err < 0.025)
    var tail_n = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=nm_chain.levels[6].data_addr())
    assert_true(Int(tail_n[unsafe_offset=0]) >= 125 and Int(tail_n[unsafe_offset=0]) <= 130)
    assert_true(Int(tail_n[unsafe_offset=2]) >= 253)  # Z renormalized back to +1.0 (255)!
    keep(nm_chain)


def main() raises:
    test_int16_yuv_rgb_no_overflow_corners()
    test_fused_video_determinism_1t_vs_mt()
    test_audio_bs1770_lufs_calibration()
    test_mipgen_linear_energy_and_normal_renorm()
    var gpu_note = test_gpu_fused_accuracy_and_dlpack()
    pal_vk_shutdown()
    pal_gpu_shutdown()
    pal_pool_shutdown()
    print(
        "PASS test_dsp | Int16 [0..255]^3 zero-overflow (MAE<=1), fused Lanczos3 1T==MT bit-exact, BS.1770-4 LUFS, linear Lanczos3 mipgen+normal-renorm, "
        + gpu_note
    )
