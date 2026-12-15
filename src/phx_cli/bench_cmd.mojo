"""Built-in CPU + CUDA/NVRTC + Cross-Vendor Vulkan Compute steady-state micro-benchmark (`phoenix bench`)."""

from std.benchmark import keep
from std.math import sin
from phx_core import (
    PIX_RGB24,
    PIX_YUV420P,
    RANGE_LIMITED,
    VideoFormat,
    VideoFrame,
    pal_cpu_count,
    pal_time_ns,
)
from phx_dsp import (
    AffineRgb3x4,
    BiquadCoeffs,
    FILTER_BILINEAR,
    FILTER_LANCZOS3,
    FusedAudioPlan,
    FusedVideoPlan,
    GammaLut,
    GpuVideoFrame,
    execute_fused_audio_f32,
    execute_fused_yuv420_pipeline,
    execute_gpu_fused_vram,
    execute_vk_video_plan_host,
    gpu_init_device,
    gpu_sync_stream,
    probe_gpu_device,
    probe_vk_device,
    yuv420p_to_rgb24_fast,
)


def cmd_bench(threads: Int, frames: Int, run_gpu: Bool = False) raises:
    print(
        "Phoenix Built-In Steady-State Micro-Benchmark | logical_cpus="
        + String(pal_cpu_count())
        + " requested_threads="
        + String(threads)
    )

    # 1) 1080p YUV420p -> RGB24 (Int16 AVX2)
    var w = 1920
    var h = 1080
    var src = VideoFrame(VideoFormat.yuv420p_bt709(), w, h, 0)
    var yp = src.plane_write_ptr(0)
    var up = src.plane_write_ptr(1)
    var vp = src.plane_write_ptr(2)
    for r in range(h):
        for c in range(w):
            yp[unsafe_offset = r * src.p0.stride + c] = UInt8(16 + ((r + c) % 219))
    for r in range(h // 2):
        for c in range(w // 2):
            up[unsafe_offset = r * src.p1.stride + c] = UInt8(64 + ((r + c) & 127))
            vp[unsafe_offset = r * src.p2.stride + c] = UInt8(64 + ((r * 2 + c) & 127))

    var rgb = VideoFrame(VideoFormat.rgb24_srgb(), w, h)
    yuv420p_to_rgb24_fast(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        rgb.plane_addr(0), rgb.p0.stride, w, h, 2, RANGE_LIMITED, threads,
    )
    var t0 = pal_time_ns()
    for _ in range(frames):
        yuv420p_to_rgb24_fast(
            src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
            rgb.plane_addr(0), rgb.p0.stride, w, h, 2, RANGE_LIMITED, threads,
        )
    keep(rgb)
    var dt1 = Float64(pal_time_ns() - t0) / 1e6
    var fps1 = Float64(frames) * 1000.0 / dt1
    print(
        "  [video_i16_yuv2rgb_1080p] frames=" + String(frames)
        + " ms=" + String(dt1) + " fps=" + String(fps1)
        + " mpix_s=" + String(fps1 * Float64(w * h) / 1e6)
    )

    # 2) Fused 1080p crop -> grade + gamma -> Lanczos3 960x540 -> YUV420p
    var aff = AffineRgb3x4.from_grade(1.15, 0.02, 1.08)
    var vplan = FusedVideoPlan(
        160, 90, 1600, 900, 960, 540, 2, RANGE_LIMITED, 2, RANGE_LIMITED,
        PIX_YUV420P, FILTER_LANCZOS3, aff, GammaLut(0.92, 0.0, 1.0),
    )
    var dst_yuv = VideoFrame(VideoFormat.yuv420p_bt709(), 960, 540)
    execute_fused_yuv420_pipeline(
        src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
        dst_yuv, vplan, threads,
    )
    var t1 = pal_time_ns()
    for _ in range(frames):
        execute_fused_yuv420_pipeline(
            src.plane_addr(0), src.p0.stride, src.plane_addr(1), src.plane_addr(2), src.p1.stride,
            dst_yuv, vplan, threads,
        )
    var dt2 = Float64(pal_time_ns() - t1) / 1e6
    var fps2 = Float64(frames) * 1000.0 / dt2
    print(
        "  [video_fused_lanczos3_1080p] frames=" + String(frames)
        + " ms=" + String(dt2) + " fps=" + String(fps2)
        + " mpix_s=" + String(fps2 * Float64(1600 * 900) / 1e6)
    )

    # 3) Audio 60s Stereo 48kHz Fused Gain + 3-Band Float64 EQ + Width + BS.1770-4 LUFS
    var n_aud = 48000 * 60
    var ain = List[Float32](length=n_aud * 2, fill=0.0)
    var aout = List[Float32](length=n_aud * 2, fill=0.0)
    for i in range(n_aud):
        var s = Float32(0.4 * sin(6.283185307179586 * 440.0 * Float64(i) / 48000.0))
        ain[i * 2] = s
        ain[i * 2 + 1] = s
    var aplan = FusedAudioPlan(-1.5, 1.15, True)
    _ = aplan.add_biquad(BiquadCoeffs.low_shelf(48000.0, 120.0, 2.0, 0.707))
    _ = aplan.add_biquad(BiquadCoeffs.peaking(48000.0, 1000.0, -1.5, 1.4))
    _ = aplan.add_biquad(BiquadCoeffs.high_shelf(48000.0, 8000.0, 1.5, 0.707))

    var t2 = pal_time_ns()
    var am = execute_fused_audio_f32(
        Int(ain.unsafe_ptr()), Int(aout.unsafe_ptr()), n_aud, 2, 48000, aplan
    )
    keep(ain)
    keep(aout)
    var dt3 = Float64(pal_time_ns() - t2) / 1e6
    print(
        "  [audio_fused_3eq_lufs_60s] ms=" + String(dt3)
        + " x_realtime=" + String(60000.0 / dt3)
        + " lufs=" + String(am.integrated_lufs)
    )

    if run_gpu:
        var grade_only = FusedVideoPlan(
            0, 0, w, h, w, h, 2, RANGE_LIMITED, 2, RANGE_LIMITED,
            PIX_RGB24, FILTER_BILINEAR, aff, GammaLut(0.92, 0.0, 1.0),
        )
        var ginfo = probe_gpu_device()
        if ginfo.available:
            print("  CUDA Device:   " + ginfo.describe())
            gpu_init_device(0)
            var g_src = GpuVideoFrame(VideoFormat.yuv420p_bt709(), w, h)
            var g_dst_yuv = GpuVideoFrame(VideoFormat.yuv420p_bt709(), 960, 540)
            var g_dst_rgb = GpuVideoFrame(VideoFormat.rgb24_srgb(), w, h)
            g_src.upload_from_host(src)
            gpu_sync_stream()
            execute_gpu_fused_vram(vplan, g_src, g_dst_yuv)
            execute_gpu_fused_vram(grade_only, g_src, g_dst_rgb)
            gpu_sync_stream()

            var tg0 = pal_time_ns()
            for _ in range(frames):
                execute_gpu_fused_vram(vplan, g_src, g_dst_yuv)
            gpu_sync_stream()
            var dg_vram_l3 = Float64(pal_time_ns() - tg0) / 1e6
            var fps_g1 = Float64(frames) * 1000.0 / dg_vram_l3
            print(
                "  [gpu_vram_fused_lanczos3_1080p] frames=" + String(frames)
                + " ms=" + String(dg_vram_l3) + " fps=" + String(fps_g1)
                + " mpix_s=" + String(fps_g1 * Float64(1600 * 900) / 1e6)
            )

            var tg1 = pal_time_ns()
            for _ in range(frames):
                execute_gpu_fused_vram(grade_only, g_src, g_dst_rgb)
            gpu_sync_stream()
            var dg_vram_gr = Float64(pal_time_ns() - tg1) / 1e6
            var fps_g2 = Float64(frames) * 1000.0 / dg_vram_gr
            print(
                "  [gpu_vram_fused_grade_1080p] frames=" + String(frames)
                + " ms=" + String(dg_vram_gr) + " fps=" + String(fps_g2)
                + " mpix_s=" + String(fps_g2 * Float64(w * h) / 1e6)
            )

            var tg2 = pal_time_ns()
            for _ in range(frames):
                g_src.upload_from_host(src)
                execute_gpu_fused_vram(vplan, g_src, g_dst_yuv)
                g_dst_yuv.download_to_host(dst_yuv)
            var dg_pcie = Float64(pal_time_ns() - tg2) / 1e6
            var fps_g3 = Float64(frames) * 1000.0 / dg_pcie
            print(
                "  [gpu_pcie_roundtrip_lanczos3_1080p] frames=" + String(frames)
                + " ms=" + String(dg_pcie) + " fps=" + String(fps_g3)
            )
        else:
            print("  [cuda_bench] skipped (no CUDA/NVRTC GPU detected)")

        var vinfo = probe_vk_device()
        if vinfo.available:
            print("  Vulkan Device: " + vinfo.describe())
            # Warmup Vulkan SPIR-V pipelines
            execute_vk_video_plan_host(vplan, src, dst_yuv, 1)
            var tv0 = pal_time_ns()
            execute_vk_video_plan_host(vplan, src, dst_yuv, frames)
            var dv_vram = Float64(pal_time_ns() - tv0) / 1e6
            var fps_vk1 = Float64(frames) * 1000.0 / dv_vram
            print(
                "  [vulkan_vram_fused_lanczos3_1080p] frames=" + String(frames)
                + " ms=" + String(dv_vram) + " fps=" + String(fps_vk1)
                + " mpix_s=" + String(fps_vk1 * Float64(1600 * 900) / 1e6)
            )

            var dst_rgb_vk = VideoFrame(VideoFormat.rgb24_srgb(), w, h)
            execute_vk_video_plan_host(grade_only, src, dst_rgb_vk, 1)
            var tv1 = pal_time_ns()
            execute_vk_video_plan_host(grade_only, src, dst_rgb_vk, frames)
            var dv_gr = Float64(pal_time_ns() - tv1) / 1e6
            var fps_vk2 = Float64(frames) * 1000.0 / dv_gr
            print(
                "  [vulkan_vram_fused_grade_1080p] frames=" + String(frames)
                + " ms=" + String(dv_gr) + " fps=" + String(fps_vk2)
                + " mpix_s=" + String(fps_vk2 * Float64(w * h) / 1e6)
            )
            keep(dst_rgb_vk)
        else:
            print("  [vulkan_bench] skipped (no Vulkan Compute GPU detected)")

    keep(src)
    keep(dst_yuv)
