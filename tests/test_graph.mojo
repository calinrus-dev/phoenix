from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_core import AudioFormat, DOMAIN_HOST_LINEAR, PIX_YUV420P, SAMPLE_F32_INTERLEAVED, VideoFormat
from phx_graph import (
    compile_audio_pipeline,
    compile_video_pipeline,
    parse_phx_script,
    parse_pipe_expr,
)


def test_video_fusion_and_domain_gates() raises:
    var expr = (
        "crop(x=160, y=90, w=1600, h=900) "
        "|> to_rgb(matrix=bt709, range=limited) "
        "|> grade(gain=1.15, bias=0.02) "
        "|> grade(contrast=1.08, gamma=0.92) "
        "|> scale(960x540, filter=lanczos3) "
        "|> to_yuv420(matrix=bt709, range=limited)"
    )
    var ops = parse_pipe_expr(expr)
    assert_equal(len(ops), 6)

    var compiled = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 1920, 1080, ops)
    assert_true(compiled.crop_folded_zero_copy)
    assert_equal(compiled.affine_collapsed_count, 2)
    assert_equal(compiled.output_w, 960)
    assert_equal(compiled.output_h, 540)
    assert_equal(compiled.output_format.pixel_format, PIX_YUV420P)
    assert_true(compiled.format_explain().byte_length() > 100)
    assert_true(compiled.format_dot().startswith("digraph"))

    # 1) Reject RGB grade() directly on raw YUV420p (no silent auto-scaler!).
    var bad_yuv = parse_pipe_expr("grade(gain=1.2)")
    var yuv_rejected = False
    try:
        _ = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 640, 360, bad_yuv)
    except:
        yuv_rejected = True
    assert_true(yuv_rejected)

    # 2) Reject odd zero-copy crop on YUV420p (protects chroma phase!).
    var bad_crop = parse_pipe_expr("crop(x=1, y=0, w=320, h=180)")
    var odd_rejected = False
    try:
        _ = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 640, 360, bad_crop)
    except:
        odd_rejected = True
    assert_true(odd_rejected)

    # 3) Reject implicit DeviceGPU -> HostLinear transfer without explicit to_host().
    var bad_domain = parse_pipe_expr("to_device() |> to_rgb(matrix=bt709, range=limited)")
    var dom_rejected = False
    try:
        _ = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 640, 360, bad_domain)
    except:
        dom_rejected = True
    assert_true(dom_rejected)

    # 4) Explicit to_device() |> to_host() succeeds cleanly (CPU ops after to_host).
    var ok_domain = parse_pipe_expr("to_device() |> to_host() |> to_rgb(matrix=bt709, range=limited)")
    var ok_c = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 640, 360, ok_domain)
    assert_true(ok_c.fast_int16_rgb_only)
    assert_true(not ok_c.uses_gpu)

    # 5) Explicit to_device() |> GPU fused ops |> to_host() dispatches to CUDA/NVRTC GPU!
    var gpu_ops = parse_pipe_expr(
        "to_device() |> to_rgb(matrix=bt709, range=limited) |> scale(320x180, filter=lanczos3) |> grade(gain=1.1, gamma=1.1) |> to_host()"
    )
    var gpu_c = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 640, 360, gpu_ops)
    assert_true(gpu_c.uses_gpu)
    assert_equal(gpu_c.output_w, 320)
    assert_equal(gpu_c.output_h, 180)


def test_phx_fanout_dag_and_audio() raises:
    var script = (
        'in src = file("in.y4m")\n'
        "let rgb = src |> crop(x=16, y=16, w=608, h=328) |> to_rgb(matrix=bt709, range=limited) |> grade(gain=1.1)\n"
        'out hd = rgb |> scale(640x360, filter=lanczos3) |> to_yuv420(matrix=bt709, range=limited) |> write("hd.y4m")\n'
        'out low = rgb |> scale(320x180, filter=bilinear) |> to_yuv420(matrix=bt709, range=limited) |> write("low.y4m")\n'
    )
    var branches = parse_phx_script(script)
    assert_equal(len(branches), 2)
    assert_equal(branches[0].branch_name, "hd")
    assert_equal(branches[0].output_path, "hd.y4m")
    assert_equal(branches[1].branch_name, "low")
    assert_equal(branches[1].output_path, "low.y4m")

    var c0 = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 640, 360, branches[0].ops)
    var c1 = compile_video_pipeline(VideoFormat.yuv420p_bt709(), 640, 360, branches[1].ops)
    assert_equal(c0.output_w, 640)
    assert_equal(c1.output_w, 320)

    var aops = parse_pipe_expr(
        "gain(db=-1.5) |> gain(db=-0.5) |> eq_lowshelf(freq=120, gain_db=2.0, q=0.707) |> eq_peak(freq=1000, gain_db=-1.5, q=1.4) |> width(amount=1.15) |> measure_lufs()"
    )
    var ac = compile_audio_pipeline(AudioFormat(48000, 2, SAMPLE_F32_INTERLEAVED, DOMAIN_HOST_LINEAR), aops)
    assert_equal(len(ac.plan.biquads), 2)
    assert_almost_equal(ac.plan.width, 1.15, atol=1e-6)
    assert_true(ac.plan.measure_lufs)


def main() raises:
    test_video_fusion_and_domain_gates()
    test_phx_fanout_dag_and_audio()
    print("PASS test_graph | parser (|> & .phx fan-out), domain/color/chroma gates, algebraic collapse, --explain")
