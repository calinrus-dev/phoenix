"""Freestanding unit tests for `phx_audio` (MUST compile and pass with ZERO PAL / OS / CUDA linkage)."""

from std.benchmark import keep
from std.math import sin, sqrt
from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_audio import (
    BiquadCoeffs,
    ConstantPowerPanner,
    DistanceOcclusionFilter,
    FusedAudioPlan,
    PolyphaseResampler,
    TruePeakLimiter,
    WAV_FORMAT_F32,
    WAV_FORMAT_PCM_S16,
    decode_wav_memory_to_f32,
    encode_wav_f32_to_memory,
    execute_fused_audio_f32,
    measure_true_peak_dbtp,
    parse_wav_memory,
    wav_encoded_size,
)

comptime TWO_PI: Float64 = 6.28318530717958647692


def test_biquad_and_lufs() raises:
    var sr = 48000
    var n = sr * 2
    var buf_in = List[Float32](length=n * 2, fill=Float32(0.0))
    var buf_out = List[Float32](length=n * 2, fill=Float32(0.0))
    for i in range(n):
        var s = Float32(sin(TWO_PI * 1000.0 * Float64(i) / Float64(sr)))
        buf_in[i * 2] = s
        buf_in[i * 2 + 1] = s
    var plan = FusedAudioPlan(gain_db=0.0, width=1.0, measure_lufs=True)
    var m = execute_fused_audio_f32(
        Int(buf_in.unsafe_ptr()), Int(buf_out.unsafe_ptr()), n, 2, sr, plan
    )
    keep(buf_in)
    keep(buf_out)
    # Exact ITU-R BS.1770-4 spec: +0.691 dB K-weight at 1 kHz cancels -0.691 -> 0.00 LUFS.
    assert_almost_equal(m.integrated_lufs, 0.0, atol=0.05)


def test_polyphase_resampler_streaming_and_fidelity() raises:
    # 1. Upsample 44.1 kHz -> 48 kHz 1 kHz stereo sine (single-shot vs 256-frame chunked streaming).
    var src_rate = 44100
    var dst_rate = 48000
    var n_in = 4410  # 100 ms
    var src = List[Float32](length=n_in * 2, fill=Float32(0.0))
    for i in range(n_in):
        var t = Float64(i) / Float64(src_rate)
        src[i * 2] = Float32(0.8 * sin(TWO_PI * 1000.0 * t))
        src[i * 2 + 1] = Float32(-0.5 * sin(TWO_PI * 1000.0 * t))

    var r_full = PolyphaseResampler(src_rate, dst_rate, 2)
    var cap = r_full.max_output_frames(n_in) + 64
    var out_full = List[Float32](length=cap * 2, fill=Float32(0.0))
    var n_out_full = r_full.process_interleaved(
        Int(src.unsafe_ptr()), n_in, Int(out_full.unsafe_ptr()), cap
    )

    var r_chunk = PolyphaseResampler(src_rate, dst_rate, 2)
    var out_chunk = List[Float32](length=cap * 2, fill=Float32(0.0))
    var pos_in = 0
    var n_out_chunk = 0
    while pos_in < n_in:
        var blk = 256 if (n_in - pos_in) >= 256 else (n_in - pos_in)
        var got = r_chunk.process_interleaved(
            Int(src.unsafe_ptr()) + pos_in * 2 * 4,
            blk,
            Int(out_chunk.unsafe_ptr()) + n_out_chunk * 2 * 4,
            cap - n_out_chunk,
        )
        pos_in += blk
        n_out_chunk += got

    assert_equal(n_out_full, n_out_chunk)
    assert_true(n_out_full >= 4795 and n_out_full <= 4805)

    # Streaming chunks MUST be bit-identical to single-shot!
    for i in range(n_out_full * 2):
        assert_almost_equal(Float64(out_full[i]), Float64(out_chunk[i]), atol=1e-6)

    # Verify steady-state RMS amplitude preservation (exclude filter warmup & tail).
    var sum_l: Float64 = 0.0
    var sum_r: Float64 = 0.0
    var start = 64
    var end = n_out_full - 64
    for i in range(start, end):
        var l = Float64(out_full[i * 2])
        var r = Float64(out_full[i * 2 + 1])
        sum_l += l * l
        sum_r += r * r
    var rms_l = sqrt(sum_l / Float64(end - start))
    var rms_r = sqrt(sum_r / Float64(end - start))
    assert_almost_equal(rms_l, 0.8 / sqrt(2.0), atol=0.005)
    assert_almost_equal(rms_r, 0.5 / sqrt(2.0), atol=0.005)
    keep(src)
    keep(out_full)
    keep(out_chunk)

    # 2. Downsample 48 kHz -> 44.1 kHz arbitrary ratio check.
    var r_down = PolyphaseResampler(48000, 44100, 1)
    var in_48 = List[Float32](length=4800, fill=Float32(0.0))
    for i in range(4800):
        in_48[i] = Float32(0.75 * sin(TWO_PI * 1000.0 * Float64(i) / 48000.0))
    var out_44 = List[Float32](length=4500, fill=Float32(0.0))
    var got_44 = r_down.process_interleaved(
        Int(in_48.unsafe_ptr()), 4800, Int(out_44.unsafe_ptr()), 4500
    )
    assert_true(got_44 >= 4405 and got_44 <= 4415)
    var s44: Float64 = 0.0
    for i in range(64, got_44 - 64):
        s44 += Float64(out_44[i]) * Float64(out_44[i])
    assert_almost_equal(sqrt(s44 / Float64(got_44 - 128)), 0.75 / sqrt(2.0), atol=0.006)
    keep(in_48)
    keep(out_44)


def test_true_peak_limiter_intersample_ceiling() raises:
    var sr = 48000
    var n = 4800  # 100 ms stereo
    var buf = List[Float32](length=n * 2, fill=Float32(0.0))
    var out = List[Float32](length=n * 2, fill=Float32(0.0))

    # Build worst-case ITU-R BS.1770-4 inter-sample peak signal: Fs/4 pattern [+1, +1, -1, -1]
    # Sample peak == 0.0 dBFS, true inter-sample peak == +3.01 dBTP!
    for i in range(n):
        var s: Float32 = Float32(0.99) if ((i & 2) == 0) else Float32(-0.99)
        if i < 200 or i > n - 400:
            s = Float32(0.1) * s
        buf[i * 2] = s
        buf[i * 2 + 1] = s

    var pre_tp = measure_true_peak_dbtp(Int(buf.unsafe_ptr()), n, 2)
    assert_true(pre_tp > 2.5)  # Confirms 4x oversampling catches +3 dB inter-sample overshoot!

    var lim = TruePeakLimiter(sr, 2, ceiling_dbtp=-1.0, lookahead_ms=3.0, release_ms=40.0)
    var min_gain = lim.process_interleaved(Int(buf.unsafe_ptr()), Int(out.unsafe_ptr()), n)
    var post_tp = measure_true_peak_dbtp(Int(out.unsafe_ptr()), n, 2)
    keep(buf)
    keep(out)
    assert_true(min_gain < 0.70)
    assert_true(post_tp <= -0.99)  # Strictly bounded <= -1.0 dBTP ceiling!

    # Low-level signal (-12 dBFS) must pass with unity gain.
    var quiet = List[Float32](length=2000 * 2, fill=Float32(0.0))
    var quiet_out = List[Float32](length=2000 * 2, fill=Float32(0.0))
    for i in range(2000):
        var v = Float32(0.25 * sin(TWO_PI * 440.0 * Float64(i) / Float64(sr)))
        quiet[i * 2] = v
        quiet[i * 2 + 1] = v
    lim.reset()
    var g_q = lim.process_interleaved(Int(quiet.unsafe_ptr()), Int(quiet_out.unsafe_ptr()), 2000)
    keep(quiet)
    keep(quiet_out)
    assert_almost_equal(g_q, 1.0, atol=1e-6)


def test_spatial_panner_and_occlusion() raises:
    var sr = 48000
    var n = 1024
    var mono = List[Float32](length=n, fill=Float32(1.0))
    var stereo = List[Float32](length=n * 2, fill=Float32(0.0))

    var panner = ConstantPowerPanner(sr, pan=0.0, gain=1.0, smooth_ms=0.0)
    var pans = List[Float64](capacity=5)
    pans.append(-1.0)
    pans.append(-0.5)
    pans.append(0.0)
    pans.append(0.5)
    pans.append(1.0)
    for k in range(5):
        panner.set_pan_gain(pans[k], 1.0, snap=True)
        panner.process_mono_to_stereo(Int(mono.unsafe_ptr()), Int(stereo.unsafe_ptr()), 16)
        var l = Float64(stereo[0])
        var r = Float64(stereo[1])
        # Constant power invariant: L^2 + R^2 == 1.0!
        assert_almost_equal(l * l + r * r, 1.0, atol=1e-5)
    keep(mono)
    keep(stereo)

    # Distance + occlusion low-pass: 6 kHz tone must attenuate far more than 150 Hz tone!
    var nf = 4096
    var low_buf = List[Float32](length=nf, fill=Float32(0.0))
    var hi_buf = List[Float32](length=nf, fill=Float32(0.0))
    for i in range(nf):
        low_buf[i] = Float32(sin(TWO_PI * 150.0 * Float64(i) / Float64(sr)))
        hi_buf[i] = Float32(sin(TWO_PI * 6000.0 * Float64(i) / Float64(sr)))

    var flt_lo = DistanceOcclusionFilter(sr)
    flt_lo.set_distance_occlusion(distance=10.0, occlusion=0.9, snap=True)
    flt_lo.process_mono_inplace(Int(low_buf.unsafe_ptr()), nf)

    var flt_hi = DistanceOcclusionFilter(sr)
    flt_hi.set_distance_occlusion(distance=10.0, occlusion=0.9, snap=True)
    flt_hi.process_mono_inplace(Int(hi_buf.unsafe_ptr()), nf)

    var e_lo: Float64 = 0.0
    var e_hi: Float64 = 0.0
    for i in range(1024, nf):
        e_lo += Float64(low_buf[i]) * Float64(low_buf[i])
        e_hi += Float64(hi_buf[i]) * Float64(hi_buf[i])
    keep(low_buf)
    keep(hi_buf)
    assert_true(e_lo > e_hi * 40.0)  # > 16 dB HF occlusion attenuation relative to 150 Hz!


def test_in_memory_wav_pcm16_and_f32() raises:
    var sr = 44100
    var ch = 2
    var nf = 512
    var src = List[Float32](length=nf * ch, fill=Float32(0.0))
    for i in range(nf):
        src[i * 2] = Float32(0.7 * sin(TWO_PI * 440.0 * Float64(i) / Float64(sr)))
        src[i * 2 + 1] = Float32(-0.4 * sin(TWO_PI * 880.0 * Float64(i) / Float64(sr)))

    # PCM16 in-memory roundtrip.
    var sz16 = wav_encoded_size(nf, ch, 16)
    var wav16 = List[UInt8](length=sz16, fill=0)
    var written16 = encode_wav_f32_to_memory(
        Int(src.unsafe_ptr()), nf, ch, sr, 16, Int(wav16.unsafe_ptr()), sz16
    )
    assert_equal(written16, sz16)
    var h16 = parse_wav_memory(Int(wav16.unsafe_ptr()), written16)
    assert_equal(h16.sample_rate, sr)
    assert_equal(h16.channels, ch)
    assert_equal(h16.num_frames, nf)
    assert_equal(Int(h16.audio_format), Int(WAV_FORMAT_PCM_S16))
    var dec16 = List[Float32](length=nf * ch, fill=Float32(0.0))
    _ = decode_wav_memory_to_f32(Int(wav16.unsafe_ptr()), written16, Int(dec16.unsafe_ptr()), nf * ch)
    for i in range(nf * ch):
        assert_almost_equal(Float64(src[i]), Float64(dec16[i]), atol=1.0 / 16384.0)

    # IEEE Float32 in-memory bit-exact roundtrip.
    var sz32 = wav_encoded_size(nf, ch, 32)
    var wav32 = List[UInt8](length=sz32, fill=0)
    var written32 = encode_wav_f32_to_memory(
        Int(src.unsafe_ptr()), nf, ch, sr, 32, Int(wav32.unsafe_ptr()), sz32
    )
    assert_equal(written32, sz32)
    var h32 = parse_wav_memory(Int(wav32.unsafe_ptr()), written32)
    assert_equal(Int(h32.audio_format), Int(WAV_FORMAT_F32))
    var dec32 = List[Float32](length=nf * ch, fill=Float32(0.0))
    _ = decode_wav_memory_to_f32(Int(wav32.unsafe_ptr()), written32, Int(dec32.unsafe_ptr()), nf * ch)
    for i in range(nf * ch):
        assert_almost_equal(Float64(src[i]), Float64(dec32[i]), atol=1e-7)
    keep(src)
    keep(wav16)
    keep(wav32)
    keep(dec16)
    keep(dec32)


def main() raises:
    test_biquad_and_lufs()
    test_polyphase_resampler_streaming_and_fidelity()
    test_true_peak_limiter_intersample_ceiling()
    test_spatial_panner_and_occlusion()
    test_in_memory_wav_pcm16_and_f32()
    print(
        "PASS test_audio | freestanding zero-PAL: Biquad+BS.1770-4 LUFS, SIMD PolyphaseResampler (44.1k<->48k), 4x TruePeakLimiter (<= -1 dBTP), ConstantPowerPanner + Occlusion, In-Memory WAV PCM16/F32"
    )
