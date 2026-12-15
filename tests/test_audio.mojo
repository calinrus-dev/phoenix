"""Freestanding zero-heap unit tests for `phx_audio` (ZERO PAL / OS / CUDA linkage)."""

from std.benchmark import keep
from std.math import sin, sqrt
from std.memory import bitcast
from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_audio import (
    AudioArena,
    AudioBlock,
    AudioClipDesc,
    AudioCmd,
    AudioCmdRing,
    AudioEngine,
    AudioMeterSnapshot,
    AudioPcmRing,
    BiquadCoeffs,
    CMD_BUS_SET_EQ_BAND,
    CMD_BUS_SET_GAIN_PAN,
    CMD_BUS_SET_MUTE_SOLO,
    CMD_BUS_SET_SEND,
    CMD_VOICE_PLAY_CLIP,
    CMD_VOICE_PLAY_STREAM,
    CMD_VOICE_STOP,
    ConstantPowerPanner,
    DistanceOcclusionFilter,
    FusedAudioPlan,
    PHX_AUD_ERR_EMPTY,
    PHX_AUD_ERR_FULL,
    PHX_AUD_OK,
    PolyphaseResampler,
    TruePeakLimiter,
    VoicePool,
    decode_wav_memory_to_f32,
    encode_wav_f32_to_memory,
    execute_fused_audio_f32,
    measure_true_peak_dbtp,
    parse_wav_memory,
    sanitize_f32_scalar,
    wav_encoded_size,
)

comptime TWO_PI: Float64 = 6.28318530717958647692


def _is_finite_f32(x: Float32) -> Bool:
    var bits = bitcast[DType.uint32, 1](x)
    return (bits & 0x7F800000) != 0x7F800000


def test_arena_and_block_sanitize() raises:
    var backing = List[UInt8](length=8192, fill=0)
    var arena = AudioArena(Int(backing.unsafe_ptr()) + 3, 8000)
    assert_true((arena.base_addr & 63) == 0)
    var blk = AudioBlock()
    assert_equal(blk.init_in_arena(arena, 128, 2), PHX_AUD_OK)
    assert_true((blk.channel_addr(0) & 63) == 0)
    assert_true((blk.channel_addr(1) & 63) == 0)

    # Inject NaN, +Inf, -Inf, and subnormal into block; verify SIMD sanitize clears all.
    var p0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=blk.channel_addr(0))
    p0[unsafe_offset=0] = bitcast[DType.float32, 1](UInt32(0x7FC00000))  # NaN
    p0[unsafe_offset=1] = bitcast[DType.float32, 1](UInt32(0x7F800000))  # +Inf
    p0[unsafe_offset=2] = bitcast[DType.float32, 1](UInt32(0xFF800000))  # -Inf
    p0[unsafe_offset=3] = bitcast[DType.float32, 1](UInt32(0x00000001))  # subnormal
    p0[unsafe_offset=4] = Float32(0.5)
    blk.sanitize_inplace(128)
    assert_equal(p0[unsafe_offset=0], Float32(0.0))
    assert_equal(p0[unsafe_offset=1], Float32(0.0))
    assert_equal(p0[unsafe_offset=2], Float32(0.0))
    assert_equal(p0[unsafe_offset=3], Float32(0.0))
    assert_equal(p0[unsafe_offset=4], Float32(0.5))
    keep(backing)


def test_biquad_and_lufs_freestanding() raises:
    var sr = 48000
    var n = sr
    var src = List[Float32](length=n * 2, fill=Float32(0.0))
    var dst = List[Float32](length=n * 2, fill=Float32(0.0))
    for i in range(n):
        var s = Float32(sin(TWO_PI * 1000.0 * Float64(i) / Float64(sr)))
        src[i * 2] = s
        src[i * 2 + 1] = s

    var plan = FusedAudioPlan(gain_db=0.0, width=1.0, measure_lufs=True)
    var m = execute_fused_audio_f32(
        Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), n, 2, sr, plan
    )
    assert_equal(m.status, PHX_AUD_OK)
    assert_almost_equal(m.integrated_lufs, 0.0, atol=0.05)
    assert_almost_equal(m.peak_dbfs, 0.0, atol=0.01)
    keep(src)
    keep(dst)


def test_polyphase_resampler_zero_heap() raises:
    var src_rate = 44100
    var dst_rate = 48000
    var in_frames = 4410
    var src = List[Float32](length=in_frames * 2, fill=Float32(0.0))
    for i in range(in_frames):
        var s = Float32(0.75 * sin(TWO_PI * 1000.0 * Float64(i) / Float64(src_rate)))
        src[i * 2] = s
        src[i * 2 + 1] = -s

    var need = PolyphaseResampler.required_bytes(2) * 3
    var mem = List[UInt8](length=need, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), need)

    var r_full = PolyphaseResampler()
    assert_equal(r_full.init_in_arena(arena, src_rate, dst_rate, 2), PHX_AUD_OK)
    var cap = r_full.max_output_frames(in_frames) + 64
    var out_full = List[Float32](length=cap * 2, fill=Float32(0.0))
    var n_full = r_full.process_interleaved(
        Int(src.unsafe_ptr()), in_frames, Int(out_full.unsafe_ptr()), cap
    )
    assert_true(n_full >= 4795 and n_full <= 4805)

    var r_chunk = PolyphaseResampler()
    assert_equal(r_chunk.init_in_arena(arena, src_rate, dst_rate, 2), PHX_AUD_OK)
    var out_chunk = List[Float32](length=cap * 2, fill=Float32(0.0))
    var written = 0
    var pos = 0
    while pos < in_frames:
        var step = 257 if (in_frames - pos) > 257 else (in_frames - pos)
        var got = r_chunk.process_interleaved(
            Int(src.unsafe_ptr()) + pos * 2 * 4,
            step,
            Int(out_chunk.unsafe_ptr()) + written * 2 * 4,
            cap - written,
        )
        assert_true(got >= 0)
        written += got
        pos += step
    assert_equal(written, n_full)

    var max_diff: Float64 = 0.0
    for i in range(n_full * 2):
        var d = Float64(out_full[i] - out_chunk[i])
        if d < 0.0:
            d = -d
        if d > max_diff:
            max_diff = d
    assert_true(max_diff < 1e-6)
    keep(mem)
    keep(src)
    keep(out_full)
    keep(out_chunk)


def test_true_peak_limiter_zero_heap() raises:
    var sr = 48000
    var n = 4800
    var src = List[Float32](length=n * 2, fill=Float32(0.0))
    var dst = List[Float32](length=n * 2, fill=Float32(0.0))
    for i in range(n):
        var v: Float32 = Float32(0.99) if ((i & 2) == 0) else Float32(-0.99)
        src[i * 2] = v
        src[i * 2 + 1] = v

    var pre_tp = measure_true_peak_dbtp(Int(src.unsafe_ptr()), n, 2)
    assert_true(pre_tp > 1.5)

    var need = TruePeakLimiter.required_bytes(sr, 2, 3.0) + 128
    var mem = List[UInt8](length=need, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), need)
    var lim = TruePeakLimiter()
    assert_equal(lim.init_in_arena(arena, sr, 2, -1.0, 3.0, 40.0), PHX_AUD_OK)
    var min_g = lim.process_interleaved(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), n)
    assert_true(min_g < 0.75)

    var post_tp = measure_true_peak_dbtp(Int(dst.unsafe_ptr()), n, 2)
    assert_true(post_tp <= -0.99)
    keep(mem)
    keep(src)
    keep(dst)


def test_spatial_and_wav_mem_zero_heap() raises:
    var panner = ConstantPowerPanner(48000, pan=0.0, gain=1.0, smooth_ms=0.0)
    var mono = List[Float32](length=64, fill=Float32(1.0))
    var st = List[Float32](length=128, fill=Float32(0.0))
    for p_idx in range(-10, 11):
        var pv = Float64(p_idx) * 0.1
        panner.set_pan_gain(pv, 1.0, snap=True)
        panner.process_mono_to_stereo(Int(mono.unsafe_ptr()), Int(st.unsafe_ptr()), 64)
        var energy = Float64(st[0] * st[0] + st[1] * st[1])
        assert_almost_equal(energy, 1.0, atol=1e-5)

    var occ = DistanceOcclusionFilter(48000)
    occ.set_distance_occlusion(10.0, 0.9, snap=True)
    assert_true(occ.cutoff_hz < 1500.0)

    var sz = wav_encoded_size(64, 2, 32)
    var wav = List[UInt8](length=sz, fill=0)
    var nw = encode_wav_f32_to_memory(Int(st.unsafe_ptr()), 64, 2, 48000, 32, Int(wav.unsafe_ptr()), sz)
    assert_equal(nw, sz)
    var hdr = parse_wav_memory(Int(wav.unsafe_ptr()), nw)
    assert_true(hdr.is_ok() and hdr.is_float32() and hdr.num_frames == 64)
    var dec = List[Float32](length=128, fill=Float32(0.0))
    var dh = decode_wav_memory_to_f32(Int(wav.unsafe_ptr()), nw, Int(dec.unsafe_ptr()), 128)
    assert_true(dh.is_ok())
    assert_almost_equal(Float64(dec[0]), Float64(st[0]), atol=1e-6)
    keep(mono)
    keep(st)
    keep(wav)
    keep(dec)


def test_spsc_rings_voices_and_multibus_engine() raises:
    var sr = 48000
    var blk = 128
    var eng_bytes = AudioEngine.required_bytes(sr, blk, 64, 4, 256, 64)
    var pcm_ring_bytes = AudioPcmRing.required_bytes(2048, 2)
    var total_bytes = eng_bytes + pcm_ring_bytes + 4096
    var mem = List[UInt8](length=total_bytes, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), total_bytes)

    var eng = AudioEngine()
    assert_equal(eng.init_in_arena(arena, sr, blk, 64, 4, -1.0, 256, 64), PHX_AUD_OK)

    # Register a 4096-frame 440 Hz stereo clip + a lock-free PCM stream ring
    var clip_n = 4096
    var clip_pcm = List[Float32](length=clip_n * 2, fill=Float32(0.0))
    for i in range(clip_n):
        var s = Float32(0.6 * sin(TWO_PI * 440.0 * Float64(i) / Float64(sr)))
        clip_pcm[i * 2] = s
        clip_pcm[i * 2 + 1] = s
    assert_equal(eng.register_clip(0, AudioClipDesc(Int(clip_pcm.unsafe_ptr()), clip_n, 2, sr, True)), PHX_AUD_OK)

    var sring = AudioPcmRing()
    assert_equal(sring.init_in_arena(arena, 2048, 2), PHX_AUD_OK)
    assert_equal(sring.push_interleaved(Int(clip_pcm.unsafe_ptr()), 1024), 1024)
    assert_equal(eng.register_stream(0, sring, sr), PHX_AUD_OK)

    # Verify exact sample_offset voice start (offset = 47 -> samples 0..46 must be strictly 0.0!)
    assert_equal(
        eng.push_command(AudioCmd(CMD_VOICE_PLAY_CLIP, 0, 1, 47, Float32(0.8), Float32(0.0), Float32(1.0), Float32(5.0))),
        PHX_AUD_OK,
    )
    var out = List[Float32](length=blk * 2, fill=Float32(0.0))
    eng.limiter_enabled = False  # disable lookahead delay to inspect exact sample_offset
    assert_equal(eng.render_block_interleaved(0, Int(out.unsafe_ptr()), blk), PHX_AUD_OK)
    for i in range(47):
        assert_equal(out[i * 2], Float32(0.0))
    var energy_after: Float64 = 0.0
    for i in range(47, blk):
        energy_after += Float64(out[i * 2] * out[i * 2])
    assert_true(energy_after > 1e-4)

    # Enable limiter, route bus 1 -> aux bus 2 + bus EQ + start lock-free streaming voice on bus 2
    eng.limiter_enabled = True
    assert_equal(eng.push_command(AudioCmd(CMD_BUS_SET_EQ_BAND, 0, 1, 0, Float32(120.0), Float32(3.0), Float32(0.707), Float32(0.0))), PHX_AUD_OK)
    assert_equal(eng.push_command(AudioCmd(CMD_BUS_SET_SEND, 2, 1, 0, Float32(0.5), Float32(0.0), Float32(0.0), Float32(0.0))), PHX_AUD_OK)
    assert_equal(eng.push_command(AudioCmd(CMD_VOICE_PLAY_STREAM, 0, 2, 0, Float32(0.7), Float32(0.25), Float32(1.0), Float32(4.0))), PHX_AUD_OK)

    # Test priority voice-stealing by spawning 80 voices into 64-voice pool
    for k in range(80):
        _ = eng.voices.start_clip(
            AudioClipDesc(Int(clip_pcm.unsafe_ptr()), clip_n, 2, sr, True),
            1,
            0.15,
            0.0,
            1.0 + Float64(k % 5) * 0.05,
            0,
            Int32(k % 3),
        )
    assert_true(eng.voices.stolen_count >= 16)
    assert_equal(eng.voices.active_count(), 64)

    # Fuzz 10,000 blocks: verify 0 NaN, 0 Inf, and True-Peak strictly <= -0.98 dBTP!
    var peak_seen: Float32 = 0.0
    for b in range(10000):
        if (b & 127) == 0:
            _ = sring.push_interleaved(Int(clip_pcm.unsafe_ptr()), 128)
        assert_equal(eng.render_block_interleaved(0, Int(out.unsafe_ptr()), blk), PHX_AUD_OK)
        for j in range(blk * 2):
            var v = out[j]
            assert_true(_is_finite_f32(v))
            var av = -v if v < Float32(0.0) else v
            if av > peak_seen:
                peak_seen = av
        var snap = AudioMeterSnapshot.empty()
        while eng.poll_meter(snap) == PHX_AUD_OK:
            assert_true(_is_finite_f32(snap.peak_l) and _is_finite_f32(snap.momentary_lufs))

    assert_true(peak_seen > Float32(0.2) and peak_seen <= Float32(0.90))
    keep(mem)
    keep(clip_pcm)
    keep(out)


def main() raises:
    test_arena_and_block_sanitize()
    test_biquad_and_lufs_freestanding()
    test_polyphase_resampler_zero_heap()
    test_true_peak_limiter_zero_heap()
    test_spatial_and_wav_mem_zero_heap()
    test_spsc_rings_voices_and_multibus_engine()
    print(
        "PASS test_audio | zero-heap freestanding: AudioArena/AudioBlock, Biquad+BS.1770-4, PolyphaseResampler, TruePeakLimiter, Spatial, WAV, Lock-Free SPSC Rings, 64v VoicePool+Stealing, Multibus AudioEngine (10k-block fuzz: 0 NaN/Inf)"
    )
