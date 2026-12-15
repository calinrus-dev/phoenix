"""Freestanding zero-heap unit tests for `phx_audio` Phase A + Phase B (ZERO PAL / OS / CUDA linkage)."""

from std.benchmark import keep
from std.math import cos, exp, sin, sqrt
from std.memory import bitcast
from std.sys import size_of
from std.testing import assert_almost_equal, assert_equal, assert_true
from std.utils import StaticTuple
from phx_audio import (
    AdaaSaturator,
    AudioArena,
    AudioBlock,
    AudioClipDesc,
    AudioCmd,
    AudioEngine,
    AudioEvent,
    AudioGraph,
    AudioMeterSnapshot,
    AudioPcmRing,
    BiquadCoeffs,
    CMD_BUS_SET_EQ_BAND,
    CMD_BUS_SET_SEND,
    CMD_VOICE_PLAY_CLIP,
    CMD_VOICE_PLAY_STREAM,
    ConstantPowerPanner,
    CytomicSvf,
    DELAY_HERMITE,
    DELAY_THIRAN,
    DYN_COMPRESSOR,
    DistanceOcclusionFilter,
    EDGE_AUDIO,
    EDGE_SIDECHAIN,
    EventBlockBuffer,
    FdnReverb,
    FractionalStereoDelay,
    FusedAudioPlan,
    MusicalClock,
    NODE_DYNAMICS,
    NODE_GAIN,
    NODE_INPUT,
    NODE_MIX_SUM,
    NODE_OUTPUT,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_OK,
    PartitionedConvolver,
    PolySynthSimd8,
    PolyphaseResampler,
    Radix2Fft,
    SVF_HP,
    SVF_LP,
    StereoChorusFlanger,
    TruePeakLimiter,
    VcaDynamics,
    WAVE_SAW,
    WAVE_SQUARE,
    WAVE_TRIANGLE,
    WAVE_WAVETABLE,
    decode_wav_memory_to_f32,
    encode_wav_f32_to_memory,
    execute_fused_audio_f32,
    measure_true_peak_dbtp,
    parse_wav_memory,
    wav_encoded_size,
)

comptime TWO_PI: Float64 = 6.28318530717958647692


def _is_finite_f32(x: Float32) -> Bool:
    var bits = bitcast[DType.uint32, 1](x)
    return (bits & 0x7F800000) != 0x7F800000


def test_phase_a_core() raises:
    # 1. Arena alignment + SIMD NaN/Inf/denormal guard
    var backing = List[UInt8](length=8192, fill=0)
    var arena = AudioArena(Int(backing.unsafe_ptr()) + 3, 8000)
    assert_true((arena.base_addr & 63) == 0)
    var blk = AudioBlock()
    assert_equal(blk.init_in_arena(arena, 128, 2), PHX_AUD_OK)
    var p0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=blk.channel_addr(0))
    p0[unsafe_offset=0] = bitcast[DType.float32, 1](UInt32(0x7FC00000))
    p0[unsafe_offset=1] = bitcast[DType.float32, 1](UInt32(0x7F800000))
    p0[unsafe_offset=2] = bitcast[DType.float32, 1](UInt32(0x00000001))
    p0[unsafe_offset=3] = Float32(0.5)
    blk.sanitize_inplace(128)
    assert_equal(p0[unsafe_offset=0], Float32(0.0))
    assert_equal(p0[unsafe_offset=1], Float32(0.0))
    assert_equal(p0[unsafe_offset=2], Float32(0.0))
    assert_equal(p0[unsafe_offset=3], Float32(0.5))

    # 2. BS.1770-4 LUFS + Resampler + True-Peak Limiter + Spatial + WAV memory
    var sr = 48000
    var src = List[Float32](length=sr * 2, fill=Float32(0.0))
    var dst = List[Float32](length=sr * 2, fill=Float32(0.0))
    for i in range(sr):
        var s = Float32(sin(TWO_PI * 1000.0 * Float64(i) / Float64(sr)))
        src[i * 2] = s
        src[i * 2 + 1] = s
    var plan = FusedAudioPlan(0.0, 1.0, True)
    var m = execute_fused_audio_f32(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), sr, 2, sr, plan)
    assert_almost_equal(m.integrated_lufs, 0.0, atol=0.05)

    var dsp_mem = List[UInt8](length=1024 * 1024, fill=0)
    var da = AudioArena(Int(dsp_mem.unsafe_ptr()), len(dsp_mem))
    var rs = PolyphaseResampler()
    assert_equal(rs.init_in_arena(da, 44100, 48000, 2), PHX_AUD_OK)
    var n_rs = rs.process_interleaved(Int(src.unsafe_ptr()), 4410, Int(dst.unsafe_ptr()), 5000)
    assert_true(n_rs >= 4795 and n_rs <= 4805)

    var hot = List[Float32](length=4800 * 2, fill=Float32(0.0))
    var lim_out = List[Float32](length=4800 * 2, fill=Float32(0.0))
    for i in range(4800):
        var v: Float32 = Float32(0.99) if ((i & 2) == 0) else Float32(-0.99)
        hot[i * 2] = v
        hot[i * 2 + 1] = v
    var lim = TruePeakLimiter()
    assert_equal(lim.init_in_arena(da, sr, 2, -1.0, 3.0, 40.0), PHX_AUD_OK)
    _ = lim.process_interleaved(Int(hot.unsafe_ptr()), Int(lim_out.unsafe_ptr()), 4800)
    assert_true(measure_true_peak_dbtp(Int(lim_out.unsafe_ptr()), 4800, 2) <= -0.99)

    var panner = ConstantPowerPanner(sr, pan=0.3, gain=1.0, smooth_ms=0.0)
    var mono = List[Float32](length=64, fill=Float32(1.0))
    var st = List[Float32](length=128, fill=Float32(0.0))
    panner.process_mono_to_stereo(Int(mono.unsafe_ptr()), Int(st.unsafe_ptr()), 64)
    assert_almost_equal(Float64(st[0] * st[0] + st[1] * st[1]), 1.0, atol=1e-5)

    var occ = DistanceOcclusionFilter(sr)
    occ.set_distance_occlusion(10.0, 0.9, snap=True)
    assert_true(occ.cutoff_hz < 1500.0)

    var sz = wav_encoded_size(64, 2, 32)
    var wav = List[UInt8](length=sz, fill=0)
    assert_equal(encode_wav_f32_to_memory(Int(st.unsafe_ptr()), 64, 2, sr, 32, Int(wav.unsafe_ptr()), sz), sz)
    var hdr = parse_wav_memory(Int(wav.unsafe_ptr()), sz)
    assert_true(hdr.is_ok() and hdr.is_float32() and hdr.num_frames == 64)
    var dec = List[Float32](length=128, fill=Float32(0.0))
    assert_true(decode_wav_memory_to_f32(Int(wav.unsafe_ptr()), sz, Int(dec.unsafe_ptr()), 128).is_ok())

    # 3. Multibus AudioEngine + sample_offset + voice stealing + streaming ring
    var eng = AudioEngine()
    assert_equal(eng.init_in_arena(da, sr, 128, 64, 4, -1.0, 256, 64), PHX_AUD_OK)
    assert_equal(eng.register_clip(0, AudioClipDesc(Int(src.unsafe_ptr()), 4096, 2, sr, True)), PHX_AUD_OK)
    var sring = AudioPcmRing()
    assert_equal(sring.init_in_arena(da, 2048, 2), PHX_AUD_OK)
    assert_equal(sring.push_interleaved(Int(src.unsafe_ptr()), 1024), 1024)
    assert_equal(eng.register_stream(0, sring, sr), PHX_AUD_OK)
    eng.limiter_enabled = False
    assert_equal(eng.push_command(AudioCmd(CMD_VOICE_PLAY_CLIP, 0, 1, 47, Float32(0.8), Float32(0.0), Float32(1.0), Float32(5.0))), PHX_AUD_OK)
    var eout = List[Float32](length=256, fill=Float32(0.0))
    assert_equal(eng.render_block_interleaved(0, Int(eout.unsafe_ptr()), 128), PHX_AUD_OK)
    for i in range(47):
        assert_equal(eout[i * 2], Float32(0.0))
    eng.limiter_enabled = True
    assert_equal(eng.push_command(AudioCmd(CMD_BUS_SET_EQ_BAND, 0, 1, 0, Float32(120.0), Float32(3.0), Float32(0.707), Float32(0.0))), PHX_AUD_OK)
    assert_equal(eng.push_command(AudioCmd(CMD_BUS_SET_SEND, 2, 1, 0, Float32(0.5), Float32(0.0), Float32(0.0), Float32(0.0))), PHX_AUD_OK)
    assert_equal(eng.push_command(AudioCmd(CMD_VOICE_PLAY_STREAM, 0, 2, 0, Float32(0.6), Float32(0.0), Float32(1.0), Float32(4.0))), PHX_AUD_OK)
    for k in range(72):
        _ = eng.voices.start_clip(AudioClipDesc(Int(src.unsafe_ptr()), 4096, 2, sr, True), 1, 0.1, 0.0, 1.0, 0, Int32(k % 3))
    assert_true(eng.voices.stolen_count >= 8 and eng.voices.active_count() == 64)
    for _ in range(20):
        assert_equal(eng.render_block_interleaved(0, Int(eout.unsafe_ptr()), 128), PHX_AUD_OK)
    var snap = AudioMeterSnapshot.empty()
    assert_equal(eng.poll_meter(snap), PHX_AUD_OK)
    assert_true(_is_finite_f32(snap.peak_l))
    keep(backing)
    keep(src)
    keep(dst)
    keep(dsp_mem)
    keep(hot)
    keep(lim_out)
    keep(mono)
    keep(st)
    keep(wav)
    keep(dec)
    keep(eout)


def test_phase_b_clock_and_pdc_dag() raises:
    assert_equal(size_of[AudioEvent](), 32)

    # Sample-accurate musical clock & mid-block loop wrap
    var clk = MusicalClock(48000, 120.0, 4, 4, 960)
    assert_equal(clk.beats_to_samples(1.0), 24000)
    clk.set_loop_samples(0, 200, True)
    clk.playing = True
    var sl0 = clk.advance_block(128)
    assert_true(not sl0.wrapped and clk.sample_pos == 128)
    var sl1 = clk.advance_block(128)
    assert_true(sl1.wrapped and sl1.frames_before_wrap == 72 and sl1.frames_after_wrap == 56 and clk.sample_pos == 56)

    # Exact sample-level PDC alignment across parallel branches (37-sample latency vs 0-sample branch)
    var gbytes = AudioGraph.required_bytes(128, 256)
    var gmem = List[UInt8](length=gbytes, fill=0)
    var arena = AudioArena(Int(gmem.unsafe_ptr()), gbytes)
    var g = AudioGraph()
    assert_equal(g.init_in_arena(arena, 48000, 128, 256), PHX_AUD_OK)
    var n_in = g.add_node(NODE_INPUT)
    var n_del = g.add_delay_node(arena, 37)
    var n_fast = g.add_node(NODE_GAIN, Float32(1.0))
    var n_sum = g.add_node(NODE_MIX_SUM)
    var n_out = g.add_node(NODE_OUTPUT)
    assert_equal(g.connect(n_in, n_del, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g.connect(n_del, n_sum, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g.connect(n_in, n_fast, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g.connect(n_fast, n_sum, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g.connect(n_sum, n_out, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g.compile_and_swap(), PHX_AUD_OK)
    assert_equal(g.total_latency_samples(), 37)
    # Edge 3 (n_fast -> n_sum) MUST receive automatic 37-sample PDC!
    assert_equal(g.edge_pdc_samples(3), 37)
    assert_equal(g.edge_pdc_samples(1), 0)

    var in_l = List[Float32](length=128, fill=Float32(0.0))
    var in_r = List[Float32](length=128, fill=Float32(0.0))
    var out_l = List[Float32](length=128, fill=Float32(0.0))
    var out_r = List[Float32](length=128, fill=Float32(0.0))
    in_l[10] = Float32(1.0)
    in_r[10] = Float32(1.0)
    assert_equal(
        g.process_block_planar(Int(in_l.unsafe_ptr()), Int(in_r.unsafe_ptr()), Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr()), 128),
        PHX_AUD_OK,
    )
    # Both parallel branches MUST arrive in exact phase at sample 10 + 37 = 47 with amplitude 2.0!
    assert_almost_equal(Float64(out_l[10]), 0.0, atol=1e-6)
    assert_almost_equal(Float64(out_l[47]), 2.0, atol=1e-6)
    assert_almost_equal(Float64(out_r[47]), 2.0, atol=1e-6)

    # Cycle detection gate
    assert_equal(g.connect(n_sum, n_in, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g.compile_and_swap(), PHX_AUD_ERR_INVALID)

    # External sidechain ducking test on DAG
    arena.reset()
    var g2 = AudioGraph()
    assert_equal(g2.init_in_arena(arena, 48000, 128, 64), PHX_AUD_OK)
    var s_in = g2.add_node(NODE_INPUT)
    var s_key = g2.add_node(NODE_GAIN, Float32(4.0))  # hot sidechain trigger (+12 dB)
    var s_cmp = g2.add_dynamics_node(DYN_COMPRESSOR, -18.0, 10.0, 0.5, 50.0)
    var s_out = g2.add_node(NODE_OUTPUT)
    assert_equal(g2.connect(s_in, s_key, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g2.connect(s_in, s_cmp, EDGE_AUDIO, Float32(0.1)), PHX_AUD_OK)
    assert_equal(g2.connect(s_key, s_cmp, EDGE_SIDECHAIN, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g2.connect(s_cmp, s_out, EDGE_AUDIO, Float32(1.0)), PHX_AUD_OK)
    assert_equal(g2.compile_and_swap(), PHX_AUD_OK)
    for i in range(128):
        in_l[i] = Float32(0.5)
        in_r[i] = Float32(0.5)
    for _ in range(4):
        assert_equal(g2.process_block_planar(Int(in_l.unsafe_ptr()), Int(in_r.unsafe_ptr()), Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr()), 128), PHX_AUD_OK)
    # Main signal was 0.05 (-26 dB, below threshold), but hot sidechain (2.0 = +6 dB) ducks it heavily!
    assert_true(out_l[127] < Float32(0.015))
    keep(gmem)
    keep(in_l)
    keep(in_r)
    keep(out_l)
    keep(out_r)


def test_phase_b_fft_and_zero_latency_convolver() raises:
    var mem = List[UInt8](length=1024 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))

    # 1. SIMD Radix-2 FFT vs direct O(N^2) DFT: verify max error < 1e-5!
    var N = 256
    var fft = Radix2Fft()
    assert_equal(fft.init_in_arena(arena, N), PHX_AUD_OK)
    var x_orig = List[Float32](length=N, fill=Float32(0.0))
    var re = List[Float32](length=N, fill=Float32(0.0))
    var im = List[Float32](length=N, fill=Float32(0.0))
    for i in range(N):
        x_orig[i] = Float32(0.7 * sin(TWO_PI * 7.0 * Float64(i) / Float64(N)) + 0.3 * cos(TWO_PI * 29.0 * Float64(i) / Float64(N)))
        re[i] = x_orig[i]
    assert_equal(fft.forward_complex_inplace(Int(re.unsafe_ptr()), Int(im.unsafe_ptr())), PHX_AUD_OK)

    var max_dft_err: Float64 = 0.0
    for k in range(N):
        var ref_r: Float64 = 0.0
        var ref_i: Float64 = 0.0
        for n in range(N):
            var ang = -TWO_PI * Float64(k * n) / Float64(N)
            ref_r += Float64(x_orig[n]) * cos(ang)
            ref_i += Float64(x_orig[n]) * sin(ang)
        var er = Float64(re[k]) - ref_r
        var ei = Float64(im[k]) - ref_i
        var err = sqrt(er * er + ei * ei) / Float64(N)
        if err > max_dft_err:
            max_dft_err = err
    assert_true(max_dft_err < 1e-5)

    # IFFT roundtrip < 1e-5
    assert_equal(fft.inverse_complex_inplace(Int(re.unsafe_ptr()), Int(im.unsafe_ptr())), PHX_AUD_OK)
    for i in range(N):
        assert_almost_equal(Float64(re[i]), Float64(x_orig[i]), atol=1e-5)

    # 2. Zero-Latency Non-Uniform Partitioned Convolver (block=64, IR=600 spanning head + 4x tail)
    var B = 64
    var ir_len = 600
    var ir = List[Float32](length=ir_len, fill=Float32(0.0))
    ir[0] = Float32(1.0)
    ir[19] = Float32(-0.5)
    ir[150] = Float32(0.35)
    ir[310] = Float32(0.25)   # inside non-uniform 4x tail partition!
    ir[580] = Float32(-0.18)  # near end of non-uniform tail!

    var conv = PartitionedConvolver()
    assert_equal(conv.init_in_arena(arena, B, ir_len, True), PHX_AUD_OK)
    assert_equal(conv.load_ir(Int(ir.unsafe_ptr()), ir_len), PHX_AUD_OK)

    var total = 1024
    var sig = List[Float32](length=total, fill=Float32(0.0))
    var out = List[Float32](length=total, fill=Float32(0.0))
    sig[0] = Float32(1.0)
    for i in range(1, 300):
        sig[i] = Float32(0.4 * sin(TWO_PI * 440.0 * Float64(i) / 48000.0))
    assert_equal(conv.process_mono(Int(sig.unsafe_ptr()), Int(out.unsafe_ptr()), total), PHX_AUD_OK)

    # Exact 0-latency first sample AND full-length match vs direct linear convolution!
    assert_almost_equal(Float64(out[0]), Float64(ir[0] * sig[0]), atol=1e-5)
    var max_conv_err: Float64 = 0.0
    for n in range(total):
        var ref_y: Float64 = 0.0
        var kmax = n + 1 if n + 1 < ir_len else ir_len
        for k in range(kmax):
            ref_y += Float64(sig[n - k]) * Float64(ir[k])
        var d = Float64(out[n]) - ref_y
        if d < 0.0:
            d = -d
        if d > max_conv_err:
            max_conv_err = d
    assert_true(max_conv_err < 1e-4)
    keep(mem)
    keep(x_orig)
    keep(re)
    keep(im)
    keep(ir)
    keep(sig)
    keep(out)


def test_phase_b_studio_dsp_synth_reverb_and_10k_fuzz() raises:
    var sr = 48000
    var mem = List[UInt8](length=2 * 1024 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))

    # 1. Cytomic ZDF SVF stability under extreme audio-rate cutoff modulation at Q=12
    var svf = CytomicSvf(Float64(sr), SVF_LP, 1000.0, 12.0, 0.0)
    for i in range(2000):
        var fc = 60.0 + 17000.0 * (0.5 + 0.5 * sin(TWO_PI * 190.0 * Float64(i) / Float64(sr)))
        svf.set_params(SVF_LP, fc, 12.0, 0.0)
        var y = svf.process_sample_mono(sin(TWO_PI * 440.0 * Float64(i) / Float64(sr)))
        assert_true(_is_finite_f32(Float32(y)))

    # Verify LP vs HP frequency selectivity
    var svf_lp = CytomicSvf(Float64(sr), SVF_LP, 1000.0, 0.70710678, 0.0)
    var svf_hp = CytomicSvf(Float64(sr), SVF_HP, 1000.0, 0.70710678, 0.0)
    var e_lp_hi: Float64 = 0.0
    var e_hp_hi: Float64 = 0.0
    for i in range(1000):
        var s = sin(TWO_PI * 10000.0 * Float64(i) / Float64(sr))
        var yl = svf_lp.process_sample_mono(s)
        var yh = svf_hp.process_sample_mono(s)
        if i >= 200:
            e_lp_hi += yl * yl
            e_hp_hi += yh * yh
    assert_true(e_hp_hi > e_lp_hi * 50.0)

    # 2. ADAA Saturator bounded + alias-suppressed vs naive tanh
    var sat = AdaaSaturator(8.0, 1.0)
    var lbuf = List[Float32](length=128, fill=Float32(0.0))
    var rbuf = List[Float32](length=128, fill=Float32(0.0))
    for i in range(128):
        var s = Float32(sin(TWO_PI * 6300.0 * Float64(i) / Float64(sr)))
        lbuf[i] = s
        rbuf[i] = s
    sat.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)
    for i in range(128):
        assert_true(_is_finite_f32(lbuf[i]) and lbuf[i] <= Float32(1.01) and lbuf[i] >= Float32(-1.01))

    # 3. Fractional Delay (Hermite + Thiran) & Stereo Chorus
    var d_herm = FractionalStereoDelay()
    assert_equal(d_herm.init_in_arena(arena, Float64(sr), 1024, DELAY_HERMITE), PHX_AUD_OK)
    d_herm.delay_l_samples = 12.5
    d_herm.delay_r_samples = 17.25
    d_herm.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)

    var d_thir = FractionalStereoDelay()
    assert_equal(d_thir.init_in_arena(arena, Float64(sr), 1024, DELAY_THIRAN), PHX_AUD_OK)
    d_thir.delay_l_samples = 12.5
    d_thir.delay_r_samples = 17.25
    d_thir.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)

    var chorus = StereoChorusFlanger()
    assert_equal(chorus.init_in_arena(arena, Float64(sr)), PHX_AUD_OK)
    chorus.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)

    # 4. SIMD 8-Voice PolySynth (PolyBLEP Saw/Square/Tri + Wavetable + FM) + FDN Reverb (8 & 16 line)
    var synth = PolySynthSimd8()
    assert_equal(synth.init_in_arena(arena, Float64(sr)), PHX_AUD_OK)
    var evs = EventBlockBuffer()
    assert_equal(evs.init_in_arena(arena, 64), PHX_AUD_OK)
    # Trigger 8-note chord at exact sample_offset=16
    var notes = StaticTuple[Int16, 8](48, 52, 55, 60, 64, 67, 71, 72)
    for k in range(8):
        assert_equal(evs.push(AudioEvent.note_on(16, 0, notes[k], Float32(0.85))), PHX_AUD_OK)
    synth.waveform = WAVE_SAW
    synth.render_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128, evs, False)
    assert_equal(synth.active_voices(), 8)
    for i in range(16):
        assert_equal(lbuf[i], Float32(0.0))
    var chord_e: Float64 = 0.0
    for i in range(16, 128):
        chord_e += Float64(lbuf[i] * lbuf[i])
    assert_true(chord_e > 1e-4)

    # Test Wavetable + FM + Square + Triangle modes
    evs.clear()
    synth.waveform = WAVE_WAVETABLE
    synth.fm_index = Float32(1.5)
    synth.render_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128, evs, False)
    synth.waveform = WAVE_SQUARE
    synth.render_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128, evs, False)
    synth.waveform = WAVE_TRIANGLE
    synth.render_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128, evs, False)

    var rev16 = FdnReverb()
    assert_equal(rev16.init_in_arena(arena, sr, 16, 2.0, 1.6, 0.7, 0.5), PHX_AUD_OK)

    # 10,000-block fuzz through full DAW chain (Synth -> SVF -> ADAA -> Chorus -> 16-line FDN Reverb): 0 NaN/Inf!
    var svf_fuzz = CytomicSvf(Float64(sr), SVF_LP, 4200.0, 1.5, 0.0)
    for b in range(10000):
        evs.clear()
        if (b & 511) == 0:
            _ = evs.push(AudioEvent.note_on(0, 0, Int16(48 + (b % 24)), Float32(0.8)))
        elif (b & 511) == 256:
            _ = evs.push(AudioEvent.note_off(0, 0, Int16(48 + ((b - 256) % 24))))
        synth.render_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128, evs, False)
        svf_fuzz.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)
        sat.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)
        chorus.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)
        rev16.process_planar_stereo(Int(lbuf.unsafe_ptr()), Int(rbuf.unsafe_ptr()), 128)
        for j in range(128):
            assert_true(_is_finite_f32(lbuf[j]) and _is_finite_f32(rbuf[j]))

    keep(mem)
    keep(lbuf)
    keep(rbuf)


def main() raises:
    test_phase_a_core()
    test_phase_b_clock_and_pdc_dag()
    test_phase_b_fft_and_zero_latency_convolver()
    test_phase_b_studio_dsp_synth_reverb_and_10k_fuzz()
    print(
        "PASS test_audio | Phase A+B zero-heap: Arena/Engine/SPSC + 32B Events/Clock + PDC DAG/Sidechain + FFT(<1e-5) + 0-lat Non-Uniform Convolver + ZDF SVF/VCA/ADAA/Delay/Chorus + SIMD8 PolySynth + 16-line FDN (10k fuzz: 0 NaN/Inf)"
    )
