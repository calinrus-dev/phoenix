"""Zero-PAL tests for `ClipMixer`: rate conversion, loops, pan, voice handles, buses and capacity limits."""

from std.benchmark import keep
from std.math import log10, sin, sqrt
from std.memory import bitcast
from std.testing import assert_almost_equal, assert_equal, assert_true
from phx_audio import (
    AudioArena,
    BUS_MASTER,
    BUS_MUSIC,
    BUS_SFX,
    ClipMixer,
    PHX_AUD_ERR_FORMAT,
    PHX_AUD_ERR_FULL,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    db_to_linear,
    encode_wav_f32_to_memory,
    wav_encoded_size,
    write_wav_header_memory,
)

comptime TWO_PI: Float64 = 6.28318530717958647692
comptime MIX_RATE: Int = 48000


def _tone(rate: Int, channels: Int, frames: Int, freq: Float64) -> List[Float32]:
    """Sine with amplitude 0.5 on the left channel and 0.25 on the right."""
    var pcm = List[Float32](length=frames * channels, fill=Float32(0.0))
    for i in range(frames):
        var s = 0.5 * sin(TWO_PI * freq * Float64(i) / Float64(rate))
        pcm[i * channels] = Float32(s)
        if channels == 2:
            pcm[i * channels + 1] = Float32(0.5 * s)
    return pcm^


def _encode(ref pcm: List[Float32], channels: Int, rate: Int, bits: Int) raises -> List[UInt8]:
    var frames = len(pcm) // channels
    var size = wav_encoded_size(frames, channels, bits)
    var wav = List[UInt8](length=size, fill=0)
    var written = encode_wav_f32_to_memory(
        Int(pcm.unsafe_ptr()), frames, channels, rate, bits, Int(wav.unsafe_ptr()), size
    )
    assert_equal(written, size)
    keep(pcm)
    return wav^


def _constant_wav(value: Float32, channels: Int) raises -> List[UInt8]:
    """64 frames of `value` at the mixer rate, which makes every gain readable in the output."""
    var pcm = List[Float32](length=64 * channels, fill=value)
    return _encode(pcm, channels, MIX_RATE, 32)


def _rms(ref samples: List[Float32], channels: Int, channel: Int, start: Int, frames: Int) -> Float64:
    var acc: Float64 = 0.0
    for i in range(start, start + frames):
        var s = Float64(samples[i * channels + channel])
        acc += s * s
    return sqrt(acc / Float64(frames))


def _db(ratio: Float64) -> Float64:
    return 20.0 * log10(ratio)


def _check_conversion(rate: Int, channels: Int, bits: Int) raises:
    """Plays half a second of a 1 kHz tone at 48 kHz and compares length, level and frequency."""
    var mem = List[UInt8](length=1024 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))
    var mixer = ClipMixer()
    assert_equal(mixer.init_in_arena(arena, MIX_RATE), PHX_AUD_OK)

    var pcm = _tone(rate, channels, rate // 2, 1000.0)
    var wav = _encode(pcm, channels, rate, bits)
    var clip = mixer.load_wav(arena, Span(wav))
    assert_equal(clip.status(), PHX_AUD_OK)
    var voice = mixer.play_clip(clip)

    # Half a second is exactly 24000 output frames at every clip rate.
    var out = List[Float32](length=24000 * 2, fill=Float32(0.0))
    var out_addr = Int(out.unsafe_ptr())
    assert_equal(mixer.mix_block(out_addr, 23999), PHX_AUD_OK)
    assert_true(mixer.is_playing(voice))
    assert_equal(mixer.mix_block(out_addr + 23999 * 8, 1), PHX_AUD_OK)
    assert_true(not mixer.is_playing(voice))
    keep(mem)

    # 480 whole cycles that start half a cycle away from a rising edge.
    var first = 504
    var frames = 23040
    var in_left = _rms(pcm, channels, 0, 0, rate // 2)
    var out_left = _rms(out, 2, 0, first, frames)
    var out_right = _rms(out, 2, 1, first, frames)
    if channels == 1:
        var power = sqrt(out_left * out_left + out_right * out_right)
        assert_almost_equal(_db(power / in_left), 0.0, atol=0.1)
    else:
        var in_right = _rms(pcm, channels, 1, 0, rate // 2)
        assert_almost_equal(_db(out_left / in_left), 0.0, atol=0.1)
        assert_almost_equal(_db(out_right / in_right), 0.0, atol=0.1)

    var rising = 0
    for i in range(first + 1, first + frames):
        if out[i * 2 - 2] < Float32(0.0) and out[i * 2] >= Float32(0.0):
            rising += 1
    assert_equal(rising, 480)


def test_rate_conversion() raises:
    _check_conversion(44100, 1, 16)
    _check_conversion(44100, 2, 32)
    _check_conversion(22050, 2, 16)
    _check_conversion(48000, 1, 32)
    _check_conversion(96000, 2, 32)


def test_loops_are_seamless() raises:
    var mem = List[UInt8](length=256 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))
    var mixer = ClipMixer()
    assert_equal(mixer.init_in_arena(arena, MIX_RATE), PHX_AUD_OK)
    var out = List[Float32](length=48000 * 2, fill=Float32(0.0))
    var out_addr = Int(out.unsafe_ptr())

    # 20 cycles in 1000 frames at 44.1 kHz. A pass lasts 1088.4 output frames, so the seam lands on a
    # different fraction of a frame each time; any gap or repeat breaks the phase of the sine.
    var tone = _tone(44100, 2, 1000, 882.0)
    var tone_wav = _encode(tone, 2, 44100, 32)
    var tone_clip = mixer.load_wav(arena, Span(tone_wav))
    var converted = mixer.play_clip(tone_clip, looping=True)
    for b in range(96):
        assert_equal(mixer.mix_block(out_addr + b * 500 * 8, 500), PHX_AUD_OK)
    for i in range(48000):
        var want = 0.5 * sin(TWO_PI * 882.0 * Float64(i) / Float64(MIX_RATE))
        assert_almost_equal(Float64(out[i * 2]), want, atol=1e-3)
    assert_true(mixer.is_playing(converted))
    assert_equal(mixer.stop_voice(converted, 0.0), PHX_AUD_OK)

    # At the mixer rate the samples come out untouched across blocks and passes.
    var exact = _tone(MIX_RATE, 2, 480, 1000.0)
    var exact_wav = _encode(exact, 2, MIX_RATE, 32)
    var exact_clip = mixer.load_wav(arena, Span(exact_wav))
    var direct = mixer.play_clip(exact_clip, looping=True)
    for b in range(6):
        assert_equal(mixer.mix_block(out_addr + b * 333 * 8, 333), PHX_AUD_OK)
    assert_true(mixer.is_playing(direct))
    for i in range(6 * 333):
        assert_equal(out[i * 2], exact[(i % 480) * 2])
        assert_equal(out[i * 2 + 1], exact[(i % 480) * 2 + 1])
    keep(mem)


def test_pan_keeps_power_constant() raises:
    var mem = List[UInt8](length=64 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))
    var mixer = ClipMixer()
    assert_equal(mixer.init_in_arena(arena, MIX_RATE), PHX_AUD_OK)
    var wav = _constant_wav(Float32(0.5), 1)
    var clip = mixer.load_wav(arena, Span(wav))
    var out = List[Float32](length=16 * 2, fill=Float32(0.0))

    for k in range(5):
        var voice = mixer.play_clip(clip, pan=0.5 * Float64(k) - 1.0)
        assert_equal(mixer.mix_block(Int(out.unsafe_ptr()), 16), PHX_AUD_OK)
        var left = Float64(out[0])
        var right = Float64(out[1])
        assert_almost_equal(left * left + right * right, 0.25, atol=1e-6)
        if k == 0:
            assert_almost_equal(right, 0.0, atol=1e-6)
        elif k == 2:
            assert_almost_equal(left, right, atol=1e-6)
        elif k == 4:
            assert_almost_equal(left, 0.0, atol=1e-6)
        assert_equal(mixer.stop_voice(voice, 0.0), PHX_AUD_OK)
    keep(mem)


def test_stop_and_fade_by_handle() raises:
    var mem = List[UInt8](length=64 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))
    var mixer = ClipMixer()
    assert_equal(mixer.init_in_arena(arena, MIX_RATE), PHX_AUD_OK)
    var quarter_wav = _constant_wav(Float32(0.25), 2)
    var half_wav = _constant_wav(Float32(0.5), 2)
    var quarter = mixer.load_wav(arena, Span(quarter_wav))
    var half = mixer.load_wav(arena, Span(half_wav))
    var out = List[Float32](length=64 * 2, fill=Float32(0.0))
    var out_addr = Int(out.unsafe_ptr())

    var stopped = mixer.play_clip(quarter, looping=True)
    var kept = mixer.play_clip(half, looping=True)
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    assert_equal(out[0], Float32(0.75))
    assert_equal(out[127], Float32(0.75))

    # 1 ms is 48 frames: the stopped voice fades without a step and the other one is left alone.
    assert_equal(mixer.stop_voice(stopped, 1.0), PHX_AUD_OK)
    assert_true(mixer.is_playing(stopped))
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    var previous = Float32(0.75)
    for i in range(64):
        var step = previous - out[i * 2]
        assert_true(step >= Float32(0.0) and step < Float32(0.0053))
        previous = out[i * 2]
    assert_equal(previous, Float32(0.5))
    assert_true(not mixer.is_playing(stopped))
    assert_true(mixer.is_playing(kept))
    assert_equal(mixer.active_voices(), 1)

    # The next play reuses the slot, and the old handle must not reach it.
    var reused = mixer.play_clip(quarter, looping=True)
    assert_equal(reused.slot, stopped.slot)
    assert_equal(mixer.stop_voice(stopped), PHX_AUD_ERR_INVALID)
    assert_true(mixer.is_playing(reused))

    assert_equal(mixer.fade_voice(kept, 0.5, 1.0), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    assert_equal(out[126], Float32(0.5))
    assert_equal(mixer.active_voices(), 2)

    # A fade cancels a stop that is still running.
    assert_equal(mixer.stop_voice(kept, 1.0), PHX_AUD_OK)
    assert_equal(mixer.fade_voice(kept, 1.0, 1.0), PHX_AUD_OK)
    assert_equal(mixer.stop_voice(reused, 0.0), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    assert_true(mixer.is_playing(kept))
    assert_equal(out[126], Float32(0.5))
    keep(mem)


def test_bus_gain_mute_and_meter() raises:
    var mem = List[UInt8](length=128 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))
    var mixer = ClipMixer()
    assert_equal(mixer.init_in_arena(arena, MIX_RATE), PHX_AUD_OK)
    var flat_wav = _constant_wav(Float32(0.5), 2)
    var flat = mixer.load_wav(arena, Span(flat_wav))
    var tone = _tone(MIX_RATE, 2, 480, 1000.0)
    var tone_wav = _encode(tone, 2, MIX_RATE, 32)
    var tone_clip = mixer.load_wav(arena, Span(tone_wav))
    var out = List[Float32](length=4800 * 2, fill=Float32(1.0))
    var out_addr = Int(out.unsafe_ptr())

    # Muting a silent bus is immediate, so a clip started right after it does not leak a fade.
    assert_equal(mixer.set_bus_mute(BUS_MUSIC, True), PHX_AUD_OK)
    var music = mixer.play_clip(flat, bus_id=BUS_MUSIC, looping=True)
    assert_equal(mixer.mix_block(out_addr, 480), PHX_AUD_OK)
    for i in range(480 * 2):
        assert_equal(out[i], Float32(0.0))

    # On a bus that is playing, 10 ms of ramp turn into 480 equal steps that end on the target.
    assert_equal(mixer.set_bus_mute(BUS_MUSIC, False), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 480), PHX_AUD_OK)
    var previous = Float32(0.0)
    for i in range(480):
        var step = out[i * 2] - previous
        assert_true(step > Float32(0.0) and step < Float32(0.0011))
        previous = out[i * 2]
    assert_equal(previous, Float32(0.5))
    assert_equal(mixer.stop_voice(music, 0.0), PHX_AUD_OK)

    var sfx = mixer.play_clip(tone_clip, looping=True)
    assert_equal(mixer.mix_block(out_addr, 4800), PHX_AUD_OK)
    var reference = _rms(out, 2, 0, 0, 4800)
    assert_almost_equal(mixer.bus_rms(BUS_SFX)[0], reference, atol=1e-6)
    assert_almost_equal(mixer.bus_rms(BUS_SFX)[1], 0.5 * reference, atol=1e-6)
    assert_equal(mixer.bus_rms(BUS_MUSIC)[0], 0.0)

    assert_equal(mixer.set_bus_gain(BUS_SFX, db_to_linear(-6.0)), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 480), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 4800), PHX_AUD_OK)
    assert_almost_equal(_db(_rms(out, 2, 0, 0, 4800) / reference), -6.0, atol=0.1)

    assert_equal(mixer.set_bus_gain(BUS_MASTER, db_to_linear(-6.0)), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 480), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 4800), PHX_AUD_OK)
    assert_almost_equal(_db(_rms(out, 2, 0, 0, 4800) / reference), -12.0, atol=0.1)

    assert_equal(mixer.set_bus_mute(BUS_SFX, True), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 480), PHX_AUD_OK)
    assert_equal(mixer.mix_block(out_addr, 4800), PHX_AUD_OK)
    for i in range(4800 * 2):
        assert_equal(out[i], Float32(0.0))
    assert_equal(mixer.bus_rms(BUS_SFX)[0], 0.0)
    assert_true(mixer.is_playing(sfx))

    assert_equal(mixer.set_bus_gain(9, 1.0), PHX_AUD_ERR_INVALID)
    assert_equal(mixer.set_bus_mute(-1, True), PHX_AUD_ERR_INVALID)
    keep(mem)


def test_full_bank_and_voice_pool_are_reported() raises:
    var out = List[Float32](length=64 * 2, fill=Float32(0.0))
    var out_addr = Int(out.unsafe_ptr())
    var idle = ClipMixer()
    assert_equal(idle.mix_block(out_addr, 64), PHX_AUD_ERR_NOT_READY)

    # Room for two voices, two clips and little else.
    var budget = ClipMixer.required_bytes(64, 2, 3, 2) + 2048
    var mem = List[UInt8](length=budget, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), budget)
    var mixer = ClipMixer()
    assert_equal(mixer.init_in_arena(arena, MIX_RATE, 64, 2, 3, 2), PHX_AUD_OK)

    # Unsupported layouts and empty files are format errors, not capacity drops.
    var surround = _constant_wav(Float32(0.5), 3)
    assert_equal(mixer.load_wav(arena, Span(surround)).status(), PHX_AUD_ERR_FORMAT)
    var empty = List[UInt8](length=44, fill=0)
    assert_equal(write_wav_header_memory(Int(empty.unsafe_ptr()), 44, MIX_RATE, 1, 16, 0), 44)
    assert_equal(mixer.load_wav(arena, Span(empty)).status(), PHX_AUD_ERR_FORMAT)
    assert_equal(mixer.bank.dropped_clips, 0)

    # A clip that does not fit reports it and leaves the arena free for smaller ones.
    var used = arena.used_bytes()
    var large = _tone(44100, 2, 2000, 882.0)
    var large_wav = _encode(large, 2, 44100, 16)
    assert_equal(mixer.load_wav(arena, Span(large_wav)).status(), PHX_AUD_ERR_OOM)
    assert_equal(mixer.bank.dropped_clips, 1)
    assert_equal(arena.used_bytes(), used)

    var wav = _constant_wav(Float32(0.25), 1)
    var first = mixer.load_wav(arena, Span(wav))
    var second = mixer.load_wav(arena, Span(wav))
    assert_true(first.is_ok() and second.is_ok())
    var third = mixer.load_wav(arena, Span(wav))
    assert_equal(third.status(), PHX_AUD_ERR_FULL)
    assert_equal(mixer.bank.dropped_clips, 2)

    var a = mixer.play_clip(first, looping=True)
    var b = mixer.play_clip(second, looping=True)
    assert_true(a.is_ok() and b.is_ok())
    assert_equal(mixer.play_clip(first).status(), PHX_AUD_ERR_FULL)
    assert_equal(mixer.dropped_voices, 1)
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    assert_true(mixer.is_playing(a) and mixer.is_playing(b))

    # A free voice makes room again. Refusals that are not about capacity do not count as drops.
    assert_equal(mixer.stop_voice(a, 0.0), PHX_AUD_OK)
    assert_equal(mixer.play_clip(third).status(), PHX_AUD_ERR_INVALID)
    assert_equal(mixer.play_clip(first, bus_id=3).status(), PHX_AUD_ERR_INVALID)
    assert_true(mixer.play_clip(first).is_ok())
    assert_equal(mixer.dropped_voices, 1)
    keep(mem)
    keep(out)


def test_bad_samples_and_gains_stay_finite() raises:
    var mem = List[UInt8](length=64 * 1024, fill=0)
    var arena = AudioArena(Int(mem.unsafe_ptr()), len(mem))
    var mixer = ClipMixer()
    assert_equal(mixer.init_in_arena(arena, MIX_RATE), PHX_AUD_OK)
    var out = List[Float32](length=64 * 2, fill=Float32(0.0))
    var out_addr = Int(out.unsafe_ptr())
    var nan32 = bitcast[DType.float32, 1](UInt32(0x7FC00000))
    var nan64 = bitcast[DType.float64, 1](UInt64(0x7FF8000000000000))

    # One NaN sample costs that sample, not the rest of the mix.
    var pcm = List[Float32](length=64 * 2, fill=Float32(0.5))
    pcm[10 * 2] = nan32
    var wav = _encode(pcm, 2, MIX_RATE, 32)
    var clip = mixer.load_wav(arena, Span(wav))
    var voice = mixer.play_clip(clip, looping=True)
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    assert_equal(out[9 * 2], Float32(0.5))
    assert_equal(out[10 * 2], Float32(0.0))
    assert_equal(out[11 * 2], Float32(0.5))
    assert_equal(mixer.stop_voice(voice, 0.0), PHX_AUD_OK)

    var no_pan = mixer.play_clip(clip, pan=nan64, looping=True)
    var no_gain = mixer.play_clip(clip, gain=nan64, looping=True)
    assert_true(no_pan.is_ok() and no_gain.is_ok())
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    assert_equal(out[0], Float32(0.5))
    assert_equal(out[1], Float32(0.5))
    assert_equal(mixer.stop_voice(no_pan, 0.0), PHX_AUD_OK)
    assert_equal(mixer.stop_voice(no_gain, 0.0), PHX_AUD_OK)

    # Two finite samples can still overflow Float32 when they add up.
    var huge_wav = _constant_wav(Float32(3e38), 2)
    var huge = mixer.load_wav(arena, Span(huge_wav))
    assert_true(mixer.play_clip(huge).is_ok() and mixer.play_clip(huge).is_ok())
    assert_equal(mixer.mix_block(out_addr, 64), PHX_AUD_OK)
    assert_equal(out[0], Float32(0.0))
    keep(mem)


def test_output_ignores_block_size_and_layout() raises:
    var mem_a = List[UInt8](length=128 * 1024, fill=0)
    var mem_b = List[UInt8](length=128 * 1024, fill=0)
    var arena_a = AudioArena(Int(mem_a.unsafe_ptr()), len(mem_a))
    var arena_b = AudioArena(Int(mem_b.unsafe_ptr()), len(mem_b))
    var whole = ClipMixer()
    var split = ClipMixer()
    assert_equal(whole.init_in_arena(arena_a, MIX_RATE, 512), PHX_AUD_OK)
    assert_equal(split.init_in_arena(arena_b, MIX_RATE, 64), PHX_AUD_OK)

    var tone = _tone(44100, 2, 700, 630.0)
    var wav = _encode(tone, 2, 44100, 16)
    var clip_a = whole.load_wav(arena_a, Span(wav))
    var clip_b = split.load_wav(arena_b, Span(wav))
    assert_true(whole.play_clip(clip_a, 0.8, 0.3, looping=True).is_ok())
    assert_true(split.play_clip(clip_b, 0.8, 0.3, looping=True).is_ok())

    # Interleaved in two calls against planar in 40 of them, with a gain ramp across the boundary.
    var stereo = List[Float32](length=4000 * 2, fill=Float32(0.0))
    var left = List[Float32](length=4000, fill=Float32(0.0))
    var right = List[Float32](length=4000, fill=Float32(0.0))
    var stereo_addr = Int(stereo.unsafe_ptr())
    var left_addr = Int(left.unsafe_ptr())
    var right_addr = Int(right.unsafe_ptr())
    assert_equal(whole.mix_block(stereo_addr, 2000), PHX_AUD_OK)
    assert_equal(whole.set_bus_gain(BUS_SFX, 0.25), PHX_AUD_OK)
    assert_equal(whole.mix_block(stereo_addr + 2000 * 8, 2000), PHX_AUD_OK)
    for b in range(40):
        if b == 20:
            assert_equal(split.set_bus_gain(BUS_SFX, 0.25), PHX_AUD_OK)
        assert_equal(
            split.mix_block_planar(left_addr + b * 100 * 4, right_addr + b * 100 * 4, 100), PHX_AUD_OK
        )
    for i in range(4000):
        assert_almost_equal(Float64(left[i]), Float64(stereo[i * 2]), atol=1e-6)
        assert_almost_equal(Float64(right[i]), Float64(stereo[i * 2 + 1]), atol=1e-6)
    keep(mem_a)
    keep(mem_b)


def main() raises:
    test_rate_conversion()
    test_loops_are_seamless()
    test_pan_keeps_power_constant()
    test_stop_and_fade_by_handle()
    test_bus_gain_mute_and_meter()
    test_full_bank_and_voice_pool_are_reported()
    test_bad_samples_and_gains_stay_finite()
    test_output_ignores_block_size_and_layout()
    print(
        "PASS test_audio_clips | 22.05/44.1/48/96 kHz clips at 48 kHz within 0.1 dB, seamless loops, pan law, voice handles, bus gain and mute, refused loads and plays counted"
    )
