"""Freestanding Zero-Heap recorded clips: WAV bank, rate-converted voices and a stereo bus mixer.

`ClipMixer` is the entry point. `load_wav` decodes a clip into the caller's `AudioArena`, `play_clip`
starts it on a bus, and `mix_block` renders stereo output:

    voices -> bus gain (Music, SFX, ...) -> Master gain -> output

Clips keep the sample rate they were recorded at. A voice reads its clip through the
`PolyphaseResampler` filter with an integer cursor (frame plus remainder), so the pitch never drifts
and a loop wraps at the exact fraction of a frame where the clip ends.

There are no locks: call `mix_block` and the control methods from the same thread. The output is not
limited, so run `TruePeakLimiter` after it when voices can add up past full scale.
"""

from std.math import pow, sqrt
from std.sys import size_of
from .arena import (
    ptr_imm,
    ptr_mut,
    AUDIO_ALIGN,
    AudioArena,
    AudioBlock,
    PHX_AUD_ERR_FORMAT,
    PHX_AUD_ERR_FULL,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
    sanitize_f64_scalar,
)
from .resampler import PolyphaseResampler, RESAMP_HALF, RESAMP_TAPS
from .spatial import ConstantPowerPanner
from .voices import AudioClipDesc
from .wav_mem import decode_wav_memory_to_f32, parse_wav_memory

comptime BUS_MASTER: Int = 0  # every other bus is mixed into it
comptime BUS_MUSIC: Int = 1
comptime BUS_SFX: Int = 2

comptime VOICE_FADE_MS: Float64 = 5.0
comptime BUS_FADE_MS: Float64 = 10.0

# Silence for the filter taps on both sides of the samples, followed by the loop seam.
comptime CLIP_PAD_FRAMES: Int = 2 * RESAMP_HALF + 2 * RESAMP_TAPS


@always_inline
def db_to_linear(db: Float64) -> Float64:
    return pow(10.0, db / 20.0)


@always_inline
def _valid_gain(gain: Float64) -> Float64:
    """Maps negative, NaN and infinite gains to silence."""
    var g = sanitize_f64_scalar(gain)
    return g if g > 0.0 else 0.0


@fieldwise_init
struct ClipId(Copyable, Movable, TrivialRegisterPassable):
    """A loaded clip, or the negative `PHX_AUD_ERR_*` code of a refused load."""

    var slot: Int32

    @always_inline
    def is_ok(self) -> Bool:
        return self.slot >= 0

    @always_inline
    def status(self) -> Int32:
        return PHX_AUD_OK if self.slot >= 0 else self.slot


@fieldwise_init
struct VoiceHandle(Copyable, Movable, TrivialRegisterPassable):
    """One play of a clip, or the negative `PHX_AUD_ERR_*` code of a refused play.

    `generation` makes the handle expire with its play, even after the voice slot is reused.
    """

    var slot: Int32
    var generation: UInt32

    @always_inline
    def is_ok(self) -> Bool:
        return self.slot >= 0

    @always_inline
    def status(self) -> Int32:
        return PHX_AUD_OK if self.slot >= 0 else self.slot


struct GainRamp(Copyable, Movable, TrivialRegisterPassable):
    """Linear gain ramp, computed back from the target so that it lands on it exactly."""

    var target: Float64
    var step: Float64
    var frames_left: Int

    def __init__(out self, gain: Float64 = 1.0):
        self.target = gain
        self.step = 0.0
        self.frames_left = 0

    def glide_to(mut self, target: Float64, frames: Int):
        """Reaches `target` after `frames` frames, or at once when `frames` is not positive."""
        var start = self.target - self.step * Float64(self.frames_left)
        self.target = target
        self.step = (target - start) / Float64(frames) if frames > 0 else 0.0
        self.frames_left = frames if frames > 0 else 0

    @always_inline
    def advance(mut self) -> Float32:
        """Moves one frame ahead and returns the gain for it."""
        if self.frames_left > 0:
            self.frames_left -= 1
        return Float32(self.target - self.step * Float64(self.frames_left))


struct ClipVoice(Copyable, Movable, TrivialRegisterPassable):
    """One playing clip, stored contiguously inside `AudioArena`."""

    var clip: AudioClipDesc
    var converter: PolyphaseResampler  # empty when the clip already has the mixer rate
    var active: Bool
    var releasing: Bool  # ends with the current gain ramp
    var generation: UInt32
    var bus_id: Int
    var frame: Int  # clip frame under the cursor
    var phase: Int  # distance past `frame`, in units of 1 / mixer rate
    var gain: GainRamp
    var pan_l: Float32
    var pan_r: Float32

    def __init__(out self):
        self.clip = AudioClipDesc.empty()
        self.converter = PolyphaseResampler()
        self.active = False
        self.releasing = False
        self.generation = 0
        self.bus_id = BUS_MASTER
        self.frame = 0
        self.phase = 0
        self.gain = GainRamp()
        self.pan_l = Float32(0.0)
        self.pan_r = Float32(0.0)

    def render_add(mut self, block: AudioBlock, sample_rate: Int, num_frames: Int):
        """Adds the next `num_frames` to `block`, and frees the voice on the last frame it plays."""
        var left = ptr_mut[Float32](block.channel_addr(0))
        var right = ptr_mut[Float32](block.channel_addr(1))
        var channels = self.clip.channels
        var frame_bytes = channels * 4
        var clip_frames = self.clip.num_frames
        var looping = self.clip.looping
        var resample = self.converter.is_initialized()
        var seam_addr = self.clip.pcm_addr + (clip_frames + RESAMP_HALF) * frame_bytes
        var step_frames = self.clip.sample_rate // sample_rate
        var step_phase = self.clip.sample_rate % sample_rate
        var inv_rate = 1.0 / Float64(sample_rate)
        var frame = self.frame
        var phase = self.phase
        var gain = self.gain

        for i in range(num_frames):
            var s: SIMD[DType.float32, 2]
            if resample:
                var first = frame - (RESAMP_HALF - 1)
                var window_addr = self.clip.pcm_addr + first * frame_bytes
                # Taps that reach past either end of a loop read the seam, where both ends are adjacent.
                if looping and first < 0:
                    window_addr = seam_addr + (first + RESAMP_TAPS) * frame_bytes
                elif looping and first + RESAMP_TAPS > clip_frames:
                    window_addr = seam_addr + (first + RESAMP_TAPS - clip_frames) * frame_bytes
                s = self.converter.filter_window(window_addr, channels, Float64(phase) * inv_rate)
            else:
                var src = ptr_imm[Float32](self.clip.pcm_addr + frame * frame_bytes)
                s = SIMD[DType.float32, 2](src[unsafe_offset=0], src[unsafe_offset=channels - 1])

            var g = gain.advance()
            left[unsafe_offset=i] = left[unsafe_offset=i] + s[0] * self.pan_l * g
            right[unsafe_offset=i] = right[unsafe_offset=i] + s[1] * self.pan_r * g

            frame += step_frames
            phase += step_phase
            if phase >= sample_rate:
                phase -= sample_rate
                frame += 1
            if looping and frame >= clip_frames:
                frame = frame % clip_frames
            if frame >= clip_frames or (self.releasing and gain.frames_left == 0):
                self.active = False
                return

        self.frame = frame
        self.phase = phase
        self.gain = gain


struct ClipBus(Copyable, Movable, TrivialRegisterPassable):
    """Stereo bus with a ramped gain, mute and a post-gain level meter."""

    var block: AudioBlock
    var gain: Float64  # kept while the bus is muted
    var muted: Bool
    var ramp: GainRamp
    var live: Bool  # a voice played through the bus in the last chunk
    var energy: SIMD[DType.float64, 2]  # sum of squares per channel over the last mix

    def __init__(out self):
        self.block = AudioBlock()
        self.gain = 1.0
        self.muted = False
        self.ramp = GainRamp()
        self.live = False
        self.energy = SIMD[DType.float64, 2](0.0)

    def retarget(mut self, fade_frames: Int):
        self.ramp.glide_to(0.0 if self.muted else self.gain, fade_frames)

    def apply_gain(mut self, num_frames: Int):
        """Applies the gain ramp to the block in place and meters the result."""
        var left = ptr_mut[Float32](self.block.channel_addr(0))
        var right = ptr_mut[Float32](self.block.channel_addr(1))
        var ramp = self.ramp
        var energy = self.energy
        for i in range(num_frames):
            var s = SIMD[DType.float32, 2](left[unsafe_offset=i], right[unsafe_offset=i]) * ramp.advance()
            left[unsafe_offset=i] = s[0]
            right[unsafe_offset=i] = s[1]
            var wide = s.cast[DType.float64]()
            energy += wide * wide
        self.ramp = ramp
        self.energy = energy


@fieldwise_init
struct _LoadedClip(Copyable, Movable, TrivialRegisterPassable):
    var desc: AudioClipDesc
    var converter: PolyphaseResampler  # empty when the clip already has the mixer rate


struct ClipBank(Copyable, Movable, TrivialRegisterPassable):
    """Fixed number of clip slots. Decoded samples stay in the arena until the caller resets it."""

    var clips_addr: Int  # [max_clips] _LoadedClip
    var max_clips: Int
    var num_clips: Int
    var sample_rate: Int  # mixer rate
    var dropped_clips: UInt32  # loads refused because no slot or arena memory was left

    def __init__(out self):
        self.clips_addr = 0
        self.max_clips = 0
        self.num_clips = 0
        self.sample_rate = 48000
        self.dropped_clips = 0

    @staticmethod
    def _clip_stride() -> Int:
        return align_up(size_of[_LoadedClip](), 16)

    @always_inline
    def _clip_ptr(self, idx: Int) -> Pointer[_LoadedClip, MutUntrackedOrigin]:
        return ptr_mut[_LoadedClip](self.clips_addr + idx * ClipBank._clip_stride())

    @staticmethod
    def required_bytes(max_clips: Int) -> Int:
        """Arena bytes for the slots. Add `clip_bytes` for every clip to load."""
        return align_up(max_clips * ClipBank._clip_stride(), AUDIO_ALIGN)

    @staticmethod
    def clip_bytes(num_frames: Int, channels: Int) -> Int:
        """Arena bytes for the samples of one clip.

        Add `PolyphaseResampler.required_bytes(1)` once if any clip is slower than the mixer, and once
        for each distinct rate above it. Clips at the mixer rate need no filter bank.
        """
        return align_up((num_frames + CLIP_PAD_FRAMES) * channels * 4, AUDIO_ALIGN)

    def init_in_arena(mut self, mut arena: AudioArena, sample_rate: Int, max_clips: Int) -> Int32:
        if sample_rate <= 0 or max_clips <= 0:
            return PHX_AUD_ERR_INVALID
        var addr = arena.alloc_bytes(max_clips * ClipBank._clip_stride())
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.clips_addr = addr
        self.max_clips = max_clips
        self.num_clips = 0
        self.sample_rate = sample_rate
        self.dropped_clips = 0
        return PHX_AUD_OK

    def load_wav(mut self, mut arena: AudioArena, wav: Span[UInt8, _]) -> ClipId:
        """Decodes a mono or stereo PCM16 or Float32 WAV of any sample rate into `arena`.

        `wav` can be released afterwards. Unsupported or empty data returns `PHX_AUD_ERR_FORMAT`. When
        no slot or no memory is left the load returns `PHX_AUD_ERR_FULL` or `PHX_AUD_ERR_OOM`, counts in
        `dropped_clips` and leaves the arena as it was.
        """
        var wav_addr = Int(wav.unsafe_ptr())
        var hdr = parse_wav_memory(wav_addr, len(wav))
        if not hdr.is_ok():
            return ClipId(hdr.status)
        if hdr.channels > 2 or hdr.num_frames == 0:
            return ClipId(PHX_AUD_ERR_FORMAT)
        if self.num_clips == self.max_clips:
            self.dropped_clips += 1
            return ClipId(PHX_AUD_ERR_FULL)

        var frames = hdr.num_frames
        var channels = hdr.channels
        var converter = self._shared_converter(hdr.sample_rate)
        var build_filter = hdr.sample_rate != self.sample_rate and not converter.is_initialized()
        var need = ClipBank.clip_bytes(frames, channels)
        if build_filter:
            need += PolyphaseResampler.required_bytes(1)
        if arena.remaining_bytes() < need:
            self.dropped_clips += 1
            return ClipId(PHX_AUD_ERR_OOM)
        if build_filter:
            _ = converter.init_in_arena(arena, hdr.sample_rate, self.sample_rate, 1)

        var frame_bytes = channels * 4
        var pcm_addr = arena.alloc_f32((frames + CLIP_PAD_FRAMES) * channels) + RESAMP_HALF * frame_bytes
        _ = decode_wav_memory_to_f32(wav_addr, len(wav), pcm_addr, frames * channels)
        var pcm = ptr_mut[Float32](pcm_addr)
        for i in range(frames * channels):
            pcm[unsafe_offset=i] = sanitize_f32_scalar(pcm[unsafe_offset=i])

        # Loop seam: the last RESAMP_TAPS frames of the clip followed by the first RESAMP_TAPS. Shorter
        # clips repeat until both halves are full.
        var seam = ptr_mut[Float32](pcm_addr + (frames + RESAMP_HALF) * frame_bytes)
        for i in range(2 * RESAMP_TAPS):
            var src = (i + RESAMP_TAPS * (frames - 1)) % frames
            for c in range(channels):
                seam[unsafe_offset=i * channels + c] = pcm[unsafe_offset=src * channels + c]

        var slot = self.num_clips
        self._clip_ptr(slot)[] = _LoadedClip(
            AudioClipDesc(pcm_addr, frames, channels, hdr.sample_rate, False), converter
        )
        self.num_clips += 1
        return ClipId(Int32(slot))

    def _shared_converter(self, sample_rate: Int) -> PolyphaseResampler:
        """Filter bank that an earlier clip built and `sample_rate` can use, or an empty one."""
        for i in range(self.num_clips):
            var other = self._clip_ptr(i)[]
            # Upsampling keeps the whole band, so the filter is the same for every lower rate.
            var both_below = other.desc.sample_rate < self.sample_rate and sample_rate < self.sample_rate
            if both_below or other.desc.sample_rate == sample_rate:
                return other.converter
        return PolyphaseResampler()


struct ClipMixer(Copyable, Movable, TrivialRegisterPassable):
    """Clip bank, voice pool and stereo buses behind one interface."""

    var sample_rate: Int
    var block_frames: Int
    var max_voices: Int
    var num_buses: Int  # 0 until `init_in_arena` succeeds
    var voices_addr: Int  # [max_voices] ClipVoice
    var buses_addr: Int  # [num_buses] ClipBus
    var bank: ClipBank
    var dropped_voices: UInt32  # plays refused because every voice was busy
    var metered_frames: Int

    def __init__(out self):
        self.sample_rate = 48000
        self.block_frames = 0
        self.max_voices = 0
        self.num_buses = 0
        self.voices_addr = 0
        self.buses_addr = 0
        self.bank = ClipBank()
        self.dropped_voices = 0
        self.metered_frames = 1

    @staticmethod
    def _voice_stride() -> Int:
        return align_up(size_of[ClipVoice](), 16)

    @staticmethod
    def _bus_stride() -> Int:
        return align_up(size_of[ClipBus](), 16)

    @always_inline
    def _voice_ptr(self, idx: Int) -> Pointer[ClipVoice, MutUntrackedOrigin]:
        return ptr_mut[ClipVoice](self.voices_addr + idx * ClipMixer._voice_stride())

    @always_inline
    def _bus_ptr(self, idx: Int) -> Pointer[ClipBus, MutUntrackedOrigin]:
        return ptr_mut[ClipBus](self.buses_addr + idx * ClipMixer._bus_stride())

    @staticmethod
    def required_bytes(
        block_frames: Int = 128, max_voices: Int = 64, num_buses: Int = 3, max_clips: Int = 64
    ) -> Int:
        """Arena bytes for the mixer without samples. Add `ClipBank.clip_bytes` for every clip to load."""
        return (
            ClipBank.required_bytes(max_clips)
            + align_up(max_voices * ClipMixer._voice_stride(), AUDIO_ALIGN)
            + align_up(num_buses * ClipMixer._bus_stride(), AUDIO_ALIGN)
            + num_buses * AudioBlock.required_bytes(block_frames, 2)
            + AUDIO_ALIGN
        )

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int = 48000,
        block_frames: Int = 128,
        max_voices: Int = 64,
        num_buses: Int = 3,
        max_clips: Int = 64,
    ) -> Int32:
        """Bus 0 is Master. The default three buses are `BUS_MASTER`, `BUS_MUSIC` and `BUS_SFX`."""
        if max_voices <= 0 or num_buses <= 0:
            return PHX_AUD_ERR_INVALID
        var rc = self.bank.init_in_arena(arena, sample_rate, max_clips)
        if rc != PHX_AUD_OK:
            return rc
        self.voices_addr = arena.alloc_bytes(max_voices * ClipMixer._voice_stride())
        self.buses_addr = arena.alloc_bytes(num_buses * ClipMixer._bus_stride())
        if self.voices_addr == 0 or self.buses_addr == 0:
            return PHX_AUD_ERR_OOM
        for v in range(max_voices):
            self._voice_ptr(v)[] = ClipVoice()
        for b in range(num_buses):
            var bus = ClipBus()
            rc = bus.block.init_in_arena(arena, block_frames, 2)
            if rc != PHX_AUD_OK:
                return rc
            self._bus_ptr(b)[] = bus

        self.sample_rate = sample_rate
        self.block_frames = block_frames
        self.max_voices = max_voices
        self.num_buses = num_buses
        self.dropped_voices = 0
        self.metered_frames = 1
        return PHX_AUD_OK

    def load_wav(mut self, mut arena: AudioArena, wav: Span[UInt8, _]) -> ClipId:
        """Adds a WAV held in memory to the bank. See `ClipBank.load_wav`."""
        return self.bank.load_wav(arena, wav)

    def play_clip(
        mut self,
        clip: ClipId,
        gain: Float64 = 1.0,
        pan: Float64 = 0.0,
        bus_id: Int = BUS_SFX,
        looping: Bool = False,
    ) -> VoiceHandle:
        """Starts a clip on the first frame of the next `mix_block`.

        `pan` goes from -1 (left) to 1 (right). Mono clips follow the constant-power law, which leaves
        each side at -3 dB in the center. Stereo clips use it as a balance with unity gain in the center.

        Voices are never stolen: when all of them are busy the play returns `PHX_AUD_ERR_FULL` and counts
        in `dropped_voices`.
        """
        if not clip.is_ok() or Int(clip.slot) >= self.bank.num_clips:
            return VoiceHandle(PHX_AUD_ERR_INVALID, 0)
        if bus_id < 0 or bus_id >= self.num_buses:
            return VoiceHandle(PHX_AUD_ERR_INVALID, 0)
        var slot = 0
        while slot < self.max_voices and self._voice_ptr(slot)[].active:
            slot += 1
        if slot == self.max_voices:
            self.dropped_voices += 1
            return VoiceHandle(PHX_AUD_ERR_FULL, 0)

        comptime SQRT2: Float64 = 1.4142135623730951
        var loaded = self.bank._clip_ptr(Int(clip.slot))[]
        var panner = ConstantPowerPanner(self.sample_rate, sanitize_f64_scalar(pan), 1.0, 0.0)
        var width = SQRT2 if loaded.desc.channels == 2 else 1.0
        var target = self._voice_ptr(slot)

        var voice = ClipVoice()
        voice.clip = loaded.desc
        voice.clip.looping = looping
        voice.converter = loaded.converter
        voice.active = True
        voice.generation = target[].generation + 1
        voice.bus_id = bus_id
        voice.gain = GainRamp(_valid_gain(gain))
        voice.pan_l = Float32(panner.target_l * width)
        voice.pan_r = Float32(panner.target_r * width)
        target[] = voice
        return VoiceHandle(Int32(slot), voice.generation)

    def is_playing(self, voice: VoiceHandle) -> Bool:
        """True until the last frame of the clip, or of its fade-out, has been mixed."""
        if not voice.is_ok() or Int(voice.slot) >= self.max_voices:
            return False
        var ptr = self._voice_ptr(Int(voice.slot))
        return ptr[].active and ptr[].generation == voice.generation

    def active_voices(self) -> Int:
        var count = 0
        for v in range(self.max_voices):
            if self._voice_ptr(v)[].active:
                count += 1
        return count

    def stop_voice(mut self, voice: VoiceHandle, fade_ms: Float64 = VOICE_FADE_MS) -> Int32:
        """Fades a voice out and frees it. Returns `PHX_AUD_ERR_INVALID` when it has already ended."""
        return self._ramp_voice(voice, 0.0, fade_ms, True)

    def fade_voice(mut self, voice: VoiceHandle, gain: Float64, fade_ms: Float64) -> Int32:
        """Ramps a voice to `gain` and keeps it playing, even if it was being stopped."""
        return self._ramp_voice(voice, gain, fade_ms, False)

    def _ramp_voice(
        mut self, voice: VoiceHandle, gain: Float64, fade_ms: Float64, release: Bool
    ) -> Int32:
        if not self.is_playing(voice):
            return PHX_AUD_ERR_INVALID
        var ptr = self._voice_ptr(Int(voice.slot))
        ptr[].gain.glide_to(_valid_gain(gain), self._fade_frames(fade_ms))
        ptr[].releasing = release
        if release and ptr[].gain.frames_left == 0:
            ptr[].active = False
        return PHX_AUD_OK

    @always_inline
    def _fade_frames(self, fade_ms: Float64) -> Int:
        return Int(Float64(self.sample_rate) * fade_ms * 0.001)

    def set_bus_gain(
        mut self, bus_id: Int, gain: Float64, fade_ms: Float64 = BUS_FADE_MS
    ) -> Int32:
        """Sets a linear bus gain; use `db_to_linear` for decibels.

        The change ramps over `fade_ms`. A bus that was silent in the previous block takes it at once.
        """
        if bus_id < 0 or bus_id >= self.num_buses:
            return PHX_AUD_ERR_INVALID
        var bus = self._bus_ptr(bus_id)
        bus[].gain = _valid_gain(gain)
        bus[].retarget(self._fade_frames(fade_ms))
        return PHX_AUD_OK

    def set_bus_mute(
        mut self, bus_id: Int, muted: Bool, fade_ms: Float64 = BUS_FADE_MS
    ) -> Int32:
        """Mutes a bus or restores its gain, with the same ramp as `set_bus_gain`. Voices keep running."""
        if bus_id < 0 or bus_id >= self.num_buses:
            return PHX_AUD_ERR_INVALID
        var bus = self._bus_ptr(bus_id)
        bus[].muted = muted
        bus[].retarget(self._fade_frames(fade_ms))
        return PHX_AUD_OK

    def bus_rms(self, bus_id: Int) -> SIMD[DType.float64, 2]:
        """RMS of the left and right channels after the bus gain, over the last `mix_block`."""
        if bus_id < 0 or bus_id >= self.num_buses:
            return SIMD[DType.float64, 2](0.0)
        return sqrt(self._bus_ptr(bus_id)[].energy * (1.0 / Float64(self.metered_frames)))

    def mix_block(mut self, interleaved_addr: Int, num_frames: Int) -> Int32:
        """Renders stereo Float32 frames (left, right, left, ...) over the contents of the buffer."""
        return self._mix(interleaved_addr, interleaved_addr + 4, 2, num_frames)

    def mix_block_planar(mut self, left_addr: Int, right_addr: Int, num_frames: Int) -> Int32:
        """Renders stereo Float32 frames over the contents of one buffer per channel."""
        return self._mix(left_addr, right_addr, 1, num_frames)

    def _mix(mut self, left_addr: Int, right_addr: Int, stride: Int, num_frames: Int) -> Int32:
        if self.num_buses == 0:
            return PHX_AUD_ERR_NOT_READY
        if left_addr == 0 or right_addr == 0 or num_frames <= 0:
            return PHX_AUD_ERR_INVALID
        for b in range(self.num_buses):
            self._bus_ptr(b)[].energy = SIMD[DType.float64, 2](0.0)
        self.metered_frames = num_frames

        var left = ptr_mut[Float32](left_addr)
        var right = ptr_mut[Float32](right_addr)
        var done = 0
        while done < num_frames:
            var frames = num_frames - done
            if frames > self.block_frames:
                frames = self.block_frames
            var master = self._mix_chunk(frames)
            var master_l = ptr_imm[Float32](master.channel_addr(0))
            var master_r = ptr_imm[Float32](master.channel_addr(1))
            for i in range(frames):
                var out = (done + i) * stride
                left[unsafe_offset=out] = sanitize_f32_scalar(master_l[unsafe_offset=i])
                right[unsafe_offset=out] = sanitize_f32_scalar(master_r[unsafe_offset=i])
            done += frames
        return PHX_AUD_OK

    def _mix_chunk(mut self, num_frames: Int) -> AudioBlock:
        """Mixes at most `block_frames` frames and returns the finished Master block."""
        for b in range(self.num_buses):
            var bus = self._bus_ptr(b)
            bus[].block.clear(num_frames)
            # A gain step cannot click on a bus that was silent, and a ramp would leak the old gain.
            if not bus[].live:
                bus[].ramp.frames_left = 0
            bus[].live = False

        for v in range(self.max_voices):
            var voice = self._voice_ptr(v)
            if voice[].active:
                var bus = self._bus_ptr(voice[].bus_id)
                bus[].live = True
                var block = bus[].block
                voice[].render_add(block, self.sample_rate, num_frames)

        var master = self._bus_ptr(BUS_MASTER)
        var master_block = master[].block
        for b in range(1, self.num_buses):
            var bus = self._bus_ptr(b)
            if bus[].live:
                bus[].apply_gain(num_frames)
                var block = bus[].block
                master_block.mix_add_gain(block, Float32(1.0), num_frames)
                master[].live = True
        if master[].live:
            master[].apply_gain(num_frames)
        return master_block
