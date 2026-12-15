"""Freestanding Zero-Heap Real-Time Multibus Audio Engine (VoicePool + Mixer + TruePeak + Metering).

Iron Law of the RT Audio Thread:
  - 0 malloc/free, 0 mutex/condvar, 0 syscalls, 0 NaN/Inf.
  - Lock-free SPSC `AudioCmdRing` (control -> RT) and `AudioMeterRing` (RT -> UI).
  - Master + up to 8 group/aux buses with 3-band Float64 EQ, aux sends, solo/mute, constant-power pan,
    Master BS.1770-4 True-Peak Limiter, and online Momentary/Short-Term/Integrated LUFS metering.
"""

from std.math import log10, sqrt
from std.utils import StaticTuple
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    AudioBlock,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
)
from .biquad import BiquadCoeffs, BiquadStereoState, RealtimeLoudnessMeter
from .limiter import TruePeakLimiter
from .ring import (
    AudioCmd,
    AudioCmdRing,
    AudioMeterRing,
    AudioMeterSnapshot,
    AudioPcmRing,
    CMD_BUS_SET_EQ_BAND,
    CMD_BUS_SET_GAIN_PAN,
    CMD_BUS_SET_MUTE_SOLO,
    CMD_BUS_SET_SEND,
    CMD_MASTER_CEILING,
    CMD_VOICE_PLAY_CLIP,
    CMD_VOICE_PLAY_STREAM,
    CMD_VOICE_SET_GAIN_PAN,
    CMD_VOICE_SET_PITCH,
    CMD_VOICE_STOP,
)
from .spatial import ConstantPowerPanner
from .voices import AudioClipDesc, VoicePool

comptime MAX_MIXER_BUSES: Int = 8  # Bus 0 = Master; Buses 1..7 = Group / Aux send buses
comptime MAX_REGISTERED_CLIPS: Int = 64
comptime MAX_REGISTERED_STREAMS: Int = 16


struct MixerBus(Copyable, Movable, TrivialRegisterPassable):
    """Single stereo mixer bus with 3-band Float64 EQ, aux send routing, solo/mute, and pan."""

    var block: AudioBlock
    var gain: Float32
    var muted: Bool
    var solo: Bool
    var panner: ConstantPowerPanner
    var eq_low: BiquadStereoState
    var eq_mid: BiquadStereoState
    var eq_high: BiquadStereoState
    var eq_enabled: Bool
    var sends: StaticTuple[Float32, MAX_MIXER_BUSES]

    def __init__(out self):
        self.block = AudioBlock()
        self.gain = Float32(1.0)
        self.muted = False
        self.solo = False
        self.panner = ConstantPowerPanner(48000, 0.0, 1.0, 5.0)
        self.eq_low = BiquadStereoState()
        self.eq_mid = BiquadStereoState()
        self.eq_high = BiquadStereoState()
        self.eq_enabled = False
        self.sends = StaticTuple[Float32, MAX_MIXER_BUSES](fill=Float32(0.0))

    def init_in_arena(
        mut self, mut arena: AudioArena, sample_rate: Int, block_frames: Int
    ) -> Int32:
        var rc = self.block.init_in_arena(arena, block_frames, 2)
        if rc != PHX_AUD_OK:
            return rc
        self.gain = Float32(1.0)
        self.muted = False
        self.solo = False
        self.panner = ConstantPowerPanner(sample_rate, 0.0, 1.0, 5.0)
        self.eq_low = BiquadStereoState()
        self.eq_mid = BiquadStereoState()
        self.eq_high = BiquadStereoState()
        self.eq_enabled = False
        self.sends = StaticTuple[Float32, MAX_MIXER_BUSES](fill=Float32(0.0))
        return PHX_AUD_OK

    def set_eq_band(
        mut self, sample_rate: Int, band: Int, freq_hz: Float64, gain_db: Float64, q: Float64
    ):
        var sr = Float64(sample_rate)
        if band == 0:
            self.eq_low.set_coeffs(BiquadCoeffs.low_shelf(sr, freq_hz, gain_db, q))
        elif band == 1:
            self.eq_mid.set_coeffs(BiquadCoeffs.peaking(sr, freq_hz, gain_db, q))
        elif band == 2:
            self.eq_high.set_coeffs(BiquadCoeffs.high_shelf(sr, freq_hz, gain_db, q))
        self.eq_enabled = True

    def process_bus_chain(mut self, frames: Int):
        var l_addr = self.block.channel_addr(0)
        var r_addr = self.block.channel_addr(1)
        if self.eq_enabled:
            self.eq_low.process_planar_stereo(l_addr, r_addr, frames)
            self.eq_mid.process_planar_stereo(l_addr, r_addr, frames)
            self.eq_high.process_planar_stereo(l_addr, r_addr, frames)
        self.panner.process_planar_stereo_inplace(l_addr, r_addr, frames)
        if self.gain != Float32(1.0):
            self.block.scale_inplace(self.gain, frames)


struct AudioEngine(Copyable, Movable):
    """Complete freestanding zero-heap real-time audio engine (Master + N buses + Voices + Limiter).

    Memory budget is 100% deterministic via `AudioEngine.required_bytes(...)` and allocated inside
    a caller-supplied `AudioArena`. Safe to execute inside hardware RT callbacks (PipeWire/ALSA/WASAPI).
    """

    var sample_rate: Int
    var block_frames: Int
    var num_buses: Int
    var initialized: Bool
    var voices: VoicePool
    var cmd_ring: AudioCmdRing
    var meter_ring: AudioMeterRing
    var buses: StaticTuple[MixerBus, MAX_MIXER_BUSES]
    var master_limiter: TruePeakLimiter
    var limiter_enabled: Bool
    var lufs_meter: RealtimeLoudnessMeter
    var clips: StaticTuple[AudioClipDesc, MAX_REGISTERED_CLIPS]
    var streams: StaticTuple[AudioPcmRing, MAX_REGISTERED_STREAMS]
    var stream_rates: StaticTuple[Int, MAX_REGISTERED_STREAMS]
    var frames_rendered: UInt64
    var xruns: UInt32
    var last_meter: AudioMeterSnapshot

    def __init__(out self):
        self.sample_rate = 48000
        self.block_frames = 128
        self.num_buses = 4
        self.initialized = False
        self.voices = VoicePool()
        self.cmd_ring = AudioCmdRing()
        self.meter_ring = AudioMeterRing()
        self.buses = StaticTuple[MixerBus, MAX_MIXER_BUSES](fill=MixerBus())
        self.master_limiter = TruePeakLimiter()
        self.limiter_enabled = True
        self.lufs_meter = RealtimeLoudnessMeter(48000)
        self.clips = StaticTuple[AudioClipDesc, MAX_REGISTERED_CLIPS](fill=AudioClipDesc.empty())
        self.streams = StaticTuple[AudioPcmRing, MAX_REGISTERED_STREAMS](fill=AudioPcmRing())
        self.stream_rates = StaticTuple[Int, MAX_REGISTERED_STREAMS](fill=48000)
        self.frames_rendered = 0
        self.xruns = 0
        self.last_meter = AudioMeterSnapshot.empty()

    @staticmethod
    def required_bytes(
        sample_rate: Int = 48000,
        block_frames: Int = 128,
        max_voices: Int = 64,
        num_buses: Int = 4,
        cmd_slots: Int = 256,
        meter_slots: Int = 64,
    ) -> Int:
        var nb = num_buses if num_buses <= MAX_MIXER_BUSES else MAX_MIXER_BUSES
        if nb < 1:
            nb = 1
        var total = VoicePool.required_bytes(max_voices)
        total += AudioCmdRing.required_bytes(cmd_slots)
        total += AudioMeterRing.required_bytes(meter_slots)
        total += nb * AudioBlock.required_bytes(block_frames, 2)
        total += TruePeakLimiter.required_bytes(sample_rate, 2, 3.0)
        return align_up(total + 512, AUDIO_ALIGN)

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int = 48000,
        block_frames: Int = 128,
        max_voices: Int = 64,
        num_buses: Int = 4,
        ceiling_dbtp: Float64 = -1.0,
        cmd_slots: Int = 256,
        meter_slots: Int = 64,
    ) -> Int32:
        if sample_rate <= 0 or block_frames <= 0 or block_frames > 4096:
            return PHX_AUD_ERR_INVALID
        if num_buses < 1 or num_buses > MAX_MIXER_BUSES:
            return PHX_AUD_ERR_INVALID

        var rc = self.voices.init_in_arena(arena, sample_rate, max_voices)
        if rc != PHX_AUD_OK:
            return rc
        rc = self.cmd_ring.init_in_arena(arena, cmd_slots)
        if rc != PHX_AUD_OK:
            return rc
        rc = self.meter_ring.init_in_arena(arena, meter_slots)
        if rc != PHX_AUD_OK:
            return rc
        for b in range(num_buses):
            var bus = MixerBus()
            rc = bus.init_in_arena(arena, sample_rate, block_frames)
            if rc != PHX_AUD_OK:
                return rc
            self.buses[b] = bus
        rc = self.master_limiter.init_in_arena(arena, sample_rate, 2, ceiling_dbtp, 3.0, 50.0)
        if rc != PHX_AUD_OK:
            return rc

        self.sample_rate = sample_rate
        self.block_frames = block_frames
        self.num_buses = num_buses
        self.limiter_enabled = True
        self.lufs_meter = RealtimeLoudnessMeter(sample_rate)
        self.frames_rendered = 0
        self.xruns = 0
        self.last_meter = AudioMeterSnapshot.empty()
        self.initialized = True
        return PHX_AUD_OK

    def register_clip(mut self, slot: Int, clip: AudioClipDesc) -> Int32:
        if slot < 0 or slot >= MAX_REGISTERED_CLIPS:
            return PHX_AUD_ERR_INVALID
        self.clips[slot] = clip
        return PHX_AUD_OK

    def register_stream(mut self, slot: Int, ring: AudioPcmRing, sample_rate: Int) -> Int32:
        if slot < 0 or slot >= MAX_REGISTERED_STREAMS or not ring.is_initialized():
            return PHX_AUD_ERR_INVALID
        self.streams[slot] = ring
        self.stream_rates[slot] = sample_rate if sample_rate > 0 else self.sample_rate
        return PHX_AUD_OK

    def push_command(self, cmd: AudioCmd) -> Int32:
        """Control thread: lock-free enqueue of a command for the RT thread."""
        return self.cmd_ring.try_push(cmd)

    def poll_meter(self, mut out_snap: AudioMeterSnapshot) -> Int32:
        """UI/control thread: lock-free dequeue of latest RT meter telemetry."""
        return self.meter_ring.try_pop(out_snap)

    def _drain_commands(mut self):
        var cmd = AudioCmd.nop()
        var processed = 0
        # Bounded drain per block ensures wait-free worst-case RT execution time.
        while processed < 256 and self.cmd_ring.try_pop(cmd) == PHX_AUD_OK:
            processed += 1
            if cmd.kind == CMD_VOICE_PLAY_CLIP:
                var clip_idx = Int(cmd.voice_id)
                if clip_idx >= 0 and clip_idx < MAX_REGISTERED_CLIPS:
                    var bus = cmd.bus_id if (Int(cmd.bus_id) >= 0 and Int(cmd.bus_id) < self.num_buses) else 0
                    _ = self.voices.start_clip(
                        self.clips[clip_idx],
                        bus,
                        Float64(cmd.p0),
                        Float64(cmd.p1),
                        Float64(cmd.p2) if cmd.p2 > Float32(0.0) else 1.0,
                        cmd.sample_offset,
                        Int32(cmd.p3),
                    )
            elif cmd.kind == CMD_VOICE_PLAY_STREAM:
                var s_idx = Int(cmd.voice_id)
                if s_idx >= 0 and s_idx < MAX_REGISTERED_STREAMS:
                    var bus = cmd.bus_id if (Int(cmd.bus_id) >= 0 and Int(cmd.bus_id) < self.num_buses) else 0
                    _ = self.voices.start_stream(
                        self.streams[s_idx],
                        self.stream_rates[s_idx],
                        bus,
                        Float64(cmd.p0),
                        Float64(cmd.p1),
                        Float64(cmd.p2) if cmd.p2 > Float32(0.0) else 1.0,
                        cmd.sample_offset,
                        Int32(cmd.p3),
                    )
            elif cmd.kind == CMD_VOICE_STOP:
                self.voices.stop_voice(
                    cmd.voice_id,
                    cmd.sample_offset,
                    Float64(cmd.p0) if cmd.p0 > Float32(0.0) else 5.0,
                )
            elif cmd.kind == CMD_VOICE_SET_GAIN_PAN:
                self.voices.set_voice_gain_pan(cmd.voice_id, Float64(cmd.p0), Float64(cmd.p1))
            elif cmd.kind == CMD_VOICE_SET_PITCH:
                self.voices.set_voice_pitch(cmd.voice_id, Float64(cmd.p0))
            elif cmd.kind == CMD_BUS_SET_GAIN_PAN:
                var b = Int(cmd.bus_id)
                if b >= 0 and b < self.num_buses:
                    var bus_copy = self.buses[b]
                    bus_copy.gain = cmd.p0 if cmd.p0 >= Float32(0.0) else Float32(0.0)
                    bus_copy.panner.set_pan_gain(Float64(cmd.p1), 1.0, snap=False)
                    self.buses[b] = bus_copy
            elif cmd.kind == CMD_BUS_SET_MUTE_SOLO:
                var b = Int(cmd.bus_id)
                if b >= 0 and b < self.num_buses:
                    var bus_copy = self.buses[b]
                    bus_copy.muted = cmd.p0 > Float32(0.5)
                    bus_copy.solo = cmd.p1 > Float32(0.5)
                    self.buses[b] = bus_copy
            elif cmd.kind == CMD_BUS_SET_SEND:
                var src_b = Int(cmd.bus_id)
                var dst_b = Int(cmd.voice_id)
                if src_b > 0 and src_b < self.num_buses and dst_b >= 0 and dst_b < self.num_buses and src_b != dst_b:
                    var bus_copy = self.buses[src_b]
                    bus_copy.sends[dst_b] = cmd.p0 if cmd.p0 >= Float32(0.0) else Float32(0.0)
                    self.buses[src_b] = bus_copy
            elif cmd.kind == CMD_BUS_SET_EQ_BAND:
                var b = Int(cmd.bus_id)
                var band = Int(cmd.voice_id)
                if b >= 0 and b < self.num_buses and band >= 0 and band < 3:
                    var bus_copy = self.buses[b]
                    bus_copy.set_eq_band(
                        self.sample_rate,
                        band,
                        Float64(cmd.p0),
                        Float64(cmd.p1),
                        Float64(cmd.p2) if cmd.p2 > Float32(0.05) else 0.70710678,
                    )
                    self.buses[b] = bus_copy
            elif cmd.kind == CMD_MASTER_CEILING:
                self.master_limiter.set_ceiling_dbtp(Float64(cmd.p0))

    def render_block_interleaved(
        mut self,
        in_interleaved_addr: Int,
        out_interleaved_addr: Int,
        num_frames: Int,
        cpu_load_pct: Float32 = Float32(0.0),
    ) -> Int32:
        """RT audio thread entrypoint: renders `num_frames` stereo interleaved Float32 (zero allocs)."""
        if not self.initialized:
            return PHX_AUD_ERR_NOT_READY
        if num_frames <= 0 or out_interleaved_addr == 0:
            return PHX_AUD_ERR_INVALID

        # Process arbitrarily large host callbacks in sub-chunks <= self.block_frames.
        var done = 0
        while done < num_frames:
            var chunk = num_frames - done
            if chunk > self.block_frames:
                chunk = self.block_frames
            var in_chunk = (in_interleaved_addr + done * 8) if in_interleaved_addr != 0 else 0
            var out_chunk = out_interleaved_addr + done * 8
            self._render_subblock(in_chunk, out_chunk, chunk, cpu_load_pct)
            done += chunk
        return PHX_AUD_OK

    def _render_subblock(
        mut self,
        in_interleaved_addr: Int,
        out_interleaved_addr: Int,
        frames: Int,
        cpu_load_pct: Float32,
    ):
        self._drain_commands()

        # Clear every bus buffer
        for b in range(self.num_buses):
            self.buses[b].block.clear(frames)

        # Optional duplex live input passthrough into Master bus if provided
        if in_interleaved_addr != 0:
            self.buses[0].block.deinterleave_from_f32(in_interleaved_addr, frames)

        # Render voices per bus
        for b in range(self.num_buses):
            self.voices.render_bus(
                Int32(b),
                self.buses[b].block.channel_addr(0),
                self.buses[b].block.channel_addr(1),
                frames,
            )

        # Check if any non-master bus is soloed
        var any_solo = False
        for b in range(1, self.num_buses):
            if self.buses[b].solo:
                any_solo = True
                break

        # Process group/aux buses (1..N-1) and route sends + post-fader sums to Master (bus 0)
        for b in range(1, self.num_buses):
            var bus_copy = self.buses[b]
            bus_copy.process_bus_chain(frames)
            self.buses[b] = bus_copy

            var audible = (not bus_copy.muted) and ((not any_solo) or bus_copy.solo)
            if audible:
                # Forward aux sends to higher-indexed aux buses (acyclic feed-forward)
                for dst_b in range(b + 1, self.num_buses):
                    var sg = bus_copy.sends[dst_b]
                    if sg > Float32(1e-6):
                        self.buses[dst_b].block.mix_add_gain(bus_copy.block, sg, frames)
                # Sum into Master bus (bus 0)
                self.buses[0].block.mix_add_gain(bus_copy.block, Float32(1.0), frames)

        # Process Master bus EQ / Pan / Gain
        var master = self.buses[0]
        if master.muted:
            master.block.clear(frames)
        else:
            master.process_bus_chain(frames)
        self.buses[0] = master

        # Master BS.1770-4 True-Peak Limiter + strict NaN/Inf/denormal guard
        if self.limiter_enabled:
            _ = self.master_limiter.process_block_inplace(self.buses[0].block, frames)
        self.buses[0].block.sanitize_inplace(frames)

        # Metering: Peak, RMS, online BS.1770-4 Momentary/Short-Term/Integrated LUFS
        var l_addr = self.buses[0].block.channel_addr(0)
        var r_addr = self.buses[0].block.channel_addr(1)
        self.lufs_meter.feed_planar_stereo(l_addr, r_addr, frames)
        var lp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=l_addr)
        var rp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=r_addr)
        var pk_l: Float32 = 0.0
        var pk_r: Float32 = 0.0
        var sq_l: Float64 = 0.0
        var sq_r: Float64 = 0.0
        for i in range(frames):
            var sl = lp[unsafe_offset=i]
            var sr = rp[unsafe_offset=i]
            var al = -sl if sl < Float32(0.0) else sl
            var ar = -sr if sr < Float32(0.0) else sr
            if al > pk_l:
                pk_l = al
            if ar > pk_r:
                pk_r = ar
            sq_l += Float64(sl) * Float64(sl)
            sq_r += Float64(sr) * Float64(sr)

        var inv_n = 1.0 / Float64(frames)
        var tp_lin = self.master_limiter.last_true_peak_lin
        var tp_db = 20.0 * log10(tp_lin) if tp_lin > 1e-12 else -120.0
        self.frames_rendered += UInt64(frames)

        var snap = AudioMeterSnapshot(
            pk_l,
            pk_r,
            Float32(sqrt(sq_l * inv_n)),
            Float32(sqrt(sq_r * inv_n)),
            Float32(self.lufs_meter.momentary_lufs),
            Float32(self.lufs_meter.short_term_lufs),
            Float32(self.lufs_meter.integrated_lufs),
            Float32(tp_db),
            cpu_load_pct,
            Int32(self.voices.active_count()),
            self.xruns,
            UInt32(self.sample_rate),
            self.frames_rendered,
            0,
        )
        self.last_meter = snap
        _ = self.meter_ring.try_push(snap)

        # Interleave planar Master block to output callback buffer
        self.buses[0].block.interleave_to_f32(out_interleaved_addr, frames)
