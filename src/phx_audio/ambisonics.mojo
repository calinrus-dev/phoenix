"""Freestanding Zero-Heap 3D Spatial Acoustics: FOA Ambisonics (ACN/SN3D), Binaural HRTF Decoder,
and 64-Byte POD `AcousticEnvProbe` Ray-Tracing Contract.

Features:
  - First-Order Ambisonics (4ch ACN/SN3D `[W, Y, Z, X]`) directional encoder & real-time 3D listener
    yaw/pitch/roll rotation (strictly energy-preserving: `W^2 + X^2 + Y^2 + Z^2` invariant).
  - Binaural HRTF decoder using Woodworth fractional Interaural Time Delay (ITD) + head-shadow/pinna
    shelving filters (ILD) + energy-preserving stereo fallback.
  - Exact 64-byte POD `AcousticEnvProbe` struct designed to receive live ray-traced acoustics
    (`VK_KHR_ray_query` or CPU ray tracer) and drive early reflections + `FdnReverb` in real time.
"""

from std.math import cos, exp, sin, sqrt
from std.utils import StaticTuple
from .arena import (
    AUDIO_ALIGN,
    AUDIO_SIMD_W,
    AudioArena,
    AudioBlock,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
    sanitize_f64_scalar,
    zero_bytes,
)
from .biquad import BiquadCoeffs, BiquadStereoState
from .reverb import FdnReverb
from .spatial import DistanceOcclusionFilter

comptime AMBI_CH: Int = 4  # ACN order: 0=W (omni), 1=Y (left), 2=Z (up), 3=X (front)
comptime AMBI_MAX_ITD_CAP: Int = 128
comptime AMBI_PI: Float64 = 3.14159265358979323846
comptime SPEED_OF_SOUND: Float64 = 343.0
comptime HEAD_RADIUS_M: Float64 = 0.0875


@fieldwise_init
struct AcousticEnvProbe(Copyable, Movable, TrivialRegisterPassable):
    """Exact 64-byte POD ray-traced acoustic environment descriptor (`VK_KHR_ray_query` compatible).

    Feeds real-time direct occlusion/transmission, 4 directional early reflections (encoded into FOA),
    and frequency-dependent late reverberation (`FdnReverb` RT60 low/mid/high).
    """

    var mean_free_path_m: Float32  # 4 B  (0)   - average distance between wall bounces (meters)
    var rt60_low: Float32          # 4 B  (4)   - low-band RT60 (seconds, ~125-250 Hz)
    var rt60_mid: Float32          # 4 B  (8)   - mid-band RT60 (seconds, ~1 kHz)
    var rt60_high: Float32         # 4 B  (12)  - high-band RT60 (seconds, ~4-8 kHz)
    var occlusion: Float32         # 4 B  (16)  - direct-path obstacle occlusion [0=clear .. 1=blocked]
    var transmission: Float32      # 4 B  (20)  - obstacle low-pass transmission factor [0..1]
    var early_gain: Float32        # 4 B  (24)  - early reflection bus gain
    var late_gain: Float32         # 4 B  (28)  - late FDN reverb wet send gain
    var er_delay_ms_0: Float32     # 4 B  (32)  - early reflection tap 0 delay (ms)
    var er_delay_ms_1: Float32     # 4 B  (36)  - early reflection tap 1 delay (ms)
    var er_delay_ms_2: Float32     # 4 B  (40)  - early reflection tap 2 delay (ms)
    var er_delay_ms_3: Float32     # 4 B  (44)  - early reflection tap 3 delay (ms)
    var er_azim_rad_0: Float32     # 4 B  (48)  - early reflection tap 0 azimuth (rad, +CCW left)
    var er_azim_rad_1: Float32     # 4 B  (52)  - early reflection tap 1 azimuth (rad)
    var er_azim_rad_2: Float32     # 4 B  (56)  - early reflection tap 2 azimuth (rad)
    var er_azim_rad_3: Float32     # 4 B  (60)  - early reflection tap 3 azimuth (rad)

    @staticmethod
    def default_room() -> Self:
        return Self(
            Float32(6.5),
            Float32(1.4), Float32(1.1), Float32(0.75),
            Float32(0.0), Float32(1.0), Float32(0.35), Float32(0.30),
            Float32(11.0), Float32(18.5), Float32(27.0), Float32(36.5),
            Float32(0.75), Float32(-0.85), Float32(2.25), Float32(-2.35),
        )


struct FoaBus(Copyable, Movable, TrivialRegisterPassable):
    """4-channel First-Order Ambisonics (ACN/SN3D: `[W, Y, Z, X]`) planar bus in `AudioArena`."""

    var block: AudioBlock

    def __init__(out self):
        self.block = AudioBlock()

    @staticmethod
    def required_bytes(block_frames: Int) -> Int:
        return AudioBlock.required_bytes(block_frames, AMBI_CH)

    def init_in_arena(mut self, mut arena: AudioArena, block_frames: Int) -> Int32:
        return self.block.init_in_arena(arena, block_frames, AMBI_CH)

    def clear(self, frames: Int = -1):
        self.block.clear(frames)

    def encode_source_add(
        self,
        mono_addr: Int,
        num_frames: Int,
        dx: Float64,
        dy: Float64,
        dz: Float64,
        gain: Float64 = 1.0,
    ):
        """Encodes a mono 3D source at unit direction `(dx=front, dy=left, dz=up)` into ACN/SN3D FOA."""
        if mono_addr == 0 or num_frames <= 0:
            return
        var len_d = sqrt(dx * dx + dy * dy + dz * dz)
        var nx = dx / len_d if len_d > 1e-9 else 1.0
        var ny = dy / len_d if len_d > 1e-9 else 0.0
        var nz = dz / len_d if len_d > 1e-9 else 0.0

        # ACN/SN3D weights: W=1, Y=ny, Z=nz, X=nx
        var gw = Float32(gain)
        var gy = Float32(ny * gain)
        var gz = Float32(nz * gain)
        var gx = Float32(nx * gain)

        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=mono_addr)
        var pw = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.block.channel_addr(0))
        var py = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.block.channel_addr(1))
        var pz = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.block.channel_addr(2))
        var px = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.block.channel_addr(3))

        var vw = SIMD[DType.float32, AUDIO_SIMD_W](gw)
        var vy = SIMD[DType.float32, AUDIO_SIMD_W](gy)
        var vz = SIMD[DType.float32, AUDIO_SIMD_W](gz)
        var vx = SIMD[DType.float32, AUDIO_SIMD_W](gx)

        var i = 0
        while i + AUDIO_SIMD_W <= num_frames:
            var s = src.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
            pw.unsafe_offset(i).unsafe_store(pw.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]() + s * vw)
            py.unsafe_offset(i).unsafe_store(py.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]() + s * vy)
            pz.unsafe_offset(i).unsafe_store(pz.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]() + s * vz)
            px.unsafe_offset(i).unsafe_store(px.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]() + s * vx)
            i += AUDIO_SIMD_W
        while i < num_frames:
            var s = src[unsafe_offset=i]
            pw[unsafe_offset=i] = pw[unsafe_offset=i] + s * gw
            py[unsafe_offset=i] = py[unsafe_offset=i] + s * gy
            pz[unsafe_offset=i] = pz[unsafe_offset=i] + s * gz
            px[unsafe_offset=i] = px[unsafe_offset=i] + s * gx
            i += 1

    def rotate_listener(
        self,
        yaw_rad: Float64,
        pitch_rad: Float64,
        roll_rad: Float64,
        num_frames: Int,
    ):
        """Rotates FOA soundfield by listener head orientation (strictly orthogonal -> energy invariant)."""
        var cy = cos(yaw_rad)
        var sy = sin(yaw_rad)
        var cp = cos(pitch_rad)
        var sp = sin(pitch_rad)
        var cr = cos(roll_rad)
        var sr = sin(roll_rad)

        # Listener-world rotation R = Rz(yaw) * Ry(pitch) * Rx(roll); soundfield rotates by R^T!
        var r00 = Float32(cy * cp)
        var r01 = Float32(sy * cp)
        var r02 = Float32(-sp)

        var r10 = Float32(cy * sp * sr - sy * cr)
        var r11 = Float32(sy * sp * sr + cy * cr)
        var r12 = Float32(cp * sr)

        var r20 = Float32(cy * sp * cr + sy * sr)
        var r21 = Float32(sy * sp * cr - cy * sr)
        var r22 = Float32(cp * cr)

        var py = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.block.channel_addr(1))
        var pz = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.block.channel_addr(2))
        var px = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.block.channel_addr(3))

        for i in range(num_frames):
            var x = px[unsafe_offset=i]
            var y = py[unsafe_offset=i]
            var z = pz[unsafe_offset=i]
            px[unsafe_offset=i] = r00 * x + r01 * y + r02 * z
            py[unsafe_offset=i] = r10 * x + r11 * y + r12 * z
            pz[unsafe_offset=i] = r20 * x + r21 * y + r22 * z

    def total_energy(self, num_frames: Int) -> Float64:
        """Computes total 4-channel Ambisonics energy `sum(W^2 + Y^2 + Z^2 + X^2)`."""
        var e: Float64 = 0.0
        for ch in range(AMBI_CH):
            var p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.block.channel_addr(ch))
            for i in range(num_frames):
                var v = Float64(p[unsafe_offset=i])
                e += v * v
        return e


struct FoaBinauralDecoder(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap FOA -> Binaural HRTF Decoder (fractional Woodworth ITD + head-shadow/pinna ILD) + Stereo."""

    var sample_rate: Float64
    var itd_cap: Int
    var itd_mask: Int
    var itd_buf_addr: Int  # [4 * itd_cap] Float32 (4 virtual speakers: FL, FR, BL, BR)
    var write_pos: Int
    var ear_shadow_l: BiquadStereoState  # L-ear contralateral head-shadow (FR + BR)
    var ear_shadow_r: BiquadStereoState  # R-ear contralateral head-shadow (FL + BL)
    var pinna_front_l: BiquadStereoState  # Front/back pinna notch cue
    var pinna_front_r: BiquadStereoState

    def __init__(out self):
        self.sample_rate = 48000.0
        self.itd_cap = AMBI_MAX_ITD_CAP
        self.itd_mask = AMBI_MAX_ITD_CAP - 1
        self.itd_buf_addr = 0
        self.write_pos = 0
        self.ear_shadow_l = BiquadStereoState()
        self.ear_shadow_r = BiquadStereoState()
        self.pinna_front_l = BiquadStereoState()
        self.pinna_front_r = BiquadStereoState()

    @staticmethod
    def required_bytes() -> Int:
        return align_up(4 * AMBI_MAX_ITD_CAP * 4, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(mut self, mut arena: AudioArena, sample_rate: Int = 48000) -> Int32:
        if sample_rate <= 0:
            return PHX_AUD_ERR_INVALID
        var addr = arena.alloc_f32(4 * AMBI_MAX_ITD_CAP, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        var sr = Float64(sample_rate)
        self.sample_rate = sr
        self.itd_cap = AMBI_MAX_ITD_CAP
        self.itd_mask = AMBI_MAX_ITD_CAP - 1
        self.itd_buf_addr = addr
        self.write_pos = 0
        # Contralateral head-shadow high-shelf (-6.5 dB above ~1.4 kHz)
        var shadow_c = BiquadCoeffs.high_shelf(sr, 1400.0, -6.5, 0.707)
        # Rear-hemisphere pinna shelf (-3.5 dB above ~4.5 kHz for front/back externalization)
        var pinna_c = BiquadCoeffs.high_shelf(sr, 4500.0, -3.5, 0.85)
        self.ear_shadow_l = BiquadStereoState(shadow_c)
        self.ear_shadow_r = BiquadStereoState(shadow_c)
        self.pinna_front_l = BiquadStereoState(pinna_c)
        self.pinna_front_r = BiquadStereoState(pinna_c)
        return PHX_AUD_OK

    @always_inline
    def _read_frac(self, spk: Int, d_samples: Float64) -> Float64:
        var buf = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.itd_buf_addr)
        var base = spk * self.itd_cap
        var di = Int(d_samples)
        var frac = d_samples - Float64(di)
        var r0 = (self.write_pos - di) & self.itd_mask
        var r1 = (r0 - 1) & self.itd_mask
        return Float64(buf[unsafe_offset=base + r0]) * (1.0 - frac) + Float64(buf[unsafe_offset=base + r1]) * frac

    def decode_binaural(
        mut self,
        ref foa: FoaBus,
        out_l_addr: Int,
        out_r_addr: Int,
        num_frames: Int,
    ):
        """Decodes FOA (ACN/SN3D) to Binaural HRTF (L/R) via 4 virtual speakers + ITD + head-shadow ILD."""
        if self.itd_buf_addr == 0 or num_frames <= 0:
            return
        var pw = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=foa.block.channel_addr(0))
        var py = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=foa.block.channel_addr(1))
        var pz = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=foa.block.channel_addr(2))
        var px = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=foa.block.channel_addr(3))
        var ol = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_l_addr)
        var orp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_r_addr)
        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.itd_buf_addr)

        # Woodworth ITD for +/-45 deg virtual speakers: (a/c)*(theta + sin(theta)) ~ 0.38 ms
        var itd_45 = (HEAD_RADIUS_M / SPEED_OF_SOUND) * (0.78539816 + 0.70710678) * self.sample_rate
        var d_ipsi: Float64 = 1.0
        var d_contra = 1.0 + itd_45
        comptime D45: Float64 = 0.7071067811865476
        comptime NORM: Float64 = 0.3535533905932738

        for i in range(num_frames):
            var w = Float64(pw[unsafe_offset=i])
            var y = Float64(py[unsafe_offset=i])
            var z = Float64(pz[unsafe_offset=i])
            var x = Float64(px[unsafe_offset=i])

            # Max-rE weighted virtual quad speakers: 0=FL(+X,+Y), 1=FR(+X,-Y), 2=BL(-X,+Y), 3=BR(-X,-Y)
            var z_cue = 0.15 * z
            var s_fl = (w + D45 * (x + y) + z_cue) * NORM
            var s_fr = (w + D45 * (x - y) + z_cue) * NORM
            var s_bl = (w + D45 * (-x + y) - z_cue) * NORM
            var s_br = (w + D45 * (-x - y) - z_cue) * NORM

            var wp = self.write_pos
            buf[unsafe_offset=0 * self.itd_cap + wp] = Float32(s_fl)
            buf[unsafe_offset=1 * self.itd_cap + wp] = Float32(s_fr)
            buf[unsafe_offset=2 * self.itd_cap + wp] = Float32(s_bl)
            buf[unsafe_offset=3 * self.itd_cap + wp] = Float32(s_br)

            # Ipsilateral (near ear) + Contralateral (delayed + head-shadow filtered) + Rear pinna cue
            var fl_l = self._read_frac(0, d_ipsi)
            var bl_l = self._read_frac(2, d_ipsi)
            var fr_l = self._read_frac(1, d_contra)
            var br_l = self._read_frac(3, d_contra)

            var fr_r = self._read_frac(1, d_ipsi)
            var br_r = self._read_frac(3, d_ipsi)
            var fl_r = self._read_frac(0, d_contra)
            var bl_r = self._read_frac(2, d_contra)

            var sh_l = self.ear_shadow_l.process_sample_pair(SIMD[DType.float64, 2](fr_l, br_l))
            var sh_r = self.ear_shadow_r.process_sample_pair(SIMD[DType.float64, 2](fl_r, bl_r))
            var rear_l = self.pinna_front_l.process_sample_pair(SIMD[DType.float64, 2](bl_l, sh_l[1]))
            var rear_r = self.pinna_front_r.process_sample_pair(SIMD[DType.float64, 2](br_r, sh_r[1]))

            var ear_l = fl_l + 0.72 * sh_l[0] + rear_l[0] + 0.72 * rear_l[1]
            var ear_r = fr_r + 0.72 * sh_r[0] + rear_r[0] + 0.72 * rear_r[1]
            ol[unsafe_offset=i] = sanitize_f32_scalar(Float32(ear_l))
            orp[unsafe_offset=i] = sanitize_f32_scalar(Float32(ear_r))
            self.write_pos = (wp + 1) & self.itd_mask

    @staticmethod
    def decode_stereo_fallback(
        ref foa: FoaBus, out_l_addr: Int, out_r_addr: Int, num_frames: Int
    ):
        """Energy-preserving virtual cardioid stereo fallback (`L = 0.5*(W + Y)`, `R = 0.5*(W - Y)`)."""
        var pw = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=foa.block.channel_addr(0))
        var py = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=foa.block.channel_addr(1))
        var px = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=foa.block.channel_addr(3))
        var ol = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_l_addr)
        var orp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_r_addr)
        comptime C_W = Float32(0.70710678)
        comptime C_Y = Float32(0.5)
        comptime C_X = Float32(0.20710678)
        for i in range(num_frames):
            var w = pw[unsafe_offset=i]
            var y = py[unsafe_offset=i]
            var x = px[unsafe_offset=i]
            ol[unsafe_offset=i] = sanitize_f32_scalar(C_W * w + C_X * x + C_Y * y)
            orp[unsafe_offset=i] = sanitize_f32_scalar(C_W * w + C_X * x - C_Y * y)


struct SpatialAcousticProcessor(Copyable, Movable):
    """Couples a ray-traced `AcousticEnvProbe` directly to direct occlusion, FOA early reflections & FDN reverb."""

    var sample_rate: Int
    var block_frames: Int
    var foa: FoaBus
    var binaural: FoaBinauralDecoder
    var direct_occ: DistanceOcclusionFilter
    var fdn: FdnReverb
    var er_buf_addr: Int    # [er_cap] Float32 circular delay buffer for early reflections
    var er_cap: Int
    var er_mask: Int
    var er_write: Int
    var scratch_mono_addr: Int  # [block_frames]
    var scratch_l_addr: Int     # [block_frames]
    var scratch_r_addr: Int     # [block_frames]
    var use_binaural: Bool

    def __init__(out self):
        self.sample_rate = 48000
        self.block_frames = 128
        self.foa = FoaBus()
        self.binaural = FoaBinauralDecoder()
        self.direct_occ = DistanceOcclusionFilter(48000)
        self.fdn = FdnReverb()
        self.er_buf_addr = 0
        self.er_cap = 0
        self.er_mask = 0
        self.er_write = 0
        self.scratch_mono_addr = 0
        self.scratch_l_addr = 0
        self.scratch_r_addr = 0
        self.use_binaural = True

    @staticmethod
    def _er_cap(sample_rate: Int) -> Int:
        var need = (sample_rate * 120) // 1000 + 64  # up to 120 ms early reflection delay
        var cap = 256
        while cap < need:
            cap <<= 1
        return cap

    @staticmethod
    def required_bytes(sample_rate: Int = 48000, block_frames: Int = 128) -> Int:
        var er_c = SpatialAcousticProcessor._er_cap(sample_rate)
        var total = FoaBus.required_bytes(block_frames)
        total += FoaBinauralDecoder.required_bytes()
        total += FdnReverb.required_bytes(sample_rate, 8)
        total += align_up(er_c * 4, AUDIO_ALIGN)
        total += 3 * align_up(block_frames * 4, AUDIO_ALIGN) + 256
        return align_up(total, AUDIO_ALIGN)

    def init_in_arena(
        mut self, mut arena: AudioArena, sample_rate: Int = 48000, block_frames: Int = 128
    ) -> Int32:
        if sample_rate <= 0 or block_frames <= 0:
            return PHX_AUD_ERR_INVALID
        if self.foa.init_in_arena(arena, block_frames) != PHX_AUD_OK:
            return PHX_AUD_ERR_OOM
        if self.binaural.init_in_arena(arena, sample_rate) != PHX_AUD_OK:
            return PHX_AUD_ERR_OOM
        if self.fdn.init_in_arena(arena, sample_rate, 8, 1.4, 1.1, 0.75, 1.0) != PHX_AUD_OK:
            return PHX_AUD_ERR_OOM
        var er_c = SpatialAcousticProcessor._er_cap(sample_rate)
        self.er_buf_addr = arena.alloc_f32(er_c, True)
        self.scratch_mono_addr = arena.alloc_f32(block_frames, True)
        self.scratch_l_addr = arena.alloc_f32(block_frames, True)
        self.scratch_r_addr = arena.alloc_f32(block_frames, True)
        if self.er_buf_addr == 0 or self.scratch_r_addr == 0:
            return PHX_AUD_ERR_OOM
        self.sample_rate = sample_rate
        self.block_frames = block_frames
        self.er_cap = er_c
        self.er_mask = er_c - 1
        self.er_write = 0
        self.direct_occ = DistanceOcclusionFilter(sample_rate)
        self.use_binaural = True
        return PHX_AUD_OK

    def process_source_with_probe(
        mut self,
        mono_src_addr: Int,
        out_l_addr: Int,
        out_r_addr: Int,
        num_frames: Int,
        src_dx: Float64,
        src_dy: Float64,
        src_dz: Float64,
        distance_m: Float64,
        listener_yaw: Float64,
        listener_pitch: Float64,
        listener_roll: Float64,
        probe: AcousticEnvProbe,
    ) -> Int32:
        """Full 3D spatial render driven live by ray-traced `AcousticEnvProbe` (zero heap)."""
        if self.er_buf_addr == 0 or num_frames <= 0 or num_frames > self.block_frames:
            return PHX_AUD_ERR_INVALID

        # 1. Update direct occlusion + FDN RT60 from ray-traced AcousticEnvProbe
        var eff_occ = Float64(probe.occlusion) * (1.0 - 0.5 * Float64(probe.transmission))
        self.direct_occ.set_distance_occlusion(distance_m, eff_occ, snap=False)
        self.fdn.set_rt60(Float64(probe.rt60_low), Float64(probe.rt60_mid), Float64(probe.rt60_high))

        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=mono_src_addr)
        var smono = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.scratch_mono_addr)
        var er_buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.er_buf_addr)
        var sr_ms = Float64(self.sample_rate) * 0.001

        # Push raw source into early-reflection delay line and copy to direct-path buffer
        for i in range(num_frames):
            var s = src[unsafe_offset=i]
            smono[unsafe_offset=i] = s
            er_buf[unsafe_offset=(self.er_write + i) & self.er_mask] = s

        self.direct_occ.process_mono_inplace(self.scratch_mono_addr, num_frames)

        # 2. Encode direct path + 4 ray-traced directional early reflections into FOA Ambisonics bus
        self.foa.clear(num_frames)
        self.foa.encode_source_add(self.scratch_mono_addr, num_frames, src_dx, src_dy, src_dz, 1.0)

        var delays = StaticTuple[Float32, 4](
            probe.er_delay_ms_0, probe.er_delay_ms_1, probe.er_delay_ms_2, probe.er_delay_ms_3
        )
        var azims = StaticTuple[Float32, 4](
            probe.er_azim_rad_0, probe.er_azim_rad_1, probe.er_azim_rad_2, probe.er_azim_rad_3
        )
        var er_g = Float64(probe.early_gain) * 0.25
        if er_g > 1e-5:
            for t in range(4):
                var d_samp = Int(Float64(delays[t]) * sr_ms)
                if d_samp < 1:
                    d_samp = 1
                elif d_samp >= self.er_cap - num_frames:
                    d_samp = self.er_cap - num_frames - 1
                for i in range(num_frames):
                    var idx = (self.er_write + i - d_samp) & self.er_mask
                    smono[unsafe_offset=i] = er_buf[unsafe_offset=idx]
                var az = Float64(azims[t])
                self.foa.encode_source_add(self.scratch_mono_addr, num_frames, cos(az), sin(az), 0.0, er_g)
        self.er_write = (self.er_write + num_frames) & self.er_mask

        # 3. Rotate FOA soundfield by listener head orientation & decode Binaural HRTF or Stereo
        self.foa.rotate_listener(listener_yaw, listener_pitch, listener_roll, num_frames)
        if self.use_binaural:
            self.binaural.decode_binaural(self.foa, out_l_addr, out_r_addr, num_frames)
        else:
            FoaBinauralDecoder.decode_stereo_fallback(self.foa, out_l_addr, out_r_addr, num_frames)

        # 4. Feed late FDN Reverb driven by AcousticEnvProbe RT60 and mix into output
        var late_g = probe.late_gain
        if late_g > Float32(1e-5):
            var sl = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.scratch_l_addr)
            var sr_p = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.scratch_r_addr)
            for i in range(num_frames):
                var s = src[unsafe_offset=i]
                sl[unsafe_offset=i] = s
                sr_p[unsafe_offset=i] = s
            self.fdn.process_planar_stereo(self.scratch_l_addr, self.scratch_r_addr, num_frames)
            var ol = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_l_addr)
            var orp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_r_addr)
            for i in range(num_frames):
                ol[unsafe_offset=i] = sanitize_f32_scalar(ol[unsafe_offset=i] + sl[unsafe_offset=i] * late_g)
                orp[unsafe_offset=i] = sanitize_f32_scalar(orp[unsafe_offset=i] + sr_p[unsafe_offset=i] * late_g)
        return PHX_AUD_OK
