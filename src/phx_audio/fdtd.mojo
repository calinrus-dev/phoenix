"""Freestanding Zero-Heap 2D Acoustic FDTD Wave Equation Simulator (CPU SIMD W=8, AudioArena-backed).

Solves the discrete acoustic pressure wave equation:
    p^{n+1} = (1 / (1 + sigma)) * (2*p^n - (1 - sigma)*p^{n-1} + lambda^2 * Laplacian(p^n))
with:
  - Explicit CFL stability verification (`lambda = c * dt / dx <= 1/sqrt(2)` in 2D)
  - Perfectly Matched Layer (PML) quadratic sponge absorption around the domain perimeter
  - Per-cell material reflection/absorption coefficients (`cell_mat == 0`: air, `> 0`: solid wall)
  - Bandlimited Gaussian-derivative source injection & impulse response (IR) extraction ready
    for Phase B `PartitionedConvolver` and `encode_wav_f32_to_memory`.
"""

from std.math import exp, sqrt
from .arena import (
    AUDIO_ALIGN,
    AUDIO_SIMD_W,
    AudioArena,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
    sanitize_f32_simd,
    zero_bytes,
)

comptime FDTD_SPEED_OF_SOUND: Float64 = 343.0
comptime FDTD_CFL_2D_MAX: Float64 = 0.7071067811865475  # 1 / sqrt(2)
comptime FDTD_CFL_3D_MAX: Float64 = 0.5773502691896257  # 1 / sqrt(3)
comptime FDTD_MAX_MATERIALS: Int = 16


@always_inline
def fdtd_cfl_number(sample_rate: Int, dx_m: Float64, speed_of_sound: Float64 = FDTD_SPEED_OF_SOUND) -> Float64:
    """Computes dimensionless Courant number `lambda = c * dt / dx`."""
    if sample_rate <= 0 or dx_m <= 1e-9:
        return 1e9
    return speed_of_sound / (Float64(sample_rate) * dx_m)


@always_inline
def fdtd_min_stable_dx(sample_rate: Int, dims: Int = 2, safety: Float64 = 0.95) -> Float64:
    """Returns minimum grid spacing `dx` (meters) satisfying the CFL stability bound."""
    var limit = FDTD_CFL_3D_MAX if dims >= 3 else FDTD_CFL_2D_MAX
    return FDTD_SPEED_OF_SOUND / (Float64(sample_rate) * limit * safety)


struct Fdtd2DSolver(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap CPU SIMD 2D Acoustic FDTD Wave Simulator with PML & material absorption."""

    var nx: Int
    var ny: Int
    var sample_rate: Int
    var dx_m: Float64
    var lambda_val: Float64
    var lambda_sq: Float32
    var pml_width: Int
    var step_idx: Int

    # Arena-backed fields (each `nx * ny`):
    var p_prev_addr: Int  # Float32 p^{n-1}
    var p_curr_addr: Int  # Float32 p^n
    var p_next_addr: Int  # Float32 p^{n+1}
    var sigma_addr: Int   # Float32 PML / boundary damping coefficient sigma >= 0
    var solid_addr: Int   # UInt8: 0=air, 1..15=solid wall material index
    var absorb_addr: Int  # Float32[16]: per-material wall absorption [0=rigid .. 1=anechoic]

    def __init__(out self):
        self.nx = 0
        self.ny = 0
        self.sample_rate = 48000
        self.dx_m = 0.02
        self.lambda_val = 0.5
        self.lambda_sq = Float32(0.25)
        self.pml_width = 6
        self.step_idx = 0
        self.p_prev_addr = 0
        self.p_curr_addr = 0
        self.p_next_addr = 0
        self.sigma_addr = 0
        self.solid_addr = 0
        self.absorb_addr = 0

    @staticmethod
    def required_bytes(nx: Int, ny: Int) -> Int:
        if nx < 8 or ny < 8:
            return 0
        var n = nx * ny
        var f_b = align_up(n * 4, AUDIO_ALIGN) * 4  # p_prev, p_curr, p_next, sigma
        var u_b = align_up(n, AUDIO_ALIGN)          # solid
        var m_b = align_up(FDTD_MAX_MATERIALS * 4, AUDIO_ALIGN)
        return f_b + u_b + m_b + AUDIO_ALIGN

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        nx: Int,
        ny: Int,
        sample_rate: Int = 48000,
        dx_m: Float64 = 0.012,
        pml_width: Int = 6,
        wall_absorb: Float64 = 0.15,
    ) -> Int32:
        """Initializes 2D FDTD grid in `AudioArena`. Rejects unstable CFL (`lambda > 1/sqrt(2)`)."""
        if nx < 8 or ny < 8 or sample_rate <= 0 or dx_m <= 1e-6:
            return PHX_AUD_ERR_INVALID
        var lam = fdtd_cfl_number(sample_rate, dx_m)
        if lam > FDTD_CFL_2D_MAX:
            return PHX_AUD_ERR_INVALID  # Strict CFL stability gate!

        var n = nx * ny
        self.p_prev_addr = arena.alloc_f32(n, True)
        self.p_curr_addr = arena.alloc_f32(n, True)
        self.p_next_addr = arena.alloc_f32(n, True)
        self.sigma_addr = arena.alloc_f32(n, True)
        self.solid_addr = arena.alloc_u8(n, True)
        self.absorb_addr = arena.alloc_f32(FDTD_MAX_MATERIALS, True)
        if self.p_prev_addr == 0 or self.absorb_addr == 0:
            return PHX_AUD_ERR_OOM

        self.nx = nx
        self.ny = ny
        self.sample_rate = sample_rate
        self.dx_m = dx_m
        self.lambda_val = lam
        self.lambda_sq = Float32(lam * lam)
        self.pml_width = pml_width if pml_width >= 0 else 0
        self.step_idx = 0

        var ab = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.absorb_addr)
        var wa = Float32(wall_absorb if (wall_absorb >= 0.0 and wall_absorb <= 1.0) else 0.15)
        ab[unsafe_offset=0] = Float32(0.0)
        for m in range(1, FDTD_MAX_MATERIALS):
            ab[unsafe_offset=m] = wa

        self._build_pml_damping()
        return PHX_AUD_OK

    def _build_pml_damping(self):
        """Populates quadratic absorbing PML sponge damping around grid perimeter."""
        var sig = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.sigma_addr)
        var pw = self.pml_width
        var nx = self.nx
        var ny = self.ny
        var max_sigma: Float64 = 0.35
        for y in range(ny):
            for x in range(nx):
                var d_edge = 0
                if pw > 0:
                    var dx_lo = pw - x
                    var dx_hi = x - (nx - 1 - pw)
                    var dy_lo = pw - y
                    var dy_hi = y - (ny - 1 - pw)
                    if dx_lo > d_edge:
                        d_edge = dx_lo
                    if dx_hi > d_edge:
                        d_edge = dx_hi
                    if dy_lo > d_edge:
                        d_edge = dy_lo
                    if dy_hi > d_edge:
                        d_edge = dy_hi
                var s: Float64 = 0.0
                if d_edge > 0 and pw > 0:
                    var ratio = Float64(d_edge) / Float64(pw)
                    s = max_sigma * ratio * ratio
                sig[unsafe_offset=y * nx + x] = Float32(s)

    def set_material_absorption(self, mat_id: Int, absorption: Float64):
        if mat_id <= 0 or mat_id >= FDTD_MAX_MATERIALS or self.absorb_addr == 0:
            return
        var a = absorption
        if a < 0.0:
            a = 0.0
        elif a > 1.0:
            a = 1.0
        var ab = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.absorb_addr)
        ab[unsafe_offset=mat_id] = Float32(a)

    def add_wall_rect(self, x0: Int, y0: Int, x1: Int, y1: Int, mat_id: UInt8 = 1):
        """Marks a solid acoustic obstacle/wall rectangle `[x0..x1) x [y0..y1)` on the 2D grid."""
        if self.solid_addr == 0:
            return
        var solid = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=self.solid_addr)
        var sx0 = x0 if x0 >= 1 else 1
        var sy0 = y0 if y0 >= 1 else 1
        var sx1 = x1 if x1 < self.nx - 1 else self.nx - 1
        var sy1 = y1 if y1 < self.ny - 1 else self.ny - 1
        for y in range(sy0, sy1):
            for x in range(sx0, sx1):
                solid[unsafe_offset=y * self.nx + x] = mat_id

    def add_room_walls(self, margin: Int = 1, mat_id: UInt8 = 1):
        """Places solid reflecting walls at `margin` cells from the perimeter (inside PML)."""
        var m = margin if margin >= 1 else 1
        if m * 2 + 4 >= self.nx or m * 2 + 4 >= self.ny:
            return
        self.add_wall_rect(m, m, self.nx - m, m + 1, mat_id)
        self.add_wall_rect(m, self.ny - m - 1, self.nx - m, self.ny - m, mat_id)
        self.add_wall_rect(m, m, m + 1, self.ny - m, mat_id)
        self.add_wall_rect(self.nx - m - 1, m, self.nx - m, self.ny - m, mat_id)

    def reset_fields(mut self):
        var n = self.nx * self.ny
        if n <= 0:
            return
        zero_bytes(self.p_prev_addr, n * 4)
        zero_bytes(self.p_curr_addr, n * 4)
        zero_bytes(self.p_next_addr, n * 4)
        self.step_idx = 0

    def step(mut self, src_x: Int, src_y: Int, src_val: Float32):
        """Advances 2D wavefield by 1 sample using W=8 SIMD interior stencil + impedance boundaries."""
        var nx = self.nx
        var ny = self.ny
        var prev = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.p_prev_addr)
        var curr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.p_curr_addr)
        var nxt = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.p_next_addr)
        var sig = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.sigma_addr)
        var solid = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.solid_addr)
        var absorb = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.absorb_addr)

        var l2 = self.lambda_sq
        var l2_v = SIMD[DType.float32, AUDIO_SIMD_W](l2)
        var two_v = SIMD[DType.float32, AUDIO_SIMD_W](2.0)
        var one_v = SIMD[DType.float32, AUDIO_SIMD_W](1.0)
        var four_v = SIMD[DType.float32, AUDIO_SIMD_W](4.0)

        for y in range(1, ny - 1):
            var row = y * nx
            var x = 1
            while x + AUDIO_SIMD_W <= nx - 1:
                # Fast path: if all 8 cells and their 4-neighbors are air -> pure W=8 SIMD stencil!
                var idx = row + x
                var any_solid = False
                for lane in range(AUDIO_SIMD_W):
                    var c = idx + lane
                    if (
                        solid[unsafe_offset=c] != 0
                        or solid[unsafe_offset=c - 1] != 0
                        or solid[unsafe_offset=c + 1] != 0
                        or solid[unsafe_offset=c - nx] != 0
                        or solid[unsafe_offset=c + nx] != 0
                    ):
                        any_solid = True
                        break

                if not any_solid:
                    var pc = curr.unsafe_offset(idx).unsafe_load[width=AUDIO_SIMD_W]()
                    var pp = prev.unsafe_offset(idx).unsafe_load[width=AUDIO_SIMD_W]()
                    var lap = (
                        curr.unsafe_offset(idx - 1).unsafe_load[width=AUDIO_SIMD_W]()
                        + curr.unsafe_offset(idx + 1).unsafe_load[width=AUDIO_SIMD_W]()
                        + curr.unsafe_offset(idx - nx).unsafe_load[width=AUDIO_SIMD_W]()
                        + curr.unsafe_offset(idx + nx).unsafe_load[width=AUDIO_SIMD_W]()
                        - four_v * pc
                    )
                    var sg = sig.unsafe_offset(idx).unsafe_load[width=AUDIO_SIMD_W]()
                    var p_new = (two_v * pc - (one_v - sg) * pp + l2_v * lap) / (one_v + sg)
                    nxt.unsafe_offset(idx).unsafe_store(sanitize_f32_simd[AUDIO_SIMD_W](p_new))
                else:
                    for lane in range(AUDIO_SIMD_W):
                        var c = idx + lane
                        if solid[unsafe_offset=c] != 0:
                            nxt[unsafe_offset=c] = Float32(0.0)
                            continue
                        var pc = curr[unsafe_offset=c]
                        var pp = prev[unsafe_offset=c]
                        var lap: Float32 = 0.0
                        var wall_damp = sig[unsafe_offset=c]

                        # Rigid/absorbing Neumann boundary condition on adjacent solid faces
                        var n0 = c - 1
                        var n1 = c + 1
                        var n2 = c - nx
                        var n3 = c + nx
                        var m0 = Int(solid[unsafe_offset=n0])
                        var m1 = Int(solid[unsafe_offset=n1])
                        var m2 = Int(solid[unsafe_offset=n2])
                        var m3 = Int(solid[unsafe_offset=n3])
                        if m0 == 0: lap += curr[unsafe_offset=n0] - pc
                        else: wall_damp += absorb[unsafe_offset=m0] * Float32(0.25)
                        if m1 == 0: lap += curr[unsafe_offset=n1] - pc
                        else: wall_damp += absorb[unsafe_offset=m1] * Float32(0.25)
                        if m2 == 0: lap += curr[unsafe_offset=n2] - pc
                        else: wall_damp += absorb[unsafe_offset=m2] * Float32(0.25)
                        if m3 == 0: lap += curr[unsafe_offset=n3] - pc
                        else: wall_damp += absorb[unsafe_offset=m3] * Float32(0.25)

                        var p_new = (Float32(2.0) * pc - (Float32(1.0) - wall_damp) * pp + l2 * lap) / (Float32(1.0) + wall_damp)
                        nxt[unsafe_offset=c] = sanitize_f32_scalar(p_new)
                x += AUDIO_SIMD_W

            while x < nx - 1:
                var c = row + x
                if solid[unsafe_offset=c] != 0:
                    nxt[unsafe_offset=c] = Float32(0.0)
                else:
                    var pc = curr[unsafe_offset=c]
                    var pp = prev[unsafe_offset=c]
                    var lap: Float32 = 0.0
                    var wall_damp = sig[unsafe_offset=c]
                    var m0 = Int(solid[unsafe_offset=c - 1])
                    var m1 = Int(solid[unsafe_offset=c + 1])
                    var m2 = Int(solid[unsafe_offset=c - nx])
                    var m3 = Int(solid[unsafe_offset=c + nx])
                    if m0 == 0: lap += curr[unsafe_offset=c - 1] - pc
                    else: wall_damp += absorb[unsafe_offset=m0] * Float32(0.25)
                    if m1 == 0: lap += curr[unsafe_offset=c + 1] - pc
                    else: wall_damp += absorb[unsafe_offset=m1] * Float32(0.25)
                    if m2 == 0: lap += curr[unsafe_offset=c - nx] - pc
                    else: wall_damp += absorb[unsafe_offset=m2] * Float32(0.25)
                    if m3 == 0: lap += curr[unsafe_offset=c + nx] - pc
                    else: wall_damp += absorb[unsafe_offset=m3] * Float32(0.25)
                    nxt[unsafe_offset=c] = sanitize_f32_scalar(
                        (Float32(2.0) * pc - (Float32(1.0) - wall_damp) * pp + l2 * lap) / (Float32(1.0) + wall_damp)
                    )
                x += 1

        # Soft-source injection at (src_x, src_y)
        if src_x >= 1 and src_x < nx - 1 and src_y >= 1 and src_y < ny - 1 and src_val != Float32(0.0):
            var sc = src_y * nx + src_x
            if solid[unsafe_offset=sc] == 0:
                nxt[unsafe_offset=sc] = sanitize_f32_scalar(nxt[unsafe_offset=sc] + src_val)

        # Rotate ping-pong field pointers (zero copy!)
        var old_prev = self.p_prev_addr
        self.p_prev_addr = self.p_curr_addr
        self.p_curr_addr = self.p_next_addr
        self.p_next_addr = old_prev
        self.step_idx += 1

    def sample_pressure(self, rx: Int, ry: Int) -> Float32:
        if rx < 0 or rx >= self.nx or ry < 0 or ry >= self.ny or self.p_curr_addr == 0:
            return Float32(0.0)
        var curr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.p_curr_addr)
        return curr[unsafe_offset=ry * self.nx + rx]

    def total_field_energy(self) -> Float64:
        if self.p_curr_addr == 0:
            return 0.0
        var curr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.p_curr_addr)
        var n = self.nx * self.ny
        var sum: Float64 = 0.0
        for i in range(n):
            var v = Float64(curr[unsafe_offset=i])
            sum += v * v
        return sum

    def bake_impulse_response(
        mut self,
        src_x: Int,
        src_y: Int,
        rx: Int,
        ry: Int,
        out_ir_addr: Int,
        num_steps: Int,
        normalize: Bool = True,
    ) -> Int32:
        """Runs `num_steps` of 2D FDTD with a bandlimited Gaussian pulse and writes receiver IR."""
        if self.p_curr_addr == 0 or out_ir_addr == 0 or num_steps <= 0:
            return PHX_AUD_ERR_INVALID
        self.reset_fields()
        var out = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_ir_addr)
        var peak: Float32 = 0.0
        for t in range(num_steps):
            # Bandlimited Gaussian pulse (sigma_t = 2.0 samples, centered at t = 6) avoids grid dispersion
            var src_val: Float32 = 0.0
            if t < 18:
                var u = (Float64(t) - 6.0) * 0.5
                src_val = Float32(exp(-u * u))
            self.step(src_x, src_y, src_val)
            var p = self.sample_pressure(rx, ry)
            out[unsafe_offset=t] = p
            var ap = -p if p < Float32(0.0) else p
            if ap > peak:
                peak = ap

        if normalize and peak > Float32(1e-9):
            var inv = Float32(0.95) / peak
            for t in range(num_steps):
                out[unsafe_offset=t] = out[unsafe_offset=t] * inv
        return PHX_AUD_OK
