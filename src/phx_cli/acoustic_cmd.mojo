"""CLI subcommand `phoenix acoustic-bake`: 2D/3D FDTD Wave Simulation -> Impulse Response WAV F32."""

from std.benchmark import keep
from phx_audio import (
    AudioArena,
    FDTD_SPEED_OF_SOUND,
    Fdtd2DSolver,
    PHX_AUD_OK,
    fdtd_cfl_number,
    fdtd_min_stable_dx,
)
from phx_core import SAMPLE_F32_INTERLEAVED, pal_time_ns, pal_vk_fdtd_bake
from phx_io import write_wav_file


def _parse_int_tuple(spec: String, def0: Int, def1: Int, def2: Int) -> Tuple[Int, Int, Int]:
    if spec.byte_length() == 0:
        return (def0, def1, def2)
    var sep = "x" if "x" in spec else ","
    var parts = spec.split(sep)
    try:
        if len(parts) == 2:
            return (Int(String(parts[0])), Int(String(parts[1])), def2)
        if len(parts) >= 3:
            return (Int(String(parts[0])), Int(String(parts[1])), Int(String(parts[2])))
    except:
        pass
    return (def0, def1, def2)


def cmd_acoustic_bake(
    out_path: String,
    grid_spec: String,
    dims: Int,
    sample_rate: Int,
    duration_sec: Float64,
    dx_m_in: Float64,
    src_spec: String,
    dst_spec: String,
    wall_absorb: Float64,
    pml_width: Int,
    obstacle_spec: String,
    use_gpu: Bool,
) raises:
    """Bakes a physical room Impulse Response (WAV F32) via 2D CPU SIMD or 2D/3D Vulkan Compute FDTD."""
    if out_path.byte_length() == 0:
        raise Error("phoenix acoustic-bake requires -o <output.wav>")
    if sample_rate < 8000 or sample_rate > 192000:
        raise Error("phoenix acoustic-bake requires --sr in [8000..192000]")
    if duration_sec <= 0.002 or duration_sec > 10.0:
        raise Error("phoenix acoustic-bake requires --duration in (0.002..10.0] seconds")

    var def_z = 24 if dims >= 3 else 1
    var def_xy = 40 if dims >= 3 else 64
    var g = _parse_int_tuple(grid_spec, def_xy, def_xy, def_z)
    var nx = g[0]
    var ny = g[1]
    var nz = g[2] if dims >= 3 else 1
    if nx < 16 or ny < 16 or (dims >= 3 and nz < 12):
        raise Error("FDTD grid too small (min 16x16 for 2D, 16x16x12 for 3D)")

    var eff_dims = 3 if nz > 1 else 2
    var min_dx = fdtd_min_stable_dx(sample_rate, eff_dims, 0.92)
    var dx_m = dx_m_in if dx_m_in > 0.0 else min_dx
    var cfl = fdtd_cfl_number(sample_rate, dx_m)
    var cfl_lim = 0.57735 if eff_dims == 3 else 0.70710
    if cfl > cfl_lim:
        raise Error(
            "Unstable CFL number lambda="
            + String(cfl)
            + " > "
            + String(cfl_lim)
            + " (increase --dx >= "
            + String(min_dx)
            + " m)"
        )

    var s_pos = _parse_int_tuple(src_spec, nx // 3, ny // 2, nz // 2)
    var d_pos = _parse_int_tuple(dst_spec, (nx * 2) // 3, ny // 2, nz // 2)
    var num_steps = Int(Float64(sample_rate) * duration_sec)
    if num_steps < 64:
        num_steps = 64

    var ir = List[Float32](length=num_steps, fill=Float32(0.0))
    var t0 = pal_time_ns()
    var backend_used = String("CPU-SIMD-2D")

    # Build voxel room geometry (outer walls inside PML + optional interior acoustic baffle/obstacle)
    var n_cells = nx * ny * nz
    var voxels = List[UInt8](length=n_cells, fill=0)
    var wall_m = pml_width + 1
    if wall_m * 2 + 6 < nx and wall_m * 2 + 6 < ny and (nz == 1 or wall_m * 2 + 6 < nz):
        for z in range(nz):
            for y in range(ny):
                for x in range(nx):
                    var in_box = x >= wall_m and x < nx - wall_m and y >= wall_m and y < ny - wall_m
                    if nz > 1:
                        in_box = in_box and z >= wall_m and z < nz - wall_m
                    if not in_box:
                        continue
                    var on_wall = (
                        x == wall_m or x == nx - wall_m - 1
                        or y == wall_m or y == ny - wall_m - 1
                        or (nz > 1 and (z == wall_m or z == nz - wall_m - 1))
                    )
                    if on_wall:
                        voxels[z * nx * ny + y * nx + x] = 1

    # Optional interior diffraction obstacle `--obstacle x0,y0,x1,y1`
    if obstacle_spec.byte_length() > 0:
        var op = obstacle_spec.split(",")
        if len(op) >= 4:
            var ox0 = Int(String(op[0]))
            var oy0 = Int(String(op[1]))
            var ox1 = Int(String(op[2]))
            var oy1 = Int(String(op[3]))
            for z in range(nz):
                for y in range(oy0, oy1):
                    for x in range(ox0, ox1):
                        if x >= 1 and x < nx - 1 and y >= 1 and y < ny - 1:
                            voxels[z * nx * ny + y * nx + x] = 2

    var absorb = List[Float32](length=16, fill=Float32(wall_absorb))
    absorb[0] = Float32(0.0)
    absorb[2] = Float32(wall_absorb * 0.5)  # harder interior obstacle

    var ran_gpu = False
    if use_gpu or eff_dims == 3:
        var vk_rc = pal_vk_fdtd_bake(
            nx, ny, nz, sample_rate, num_steps, pml_width,
            s_pos[0], s_pos[1], s_pos[2] if eff_dims == 3 else 0,
            d_pos[0], d_pos[1], d_pos[2] if eff_dims == 3 else 0,
            Float32(dx_m), Float32(FDTD_SPEED_OF_SOUND), True,
            Int(voxels.unsafe_ptr()), Int(absorb.unsafe_ptr()), Int(ir.unsafe_ptr()),
        )
        if vk_rc == 0:
            ran_gpu = True
            backend_used = "Vulkan-Compute-3D" if eff_dims == 3 else "Vulkan-Compute-2D"
        elif eff_dims == 3:
            raise Error("3D FDTD requires Vulkan Compute GPU support (phx_vk_fdtd_bake rc=" + String(vk_rc) + ")")

    if not ran_gpu:
        var need = Fdtd2DSolver.required_bytes(nx, ny) + 256
        var mem = List[UInt8](length=need, fill=0)
        var arena = AudioArena(Int(mem.unsafe_ptr()), need)
        var solver = Fdtd2DSolver()
        var rc = solver.init_in_arena(arena, nx, ny, sample_rate, dx_m, pml_width, wall_absorb)
        if rc != PHX_AUD_OK:
            raise Error("Fdtd2DSolver init failed (rc=" + String(rc) + ")")
        solver.set_material_absorption(2, wall_absorb * 0.5)
        var sp = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=solver.solid_addr)
        for i in range(nx * ny):
            sp[unsafe_offset=i] = voxels[i]
        rc = solver.bake_impulse_response(
            s_pos[0], s_pos[1], d_pos[0], d_pos[1], Int(ir.unsafe_ptr()), num_steps, True
        )
        keep(mem)
        if rc != PHX_AUD_OK:
            raise Error("Fdtd2DSolver bake failed (rc=" + String(rc) + ")")

    write_wav_file(
        out_path,
        sample_rate,
        1,
        SAMPLE_F32_INTERLEAVED,
        Int(ir.unsafe_ptr()),
        num_steps * 4,
    )
    var dt_ms = Float64(pal_time_ns() - t0) / 1e6
    var peak: Float32 = 0.0
    for i in range(num_steps):
        var a = -ir[i] if ir[i] < Float32(0.0) else ir[i]
        if a > peak:
            peak = a
    keep(voxels)
    keep(absorb)
    keep(ir)

    print(
        "DONE acoustic-bake | backend="
        + backend_used
        + " grid="
        + String(nx)
        + "x"
        + String(ny)
        + (("x" + String(nz)) if eff_dims == 3 else "")
        + " dx="
        + String(dx_m)
        + "m cfl="
        + String(cfl)
        + " sr="
        + String(sample_rate)
        + " samples="
        + String(num_steps)
        + " peak="
        + String(peak)
        + " time_ms="
        + String(dt_ms)
        + " out="
        + out_path
    )
