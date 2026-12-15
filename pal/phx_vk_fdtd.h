/* Phoenix Clean-Room Vulkan Compute SPIR-V 2D/3D Acoustic FDTD IR Baker C11 ABI (<= 4 args).
 * MIT OR Apache-2.0 — 100% runtime dlopen("libvulkan.so.1"), zero CUDA dependency.
 */
#ifndef PHX_VK_FDTD_H
#define PHX_VK_FDTD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;           /* 1 = 2D solver, > 1 = 3D solver */
    uint32_t sample_rate;
    uint32_t num_steps;
    uint32_t pml_width;
    uint32_t src_x;
    uint32_t src_y;
    uint32_t src_z;
    uint32_t dst_x;
    uint32_t dst_y;
    uint32_t dst_z;
    float    dx_m;
    float    speed_of_sound; /* default 343.0 m/s if <= 0 */
    uint32_t normalize_ir;   /* 1 = normalize peak to 0.95 */
    uint32_t reserved;
} PhxFdtdBakeDesc;

/* Runs 2D or 3D Acoustic FDTD wave propagation on ANY Vulkan 1.1+ GPU (NVIDIA/AMD/Intel/Apple).
 * `voxel_mat` (nx*ny*nz uint8_t: 0=air, 1..15=wall material; may be NULL for open PML air).
 * `mat_absorb` (16 floats [0..1]; may be NULL for default 0.15).
 * `out_ir` receives `desc->num_steps` Float32 receiver pressure samples.
 * Returns 0 on success, < 0 on invalid CFL / unavailable Vulkan / error. */
int32_t phx_vk_fdtd_bake(
    const PhxFdtdBakeDesc* desc,
    const uint8_t*         voxel_mat,
    const float*           mat_absorb,
    float*                 out_ir
);

#ifdef __cplusplus
}
#endif

#endif /* PHX_VK_FDTD_H */
