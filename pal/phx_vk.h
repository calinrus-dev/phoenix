#ifndef PHOENIX_VK_H
#define PHOENIX_VK_H

#include <stdint.h>
#include "phx_gpu.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t  available;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t api_major;
    uint32_t api_minor;
    uint32_t api_patch;
    uint64_t device_local_vram_bytes;
    char     name[256];
} PhxVkInfo;

/* Probes runtime Vulkan Compute support via dlopen("libvulkan.so.1"). Never fails process on CPU hosts. */
int32_t phx_vk_probe(PhxVkInfo* out_info);

/* Initializes Vulkan Compute instance, compute queue, pipelines, and reusable staging buffers. */
int32_t phx_vk_init(void);

/* Cleanly destroys Vulkan device, buffers, pipelines, and instance. */
void phx_vk_shutdown(void);

const char* phx_vk_last_error(void);

/*
 * Executes a fused video filter plan on ANY Vulkan 1.1+ GPU (NVIDIA, AMD, Intel, Apple MoltenVK):
 *   host YUV420p -> Vulkan Compute (noscale OR 2-pass Bilinear/Lanczos3 + 3x4 affine + clamp + gamma)
 *   -> host RGBA8 (out_pix_fmt=2) or YUV420p (out_pix_fmt=0).
 * If `vram_iters > 1`, dispatches the compute pipeline `vram_iters` times purely in GPU memory
 * before reading back once (for pure GPU compute benchmarking).
 */
int32_t phx_vk_exec_video_plan_host(
    const PhxGpuVideoPlan* plan,
    const uint8_t* src_y, int32_t src_y_stride,
    const uint8_t* src_u, int32_t src_u_stride,
    const uint8_t* src_v, int32_t src_v_stride,
    uint8_t* dst_p0, int32_t dst_s0,
    uint8_t* dst_p1, int32_t dst_s1,
    uint8_t* dst_p2, int32_t dst_s2,
    int32_t vram_iters
);

#ifdef __cplusplus
}
#endif

#endif /* PHOENIX_VK_H */
