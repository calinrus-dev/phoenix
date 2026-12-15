#ifndef PHOENIX_GPU_H
#define PHOENIX_GPU_H

#include <stdint.h>
#include "phx_pal.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phoenix C11 GPU Compute Backend (runtime dlopen CUDA Driver API + NVRTC JIT).
 * Zero link-time GPU dependency: degrades cleanly on CPU-only hosts.
 * Shares CUDA Primary Context for zero-copy DLPack v1.0 (kDLCUDA) interop.
 */

typedef struct {
    int32_t  available;
    int32_t  device_id;
    int32_t  sm_major;
    int32_t  sm_minor;
    int32_t  sm_count;
    uint64_t total_vram_bytes;
    char     name[128];
} PhxGpuInfo;

/* Fused video filter execution descriptor matching phx_dsp.FusedVideoPlan. */
typedef struct {
    int32_t src_w;
    int32_t src_h;
    int32_t dst_w;
    int32_t dst_h;
    int32_t crop_x;
    int32_t crop_y;
    int32_t crop_w;
    int32_t crop_h;
    int32_t in_matrix;      /* 1=BT601, 2=BT709, 3=BT2020 */
    int32_t in_range;       /* 0=LIMITED, 1=FULL */
    int32_t out_pix_fmt;    /* 1=YUV420P, 2=RGB24, 3=RGBA */
    int32_t out_matrix;
    int32_t out_range;
    int32_t filter_kind;    /* 0=BILINEAR, 1=LANCZOS3 */
    int32_t do_scale;
    int32_t do_affine;
    int32_t do_clamp;
    int32_t do_gamma;
    float   m[12];          /* 3x4 affine RGB matrix (row-major) */
    float   clamp_min;
    float   clamp_max;
    float   gamma_exp;
} PhxGpuVideoPlan;

/* Probe / lifecycle. */
int32_t  phx_gpu_probe(PhxGpuInfo* out_info);
int32_t  phx_gpu_init(int32_t device_id);
void     phx_gpu_shutdown(void);
int32_t  phx_gpu_sync(void);
const char* phx_gpu_last_error(void);
void*    phx_gpu_get_cuda_context(void);
void*    phx_gpu_get_cuda_stream(void);

/* Refcounted VRAM buffer handle (opaque PhxGpuBufferBlock*). */
void*    phx_gpu_buf_alloc(uint64_t byte_size);
void     phx_gpu_buf_retain(void* handle);
void     phx_gpu_buf_release(void* handle);
uint64_t phx_gpu_buf_device_ptr(void* handle);
uint64_t phx_gpu_buf_size(void* handle);
int32_t  phx_gpu_memcpy_h2d(void* dst_gpu_handle, uint64_t dst_off, const uint8_t* src_host, uint64_t bytes);
int32_t  phx_gpu_memcpy_d2h(uint8_t* dst_host, void* src_gpu_handle, uint64_t src_off, uint64_t bytes);

/* Zero-copy DLPack v1.0 (kDLCUDA) export retaining the VRAM buffer handle. */
PhxDLManagedTensorVersioned* phx_gpu_dlpack_export_plane(
    void* gpu_buf_handle,
    uint64_t byte_offset,
    uint8_t dtype_code,
    uint8_t dtype_bits,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* strides,
    uint64_t flags
);

/*
 * Executes a fused video pipeline entirely on GPU VRAM:
 *   src_y/u/v_dev + strides -> [crop] -> [YUV->RGB] -> [scale Bilinear/Lanczos3]
 *   -> [3x4 affine grade] -> [clamp] -> [Chebyshev gamma] -> [RGB24/RGBA or YUV420p].
 *
 * For RGB24/RGBA output: uses dst_p0_dev (stride dst_s0).
 * For YUV420p output: uses dst_p0_dev (Y), dst_p1_dev (U), dst_p2_dev (V).
 */
int32_t phx_gpu_exec_video_plan(
    const PhxGpuVideoPlan* plan,
    uint64_t src_y_dev, int32_t src_y_stride,
    uint64_t src_u_dev, int32_t src_u_stride,
    uint64_t src_v_dev, int32_t src_v_stride,
    uint64_t dst_p0_dev, int32_t dst_s0,
    uint64_t dst_p1_dev, int32_t dst_s1,
    uint64_t dst_p2_dev, int32_t dst_s2
);

/*
 * Zero-copy NV12 VRAM <-> NV12 VRAM fused filter pipeline (for NVDEC -> CUDA -> NVENC).
 * Reads semi-planar NV12 (src_y_dev, src_uv_dev, src_pitch) and writes NV12 (dst_y_dev, dst_uv_dev, dst_pitch).
 */
int32_t phx_gpu_exec_nv12_plan(
    const PhxGpuVideoPlan* plan,
    uint64_t src_y_dev, uint64_t src_uv_dev, int32_t src_pitch,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch
);

/* Converts planar YUV420p VRAM frame into semi-planar NV12 VRAM buffer (for feeding NVENC). */
int32_t phx_gpu_yuv420_to_nv12(
    uint64_t src_y_dev, int32_t src_y_stride,
    uint64_t src_u_dev, int32_t src_u_stride,
    uint64_t src_v_dev, int32_t src_v_stride,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch,
    int32_t width, int32_t height
);

/* Converts packed RGBA8/BGRA8/RGB24 VRAM buffer into semi-planar NV12 VRAM buffer (for HW record). */
int32_t phx_gpu_packed_rgb_to_nv12(
    uint64_t src_rgb_dev, int32_t src_bpp, int32_t is_bgr,
    int32_t out_matrix, int32_t out_range,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch,
    int32_t width, int32_t height
);

/* Copies tightly-packed NV12 VRAM buffer into pitched NV12 VRAM buffer (for direct NV12 -> NVENC). */
int32_t phx_gpu_nv12_pack_pitch(
    uint64_t src_nv12_dev,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch,
    int32_t width, int32_t height
);

#ifdef __cplusplus
}
#endif

#endif /* PHOENIX_GPU_H */
