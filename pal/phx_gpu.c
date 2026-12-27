#define _POSIX_C_SOURCE 200809L

#include "phx_gpu.h"
#include "phx_gpu_kernels.h"
#include "phx_gpu_runtime.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(PhxGpuInfo) == 160, "PhxGpuInfo ABI size mismatch");
_Static_assert(offsetof(PhxGpuInfo, total_vram_bytes) == 24, "PhxGpuInfo vram offset mismatch");
_Static_assert(offsetof(PhxGpuInfo, name) == 32, "PhxGpuInfo name offset mismatch");
_Static_assert(sizeof(PhxGpuVideoPlan) == 132, "PhxGpuVideoPlan ABI size mismatch");
_Static_assert(offsetof(PhxGpuVideoPlan, m) == 72, "PhxGpuVideoPlan m offset mismatch");
_Static_assert(offsetof(PhxGpuVideoPlan, clamp_min) == 120, "PhxGpuVideoPlan clamp_min offset mismatch");

int32_t phx_gpu_probe(PhxGpuInfo* out_info) {
    if (!out_info) return PHX_PAL_ERR_INVALID;
    memset(out_info, 0, sizeof(*out_info));
    if (!gpu_load_libs()) return PHX_PAL_ERR_IO;

    int count = 0;
    if (g_gpu.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
        gpu_set_err("No CUDA devices detected");
        return PHX_PAL_ERR_IO;
    }

    CUdevice dev = 0;
    if (g_gpu.cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return PHX_PAL_ERR_IO;
    out_info->available = 1;
    out_info->device_id = 0;
    g_gpu.cuDeviceGetName(out_info->name, (int)sizeof(out_info->name), dev);
    size_t vram = 0;
    if (g_gpu.cuDeviceTotalMem) g_gpu.cuDeviceTotalMem(&vram, dev);
    out_info->total_vram_bytes = (uint64_t)vram;
    if (g_gpu.cuDeviceGetAttribute) {
        int maj = 0, min = 0, sm = 0;
        g_gpu.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        g_gpu.cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        g_gpu.cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        out_info->sm_major = maj;
        out_info->sm_minor = min;
        out_info->sm_count = sm;
    }
    return PHX_PAL_OK;
}

static uint64_t fnv1a_64(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (uint64_t)(unsigned char)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

static char* load_cached_ptx(const char* cache_path) {
    FILE* f = fopen(cache_path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char* buf = (char*)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (nr != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    return buf;
}

static void save_cached_ptx(const char* cache_path, const char* ptx, size_t ptx_sz) {
    char tmp_path[300];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", cache_path);
    FILE* f = fopen(tmp_path, "wb");
    if (!f) return;
    if (fwrite(ptx, 1, ptx_sz, f) == ptx_sz) {
        fclose(f);
        rename(tmp_path, cache_path);
    } else {
        fclose(f);
        remove(tmp_path);
    }
}

int32_t phx_gpu_init(int32_t device_id) {
    if (g_gpu.initialized) {
        g_gpu.cuCtxSetCurrent(g_gpu.ctx);
        return PHX_PAL_OK;
    }
    if (!gpu_load_libs()) return PHX_PAL_ERR_IO;

    int count = 0;
    if (g_gpu.cuDeviceGetCount(&count) != CUDA_SUCCESS || device_id < 0 || device_id >= count) {
        gpu_set_err("Requested CUDA device_id out of range");
        return PHX_PAL_ERR_INVALID;
    }
    if (g_gpu.cuDeviceGet(&g_gpu.dev, device_id) != CUDA_SUCCESS) return PHX_PAL_ERR_IO;

    PhxGpuInfo info;
    memset(&info, 0, sizeof(info));
    phx_gpu_probe(&info);
    g_gpu.info = info;
    g_gpu.info.device_id = device_id;

    if (g_gpu.cuDevicePrimaryCtxRetain(&g_gpu.ctx, g_gpu.dev) != CUDA_SUCCESS) {
        gpu_set_err("cuDevicePrimaryCtxRetain failed");
        return PHX_PAL_ERR_IO;
    }
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != CUDA_SUCCESS) {
        gpu_set_err("cuCtxSetCurrent failed");
        return PHX_PAL_ERR_IO;
    }
    if (g_gpu.cuStreamCreate(&g_gpu.stream, 0) != CUDA_SUCCESS) {
        gpu_set_err("cuStreamCreate failed");
        return PHX_PAL_ERR_IO;
    }

    int sm_maj = g_gpu.info.sm_major > 0 ? g_gpu.info.sm_major : 7;
    int sm_min = g_gpu.info.sm_minor >= 0 ? g_gpu.info.sm_minor : 5;
    uint64_t src_hash = fnv1a_64(PHX_CUDA_KERNELS_SRC);
    char cache_path[256];
    snprintf(
        cache_path, sizeof(cache_path),
        "/tmp/phoenix_ptx_sm%d%d_%016llx.ptx",
        sm_maj, sm_min, (unsigned long long)src_hash
    );

    char* ptx = load_cached_ptx(cache_path);
    if (!ptx) {
        /* JIT-compile fused CUDA kernels once per SM+source hash via NVRTC. */
        nvrtcProgram prog = NULL;
        if (g_gpu.nvrtcCreateProgram(&prog, PHX_CUDA_KERNELS_SRC, "phx_gpu_kernels.cu", 0, NULL, NULL) != NVRTC_SUCCESS) {
            gpu_set_err("nvrtcCreateProgram failed");
            return PHX_PAL_ERR_IO;
        }
        char arch_opt[64];
        snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", sm_maj, sm_min);
        const char* opts[2] = { arch_opt, "--use_fast_math" };
        nvrtcResult cres = g_gpu.nvrtcCompileProgram(prog, 2, opts);
        if (cres != NVRTC_SUCCESS) {
            size_t log_sz = 0;
            if (g_gpu.nvrtcGetProgramLogSize && g_gpu.nvrtcGetProgramLogSize(prog, &log_sz) == NVRTC_SUCCESS && log_sz > 1) {
                char* log_buf = (char*)malloc(log_sz);
                if (log_buf) {
                    g_gpu.nvrtcGetProgramLog(prog, log_buf);
                    snprintf(g_gpu.last_err, sizeof(g_gpu.last_err), "NVRTC compile failed: %.450s", log_buf);
                    free(log_buf);
                }
            } else {
                gpu_set_err("NVRTC compile failed");
            }
            g_gpu.nvrtcDestroyProgram(&prog);
            return PHX_PAL_ERR_IO;
        }

        size_t ptx_sz = 0;
        g_gpu.nvrtcGetPTXSize(prog, &ptx_sz);
        ptx = (char*)malloc(ptx_sz + 1);
        if (!ptx) {
            g_gpu.nvrtcDestroyProgram(&prog);
            return PHX_PAL_ERR_ALLOC;
        }
        g_gpu.nvrtcGetPTX(prog, ptx);
        ptx[ptx_sz] = '\0';
        g_gpu.nvrtcDestroyProgram(&prog);
        save_cached_ptx(cache_path, ptx, ptx_sz);
    }

    CUresult mres = g_gpu.cuModuleLoadData(&g_gpu.mod, ptx);
    free(ptx);
    if (mres != CUDA_SUCCESS) {
        snprintf(g_gpu.last_err, sizeof(g_gpu.last_err), "cuModuleLoadData failed (code=%d)", mres);
        return PHX_PAL_ERR_IO;
    }

    if (g_gpu.cuModuleGetFunction(&g_gpu.fn_noscale_rgb, g_gpu.mod, "phx_k_fused_noscale_rgb") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_noscale_yuv420, g_gpu.mod, "phx_k_fused_noscale_yuv420") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_h_yuv_scale, g_gpu.mod, "phx_k_h_yuv_scale") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_v_scale_rgb, g_gpu.mod, "phx_k_v_scale_rgb") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_v_scale_yuv420, g_gpu.mod, "phx_k_v_scale_yuv420") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_yuv420_to_nv12, g_gpu.mod, "phx_k_yuv420_to_nv12") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_nv12_noscale, g_gpu.mod, "phx_k_nv12_fused_noscale_nv12") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_h_nv12_scale, g_gpu.mod, "phx_k_h_nv12_scale") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_v_scale_nv12, g_gpu.mod, "phx_k_v_scale_nv12") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_packed_rgb_to_nv12, g_gpu.mod, "phx_k_packed_rgb_to_nv12") != CUDA_SUCCESS ||
        g_gpu.cuModuleGetFunction(&g_gpu.fn_nv12_pack_pitch, g_gpu.mod, "phx_k_nv12_pack_pitch") != CUDA_SUCCESS) {
        gpu_set_err("cuModuleGetFunction failed for fused kernel");
        return PHX_PAL_ERR_IO;
    }

    g_gpu.initialized = 1;
    return PHX_PAL_OK;
}

void phx_gpu_shutdown(void) {
    if (!g_gpu.initialized) return;
    g_gpu.cuCtxSetCurrent(g_gpu.ctx);
    if (g_gpu.stream) {
        g_gpu.cuStreamSynchronize(g_gpu.stream);
        g_gpu.cuStreamDestroy(g_gpu.stream);
        g_gpu.stream = NULL;
    }
    if (g_gpu.scratch_dev) {
        g_gpu.cuMemFree(g_gpu.scratch_dev);
        g_gpu.scratch_dev = 0;
        g_gpu.scratch_cap = 0;
    }
    if (g_gpu.mod) {
        g_gpu.cuModuleUnload(g_gpu.mod);
        g_gpu.mod = NULL;
    }
    if (g_gpu.cuDevicePrimaryCtxRelease) {
        g_gpu.cuDevicePrimaryCtxRelease(g_gpu.dev);
    }
    g_gpu.ctx = NULL;
    g_gpu.initialized = 0;
}

int32_t phx_gpu_sync(void) {
    if (!g_gpu.initialized) return PHX_PAL_ERR_INVALID;
    return (g_gpu.cuStreamSynchronize(g_gpu.stream) == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}

void* phx_gpu_get_cuda_context(void) {
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return NULL;
    g_gpu.cuCtxSetCurrent(g_gpu.ctx);
    return (void*)g_gpu.ctx;
}

void* phx_gpu_get_cuda_stream(void) {
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return NULL;
    return (void*)g_gpu.stream;
}

/* -------------------- Refcounted VRAM Buffer & kDLCUDA DLPack -------------------- */

typedef struct {
    atomic_int_fast64_t refcount;
    CUdeviceptr         dev_ptr;
    uint64_t            size;
    int32_t             device_id;
} PhxGpuBufferBlock;

void* phx_gpu_buf_alloc(uint64_t byte_size) {
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return NULL;
    uint64_t alloc_sz = byte_size == 0 ? 64u : byte_size;
    PhxGpuBufferBlock* blk = (PhxGpuBufferBlock*)calloc(1, sizeof(PhxGpuBufferBlock));
    if (!blk) return NULL;
    if (g_gpu.cuMemAlloc(&blk->dev_ptr, (size_t)alloc_sz) != CUDA_SUCCESS) {
        free(blk);
        gpu_set_err("cuMemAlloc failed");
        return NULL;
    }
    atomic_init(&blk->refcount, 1);
    blk->size = byte_size;
    blk->device_id = g_gpu.info.device_id;
    return (void*)blk;
}

void phx_gpu_buf_retain(void* handle) {
    if (!handle) return;
    PhxGpuBufferBlock* blk = (PhxGpuBufferBlock*)handle;
    atomic_fetch_add_explicit(&blk->refcount, 1, memory_order_relaxed);
}

void phx_gpu_buf_release(void* handle) {
    if (!handle) return;
    PhxGpuBufferBlock* blk = (PhxGpuBufferBlock*)handle;
    if (atomic_fetch_sub_explicit(&blk->refcount, 1, memory_order_acq_rel) == 1) {
        if (blk->dev_ptr && g_gpu.cuMemFree) {
            g_gpu.cuMemFree(blk->dev_ptr);
        }
        free(blk);
    }
}

uint64_t phx_gpu_buf_device_ptr(void* handle) {
    if (!handle) return 0;
    return (uint64_t)((PhxGpuBufferBlock*)handle)->dev_ptr;
}

uint64_t phx_gpu_buf_size(void* handle) {
    if (!handle) return 0;
    return ((PhxGpuBufferBlock*)handle)->size;
}

int32_t phx_gpu_memcpy_h2d(void* dst_gpu_handle, uint64_t dst_off, const uint8_t* src_host, uint64_t bytes) {
    if (!g_gpu.initialized || !dst_gpu_handle || (!src_host && bytes > 0)) return PHX_PAL_ERR_INVALID;
    PhxGpuBufferBlock* blk = (PhxGpuBufferBlock*)dst_gpu_handle;
    if (dst_off + bytes > blk->size) return PHX_PAL_ERR_INVALID;
    if (bytes == 0) return PHX_PAL_OK;
    CUresult r = g_gpu.cuMemcpyHtoDAsync(blk->dev_ptr + dst_off, src_host, (size_t)bytes, g_gpu.stream);
    return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}

int32_t phx_gpu_memcpy_d2h(uint8_t* dst_host, void* src_gpu_handle, uint64_t src_off, uint64_t bytes) {
    if (!g_gpu.initialized || !src_gpu_handle || (!dst_host && bytes > 0)) return PHX_PAL_ERR_INVALID;
    PhxGpuBufferBlock* blk = (PhxGpuBufferBlock*)src_gpu_handle;
    if (src_off + bytes > blk->size) return PHX_PAL_ERR_INVALID;
    if (bytes == 0) return PHX_PAL_OK;
    CUresult r = g_gpu.cuMemcpyDtoHAsync(dst_host, blk->dev_ptr + src_off, (size_t)bytes, g_gpu.stream);
    if (r != CUDA_SUCCESS) return PHX_PAL_ERR_IO;
    return phx_gpu_sync();
}

typedef struct {
    PhxGpuBufferBlock* block;
    int64_t*           shape;
    int64_t*           strides;
} PhxGpuDlpackCtx;

static void gpu_dlpack_deleter(PhxDLManagedTensorVersioned* self) {
    if (!self) return;
    PhxGpuDlpackCtx* ctx = (PhxGpuDlpackCtx*)self->manager_ctx;
    if (ctx) {
        if (ctx->block) phx_gpu_buf_release(ctx->block);
        free(ctx->shape);
        free(ctx->strides);
        free(ctx);
    }
    free(self);
}

PhxDLManagedTensorVersioned* phx_gpu_dlpack_export_plane(
    void* gpu_buf_handle,
    uint64_t byte_offset,
    uint8_t dtype_code,
    uint8_t dtype_bits,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* strides,
    uint64_t flags
) {
    if (!gpu_buf_handle || ndim <= 0 || ndim > 8 || !shape || !strides) return NULL;
    PhxGpuBufferBlock* blk = (PhxGpuBufferBlock*)gpu_buf_handle;

    PhxDLManagedTensorVersioned* tensor = (PhxDLManagedTensorVersioned*)calloc(1, sizeof(*tensor));
    PhxGpuDlpackCtx* ctx = (PhxGpuDlpackCtx*)calloc(1, sizeof(*ctx));
    int64_t* sh = (int64_t*)malloc((size_t)ndim * sizeof(int64_t));
    int64_t* st = (int64_t*)malloc((size_t)ndim * sizeof(int64_t));
    if (!tensor || !ctx || !sh || !st) {
        free(tensor); free(ctx); free(sh); free(st);
        return NULL;
    }
    memcpy(sh, shape, (size_t)ndim * sizeof(int64_t));
    memcpy(st, strides, (size_t)ndim * sizeof(int64_t));
    phx_gpu_buf_retain(blk);

    ctx->block = blk;
    ctx->shape = sh;
    ctx->strides = st;

    tensor->version.major = PHX_DLPACK_MAJOR_VERSION;
    tensor->version.minor = PHX_DLPACK_MINOR_VERSION;
    tensor->manager_ctx = ctx;
    tensor->deleter = gpu_dlpack_deleter;
    tensor->flags = flags;
    tensor->dl_tensor.data = (void*)(uintptr_t)blk->dev_ptr;
    tensor->dl_tensor.device.device_type = PHX_KDL_CUDA;
    tensor->dl_tensor.device.device_id = blk->device_id;
    tensor->dl_tensor.ndim = ndim;
    tensor->dl_tensor.dtype.code = dtype_code;
    tensor->dl_tensor.dtype.bits = dtype_bits;
    tensor->dl_tensor.dtype.lanes = 1u;
    tensor->dl_tensor.shape = sh;
    tensor->dl_tensor.strides = st;
    tensor->dl_tensor.byte_offset = byte_offset;
    return tensor;
}

/* -------------------- Fused GPU Video Pipeline Execution -------------------- */

static int32_t gpu_ensure_scratch(uint64_t bytes) {
    if (g_gpu.scratch_cap >= bytes) return PHX_PAL_OK;
    if (g_gpu.scratch_dev) {
        g_gpu.cuMemFree(g_gpu.scratch_dev);
        g_gpu.scratch_dev = 0;
        g_gpu.scratch_cap = 0;
    }
    if (g_gpu.cuMemAlloc(&g_gpu.scratch_dev, (size_t)bytes) != CUDA_SUCCESS) {
        gpu_set_err("cuMemAlloc failed for GPU scale scratch");
        return PHX_PAL_ERR_ALLOC;
    }
    g_gpu.scratch_cap = bytes;
    return PHX_PAL_OK;
}

int32_t phx_gpu_exec_video_plan(
    const PhxGpuVideoPlan* plan,
    uint64_t src_y_dev, int32_t src_y_stride,
    uint64_t src_u_dev, int32_t src_u_stride,
    uint64_t src_v_dev, int32_t src_v_stride,
    uint64_t dst_p0_dev, int32_t dst_s0,
    uint64_t dst_p1_dev, int32_t dst_s1,
    uint64_t dst_p2_dev, int32_t dst_s2
) {
    if (!plan) return PHX_PAL_ERR_INVALID;
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return PHX_PAL_ERR_IO;

    CUdeviceptr y_p = (CUdeviceptr)src_y_dev;
    CUdeviceptr u_p = (CUdeviceptr)src_u_dev;
    CUdeviceptr v_p = (CUdeviceptr)src_v_dev;
    CUdeviceptr d0  = (CUdeviceptr)dst_p0_dev;
    CUdeviceptr d1  = (CUdeviceptr)dst_p1_dev;
    CUdeviceptr d2  = (CUdeviceptr)dst_p2_dev;

    int32_t src_w = plan->src_w, src_h = plan->src_h;
    int32_t crop_x = plan->crop_x, crop_y = plan->crop_y;
    int32_t crop_w = plan->crop_w > 0 ? plan->crop_w : src_w;
    int32_t crop_h = plan->crop_h > 0 ? plan->crop_h : src_h;
    int32_t dst_w = plan->dst_w, dst_h = plan->dst_h;
    int32_t in_mat = plan->in_matrix, in_rng = plan->in_range;
    int32_t out_mat = plan->out_matrix, out_rng = plan->out_range;
    int32_t flt = plan->filter_kind;
    int32_t do_aff = plan->do_affine;
    int32_t do_clp = plan->do_clamp;
    int32_t do_gam = plan->do_gamma;
    float m00 = plan->m[0],  m01 = plan->m[1],  m02 = plan->m[2],  b0 = plan->m[3];
    float m10 = plan->m[4],  m11 = plan->m[5],  m12 = plan->m[6],  b1 = plan->m[7];
    float m20 = plan->m[8],  m21 = plan->m[9],  m22 = plan->m[10], b2 = plan->m[11];
    float cmin = plan->clamp_min, cmax = plan->clamp_max, gexp = plan->gamma_exp;

    const unsigned int bx = 16u, by = 16u;

    if (!plan->do_scale) {
        if (plan->out_pix_fmt == 2 || plan->out_pix_fmt == 3) {
            int32_t out_bpp = (plan->out_pix_fmt == 3) ? 4 : 3;
            void* args[] = {
                &y_p, &src_y_stride, &u_p, &src_u_stride, &v_p, &src_v_stride,
                &d0, &dst_s0, &src_w, &src_h, &crop_x, &crop_y, &dst_w, &dst_h,
                &in_mat, &in_rng, &out_bpp,
                &do_aff, &m00, &m01, &m02, &b0, &m10, &m11, &m12, &b1, &m20, &m21, &m22, &b2,
                &do_clp, &cmin, &cmax, &do_gam, &gexp
            };
            unsigned int gx = ((unsigned int)dst_w + bx - 1u) / bx;
            unsigned int gy = ((unsigned int)dst_h + by - 1u) / by;
            CUresult r = g_gpu.cuLaunchKernel(
                g_gpu.fn_noscale_rgb, gx, gy, 1u, bx, by, 1u, 0u, g_gpu.stream, args, NULL
            );
            return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
        }
        /* No-scale YUV420p -> YUV420p */
        void* args[] = {
            &y_p, &src_y_stride, &u_p, &src_u_stride, &v_p, &src_v_stride,
            &d0, &dst_s0, &d1, &dst_s1, &d2, &dst_s2,
            &src_w, &src_h, &crop_x, &crop_y, &dst_w, &dst_h,
            &in_mat, &in_rng, &out_mat, &out_rng,
            &do_aff, &m00, &m01, &m02, &b0, &m10, &m11, &m12, &b1, &m20, &m21, &m22, &b2,
            &do_clp, &cmin, &cmax, &do_gam, &gexp
        };
        unsigned int gw = ((unsigned int)((dst_w + 1) / 2) + bx - 1u) / bx;
        unsigned int gh = ((unsigned int)((dst_h + 1) / 2) + by - 1u) / by;
        CUresult r = g_gpu.cuLaunchKernel(
            g_gpu.fn_noscale_yuv420, gw, gh, 1u, bx, by, 1u, 0u, g_gpu.stream, args, NULL
        );
        return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
    }

    /* Separable 2-pass Bilinear/Lanczos3 GPU pipeline with reusable VRAM FP32 planar scratch. */
    uint64_t plane_bytes = (uint64_t)dst_w * (uint64_t)crop_h * sizeof(float);
    int32_t sres = gpu_ensure_scratch(plane_bytes * 3u);
    if (sres != PHX_PAL_OK) return sres;

    CUdeviceptr tmp_r = g_gpu.scratch_dev;
    CUdeviceptr tmp_g = g_gpu.scratch_dev + plane_bytes;
    CUdeviceptr tmp_b = g_gpu.scratch_dev + plane_bytes * 2u;

    void* h_args[] = {
        &y_p, &src_y_stride, &u_p, &src_u_stride, &v_p, &src_v_stride,
        &tmp_r, &tmp_g, &tmp_b,
        &src_w, &src_h, &crop_x, &crop_y, &crop_w, &crop_h,
        &dst_w, &in_mat, &in_rng, &flt
    };
    unsigned int hgx = ((unsigned int)dst_w + bx - 1u) / bx;
    unsigned int hgy = ((unsigned int)crop_h + by - 1u) / by;
    if (g_gpu.cuLaunchKernel(g_gpu.fn_h_yuv_scale, hgx, hgy, 1u, bx, by, 1u, 0u, g_gpu.stream, h_args, NULL) != CUDA_SUCCESS) {
        return PHX_PAL_ERR_IO;
    }

    if (plan->out_pix_fmt == 2 || plan->out_pix_fmt == 3) {
        int32_t out_bpp = (plan->out_pix_fmt == 3) ? 4 : 3;
        void* v_args[] = {
            &tmp_r, &tmp_g, &tmp_b, &d0, &dst_s0,
            &crop_h, &dst_w, &dst_h, &flt, &out_bpp,
            &do_aff, &m00, &m01, &m02, &b0, &m10, &m11, &m12, &b1, &m20, &m21, &m22, &b2,
            &do_clp, &cmin, &cmax, &do_gam, &gexp
        };
        unsigned int vgx = ((unsigned int)dst_w + bx - 1u) / bx;
        unsigned int vgy = ((unsigned int)dst_h + by - 1u) / by;
        CUresult r = g_gpu.cuLaunchKernel(
            g_gpu.fn_v_scale_rgb, vgx, vgy, 1u, bx, by, 1u, 0u, g_gpu.stream, v_args, NULL
        );
        return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
    }

    void* v_args[] = {
        &tmp_r, &tmp_g, &tmp_b,
        &d0, &dst_s0, &d1, &dst_s1, &d2, &dst_s2,
        &crop_h, &dst_w, &dst_h, &flt, &out_mat, &out_rng,
        &do_aff, &m00, &m01, &m02, &b0, &m10, &m11, &m12, &b1, &m20, &m21, &m22, &b2,
        &do_clp, &cmin, &cmax, &do_gam, &gexp
    };
    unsigned int gw = ((unsigned int)((dst_w + 1) / 2) + bx - 1u) / bx;
    unsigned int gh = ((unsigned int)((dst_h + 1) / 2) + by - 1u) / by;
    CUresult r = g_gpu.cuLaunchKernel(
        g_gpu.fn_v_scale_yuv420, gw, gh, 1u, bx, by, 1u, 0u, g_gpu.stream, v_args, NULL
    );
    return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}

int32_t phx_gpu_yuv420_to_nv12(
    uint64_t src_y_dev, int32_t src_y_stride,
    uint64_t src_u_dev, int32_t src_u_stride,
    uint64_t src_v_dev, int32_t src_v_stride,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch,
    int32_t width, int32_t height
) {
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return PHX_PAL_ERR_IO;
    CUdeviceptr sy = (CUdeviceptr)src_y_dev, su = (CUdeviceptr)src_u_dev, sv = (CUdeviceptr)src_v_dev;
    CUdeviceptr dy = (CUdeviceptr)dst_y_dev, duv = (CUdeviceptr)dst_uv_dev;
    void* args[] = { &sy, &src_y_stride, &su, &src_u_stride, &sv, &src_v_stride, &dy, &duv, &dst_pitch, &width, &height };
    const unsigned int bx = 16u, by = 16u;
    unsigned int gw = ((unsigned int)((width + 1) / 2) + bx - 1u) / bx;
    unsigned int gh = ((unsigned int)((height + 1) / 2) + by - 1u) / by;
    CUresult r = g_gpu.cuLaunchKernel(
        g_gpu.fn_yuv420_to_nv12, gw, gh, 1u, bx, by, 1u, 0u, g_gpu.stream, args, NULL
    );
    return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}

int32_t phx_gpu_exec_nv12_plan(
    const PhxGpuVideoPlan* plan,
    uint64_t src_y_dev, uint64_t src_uv_dev, int32_t src_pitch,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch
) {
    if (!plan) return PHX_PAL_ERR_INVALID;
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return PHX_PAL_ERR_IO;

    CUdeviceptr sy_p = (CUdeviceptr)src_y_dev, suv_p = (CUdeviceptr)src_uv_dev;
    CUdeviceptr dy_p = (CUdeviceptr)dst_y_dev, duv_p = (CUdeviceptr)dst_uv_dev;

    int32_t src_w = plan->src_w, src_h = plan->src_h;
    int32_t crop_x = plan->crop_x, crop_y = plan->crop_y;
    int32_t crop_w = plan->crop_w > 0 ? plan->crop_w : src_w;
    int32_t crop_h = plan->crop_h > 0 ? plan->crop_h : src_h;
    int32_t dst_w = plan->dst_w, dst_h = plan->dst_h;
    int32_t in_mat = plan->in_matrix, in_rng = plan->in_range;
    int32_t out_mat = plan->out_matrix, out_rng = plan->out_range;
    int32_t flt = plan->filter_kind;
    int32_t do_aff = plan->do_affine, do_clp = plan->do_clamp, do_gam = plan->do_gamma;
    float m00 = plan->m[0],  m01 = plan->m[1],  m02 = plan->m[2],  b0 = plan->m[3];
    float m10 = plan->m[4],  m11 = plan->m[5],  m12 = plan->m[6],  b1 = plan->m[7];
    float m20 = plan->m[8],  m21 = plan->m[9],  m22 = plan->m[10], b2 = plan->m[11];
    float cmin = plan->clamp_min, cmax = plan->clamp_max, gexp = plan->gamma_exp;

    const unsigned int bx = 16u, by = 16u;
    if (!plan->do_scale) {
        void* args[] = {
            &sy_p, &suv_p, &src_pitch, &dy_p, &duv_p, &dst_pitch,
            &src_w, &src_h, &crop_x, &crop_y, &dst_w, &dst_h,
            &in_mat, &in_rng, &out_mat, &out_rng,
            &do_aff, &m00, &m01, &m02, &b0, &m10, &m11, &m12, &b1, &m20, &m21, &m22, &b2,
            &do_clp, &cmin, &cmax, &do_gam, &gexp
        };
        unsigned int gw = ((unsigned int)((dst_w + 1) / 2) + bx - 1u) / bx;
        unsigned int gh = ((unsigned int)((dst_h + 1) / 2) + by - 1u) / by;
        CUresult r = g_gpu.cuLaunchKernel(
            g_gpu.fn_nv12_noscale, gw, gh, 1u, bx, by, 1u, 0u, g_gpu.stream, args, NULL
        );
        return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
    }

    uint64_t plane_bytes = (uint64_t)dst_w * (uint64_t)crop_h * sizeof(float);
    int32_t sres = gpu_ensure_scratch(plane_bytes * 3u);
    if (sres != PHX_PAL_OK) return sres;
    CUdeviceptr tmp_r = g_gpu.scratch_dev;
    CUdeviceptr tmp_g = g_gpu.scratch_dev + plane_bytes;
    CUdeviceptr tmp_b = g_gpu.scratch_dev + plane_bytes * 2u;

    void* h_args[] = {
        &sy_p, &suv_p, &src_pitch, &tmp_r, &tmp_g, &tmp_b,
        &src_w, &src_h, &crop_x, &crop_y, &crop_w, &crop_h,
        &dst_w, &in_mat, &in_rng, &flt
    };
    unsigned int hgx = ((unsigned int)dst_w + bx - 1u) / bx;
    unsigned int hgy = ((unsigned int)crop_h + by - 1u) / by;
    if (g_gpu.cuLaunchKernel(g_gpu.fn_h_nv12_scale, hgx, hgy, 1u, bx, by, 1u, 0u, g_gpu.stream, h_args, NULL) != CUDA_SUCCESS) {
        return PHX_PAL_ERR_IO;
    }
    void* v_args[] = {
        &tmp_r, &tmp_g, &tmp_b, &dy_p, &duv_p, &dst_pitch,
        &crop_h, &dst_w, &dst_h, &flt, &out_mat, &out_rng,
        &do_aff, &m00, &m01, &m02, &b0, &m10, &m11, &m12, &b1, &m20, &m21, &m22, &b2,
        &do_clp, &cmin, &cmax, &do_gam, &gexp
    };
    unsigned int gw = ((unsigned int)((dst_w + 1) / 2) + bx - 1u) / bx;
    unsigned int gh = ((unsigned int)((dst_h + 1) / 2) + by - 1u) / by;
    CUresult r = g_gpu.cuLaunchKernel(
        g_gpu.fn_v_scale_nv12, gw, gh, 1u, bx, by, 1u, 0u, g_gpu.stream, v_args, NULL
    );
    return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}

int32_t phx_gpu_packed_rgb_to_nv12(
    uint64_t src_rgb_dev, int32_t src_bpp, int32_t is_bgr,
    int32_t out_matrix, int32_t out_range,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch,
    int32_t width, int32_t height
) {
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return PHX_PAL_ERR_IO;
    CUdeviceptr srgb = (CUdeviceptr)src_rgb_dev;
    CUdeviceptr dy = (CUdeviceptr)dst_y_dev, duv = (CUdeviceptr)dst_uv_dev;
    void* args[] = { &srgb, &src_bpp, &is_bgr, &out_matrix, &out_range, &dy, &duv, &dst_pitch, &width, &height };
    const unsigned int bx = 16u, by = 16u;
    unsigned int gw = ((unsigned int)((width + 1) / 2) + bx - 1u) / bx;
    unsigned int gh = ((unsigned int)((height + 1) / 2) + by - 1u) / by;
    CUresult r = g_gpu.cuLaunchKernel(
        g_gpu.fn_packed_rgb_to_nv12, gw, gh, 1u, bx, by, 1u, 0u, g_gpu.stream, args, NULL
    );
    return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}

int32_t phx_gpu_nv12_pack_pitch(
    uint64_t src_nv12_dev,
    uint64_t dst_y_dev, uint64_t dst_uv_dev, int32_t dst_pitch,
    int32_t width, int32_t height
) {
    if (!g_gpu.initialized && phx_gpu_init(0) != PHX_PAL_OK) return PHX_PAL_ERR_IO;
    CUdeviceptr snv = (CUdeviceptr)src_nv12_dev;
    CUdeviceptr dy = (CUdeviceptr)dst_y_dev, duv = (CUdeviceptr)dst_uv_dev;
    void* args[] = { &snv, &dy, &duv, &dst_pitch, &width, &height };
    const unsigned int bx = 16u, by = 16u;
    unsigned int gw = ((unsigned int)((width + 1) / 2) + bx - 1u) / bx;
    unsigned int gh = ((unsigned int)((height + 1) / 2) + by - 1u) / by;
    CUresult r = g_gpu.cuLaunchKernel(
        g_gpu.fn_nv12_pack_pitch, gw, gh, 1u, bx, by, 1u, 0u, g_gpu.stream, args, NULL
    );
    return (r == CUDA_SUCCESS) ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}
