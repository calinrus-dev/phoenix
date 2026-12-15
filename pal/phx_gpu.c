#define _POSIX_C_SOURCE 200809L

#include "phx_gpu.h"

#include <dlfcn.h>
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

/* -------------------- Minimal Stable CUDA Driver + NVRTC ABI -------------------- */

typedef int            CUresult;
typedef int            CUdevice;
typedef void*          CUcontext;
typedef void*          CUmodule;
typedef void*          CUfunction;
typedef void*          CUstream;
typedef uint64_t       CUdeviceptr;
typedef void*          nvrtcProgram;
typedef int            nvrtcResult;

#define CUDA_SUCCESS 0
#define NVRTC_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT         16
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR     75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR     76

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int*);
typedef CUresult (*fn_cuDeviceGet)(CUdevice*, int);
typedef CUresult (*fn_cuDeviceGetName)(char*, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem)(size_t*, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRelease)(CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr*, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuStreamCreate)(CUstream*, unsigned int);
typedef CUresult (*fn_cuStreamDestroy)(CUstream);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**
);

typedef nvrtcResult (*fn_nvrtcCreateProgram)(
    nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*
);
typedef nvrtcResult (*fn_nvrtcDestroyProgram)(nvrtcProgram*);
typedef nvrtcResult (*fn_nvrtcCompileProgram)(nvrtcProgram, int, const char* const*);
typedef nvrtcResult (*fn_nvrtcGetPTXSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*fn_nvrtcGetPTX)(nvrtcProgram, char*);
typedef nvrtcResult (*fn_nvrtcGetProgramLogSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*fn_nvrtcGetProgramLog)(nvrtcProgram, char*);

/* -------------------- Embedded Fused CUDA Kernel Source -------------------- */

static const char PHX_CUDA_KERNELS_SRC[] =
"extern \"C\" {\n"
"\n"
"struct GpuColorCoeffs {\n"
"    float y_off, y_scale, r_v, g_u, g_v, b_u;\n"
"    float y_r, y_g, y_b, u_r, u_g, u_b, v_r, v_g, v_b;\n"
"};\n"
"\n"
"__device__ __forceinline__ GpuColorCoeffs make_coeffs(int matrix, int range) {\n"
"    float kr = 0.2126f, kb = 0.0722f;\n"
"    if (matrix == 1) { kr = 0.299f; kb = 0.114f; }\n"
"    else if (matrix == 3) { kr = 0.2627f; kb = 0.0593f; }\n"
"    float kg = 1.0f - kr - kb;\n"
"    float y_off = (range == 0) ? 16.0f : 0.0f;\n"
"    float y_exc = (range == 0) ? 219.0f : 255.0f;\n"
"    float c_exc = (range == 0) ? 224.0f : 255.0f;\n"
"    float ys = 255.0f / y_exc;\n"
"    float cs = 255.0f / c_exc;\n"
"    GpuColorCoeffs c;\n"
"    c.y_off = y_off;\n"
"    c.y_scale = ys;\n"
"    c.r_v = cs * 2.0f * (1.0f - kr);\n"
"    c.g_u = -cs * 2.0f * kb * (1.0f - kb) / kg;\n"
"    c.g_v = -cs * 2.0f * kr * (1.0f - kr) / kg;\n"
"    c.b_u = cs * 2.0f * (1.0f - kb);\n"
"    float y_inv = y_exc / 255.0f;\n"
"    float c_inv = c_exc / 255.0f;\n"
"    c.y_r = y_inv * kr; c.y_g = y_inv * kg; c.y_b = y_inv * kb;\n"
"    float u_sc = c_inv / (2.0f * (1.0f - kb));\n"
"    float v_sc = c_inv / (2.0f * (1.0f - kr));\n"
"    c.u_r = -kr * u_sc; c.u_g = -kg * u_sc; c.u_b = (1.0f - kb) * u_sc;\n"
"    c.v_r = (1.0f - kr) * v_sc; c.v_g = -kg * v_sc; c.v_b = -kb * v_sc;\n"
"    return c;\n"
"}\n"
"\n"
"__device__ __forceinline__ float clampf(float x, float lo, float hi) {\n"
"    return x < lo ? lo : (x > hi ? hi : x);\n"
"}\n"
"\n"
"__device__ __forceinline__ unsigned char to_u8(float x) {\n"
"    float c = clampf(x + 0.5f, 0.0f, 255.0f);\n"
"    return (unsigned char)((int)c);\n"
"}\n"
"\n"
"/* Loads cropped YUV420p sample with MPEG-2 Left bilinear chroma siting into [0,1] RGB. */\n"
"__device__ __forceinline__ void load_yuv420_rgb01(\n"
"    const unsigned char* __restrict__ y_p, int y_s,\n"
"    const unsigned char* __restrict__ u_p, int u_s,\n"
"    const unsigned char* __restrict__ v_p, int v_s,\n"
"    int sx, int sy, int src_w, int src_h, const GpuColorCoeffs& c,\n"
"    float& r, float& g, float& b\n"
") {\n"
"    int cx = sx >> 1;\n"
"    int cw = (src_w + 1) >> 1;\n"
"    int ch = (src_h + 1) >> 1;\n"
"    int cy0 = sy >> 1;\n"
"    int nbr_cy = ((sy & 1) == 0) ? (cy0 > 0 ? cy0 - 1 : 0) : (cy0 + 1 < ch ? cy0 + 1 : ch - 1);\n"
"    int cx1 = (cx + 1 < cw) ? (cx + 1) : (cw - 1);\n"
"    float u00 = (float)u_p[cy0 * u_s + cx];\n"
"    float v00 = (float)v_p[cy0 * v_s + cx];\n"
"    float u_h0 = (sx & 1) ? 0.5f * (u00 + (float)u_p[cy0 * u_s + cx1]) : u00;\n"
"    float v_h0 = (sx & 1) ? 0.5f * (v00 + (float)v_p[cy0 * v_s + cx1]) : v00;\n"
"    float u10 = (float)u_p[nbr_cy * u_s + cx];\n"
"    float v10 = (float)v_p[nbr_cy * v_s + cx];\n"
"    float u_h1 = (sx & 1) ? 0.5f * (u10 + (float)u_p[nbr_cy * u_s + cx1]) : u10;\n"
"    float v_h1 = (sx & 1) ? 0.5f * (v10 + (float)v_p[nbr_cy * v_s + cx1]) : v10;\n"
"    float u = 0.75f * u_h0 + 0.25f * u_h1;\n"
"    float v = 0.75f * v_h0 + 0.25f * v_h1;\n"
"    float yy = ((float)y_p[sy * y_s + sx] - c.y_off) * c.y_scale;\n"
"    float uu = u - 128.0f;\n"
"    float vv = v - 128.0f;\n"
"    const float inv255 = 1.0f / 255.0f;\n"
"    r = clampf((yy + c.r_v * vv) * inv255, 0.0f, 1.0f);\n"
"    g = clampf((yy + c.g_u * uu + c.g_v * vv) * inv255, 0.0f, 1.0f);\n"
"    b = clampf((yy + c.b_u * uu) * inv255, 0.0f, 1.0f);\n"
"}\n"
"\n"
"__device__ __forceinline__ void apply_post(\n"
"    float& r, float& g, float& b,\n"
"    int do_affine, float m00, float m01, float m02, float b0,\n"
"    float m10, float m11, float m12, float b1,\n"
"    float m20, float m21, float m22, float b2,\n"
"    int do_clamp, float cmin, float cmax,\n"
"    int do_gamma, float gamma_exp\n"
") {\n"
"    if (do_affine) {\n"
"        float nr = fmaf(r, m00, fmaf(g, m01, fmaf(b, m02, b0)));\n"
"        float ng = fmaf(r, m10, fmaf(g, m11, fmaf(b, m12, b1)));\n"
"        float nb = fmaf(r, m20, fmaf(g, m21, fmaf(b, m22, b2)));\n"
"        r = nr; g = ng; b = nb;\n"
"    }\n"
"    if (do_clamp) {\n"
"        r = clampf(r, cmin, cmax);\n"
"        g = clampf(g, cmin, cmax);\n"
"        b = clampf(b, cmin, cmax);\n"
"    }\n"
"    if (do_gamma) {\n"
"        r = clampf(r, 0.0f, 1.0f);\n"
"        g = clampf(g, 0.0f, 1.0f);\n"
"        b = clampf(b, 0.0f, 1.0f);\n"
"        r = (r > 0.0f) ? __powf(r, gamma_exp) : 0.0f;\n"
"        g = (g > 0.0f) ? __powf(g, gamma_exp) : 0.0f;\n"
"        b = (b > 0.0f) ? __powf(b, gamma_exp) : 0.0f;\n"
"    }\n"
"    r = clampf(r, 0.0f, 1.0f);\n"
"    g = clampf(g, 0.0f, 1.0f);\n"
"    b = clampf(b, 0.0f, 1.0f);\n"
"}\n"
"\n"
"__device__ __forceinline__ float lanczos3_w(float x) {\n"
"    float ax = fabsf(x);\n"
"    if (ax < 1e-6f) return 1.0f;\n"
"    if (ax >= 3.0f) return 0.0f;\n"
"    const float pi = 3.14159265358979323846f;\n"
"    float px = pi * ax;\n"
"    float px3 = px * (1.0f / 3.0f);\n"
"    return (sinf(px) * sinf(px3)) / (px * px3);\n"
"}\n"
"\n"
"__global__ void phx_k_fused_noscale_rgb(\n"
"    const unsigned char* __restrict__ y_p, int y_s,\n"
"    const unsigned char* __restrict__ u_p, int u_s,\n"
"    const unsigned char* __restrict__ v_p, int v_s,\n"
"    unsigned char* __restrict__ dst_p, int dst_s,\n"
"    int src_w, int src_h, int crop_x, int crop_y, int dst_w, int dst_h,\n"
"    int in_matrix, int in_range, int out_bpp,\n"
"    int do_affine, float m00, float m01, float m02, float b0,\n"
"    float m10, float m11, float m12, float b1,\n"
"    float m20, float m21, float m22, float b2,\n"
"    int do_clamp, float cmin, float cmax,\n"
"    int do_gamma, float gamma_exp\n"
") {\n"
"    int dx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int dy = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    if (dx >= dst_w || dy >= dst_h) return;\n"
"    GpuColorCoeffs c = make_coeffs(in_matrix, in_range);\n"
"    float r, g, b;\n"
"    load_yuv420_rgb01(y_p, y_s, u_p, u_s, v_p, v_s, crop_x + dx, crop_y + dy, src_w, src_h, c, r, g, b);\n"
"    apply_post(r, g, b, do_affine, m00, m01, m02, b0, m10, m11, m12, b1, m20, m21, m22, b2,\n"
"               do_clamp, cmin, cmax, do_gamma, gamma_exp);\n"
"    int off = dy * dst_s + dx * out_bpp;\n"
"    dst_p[off]     = to_u8(r * 255.0f);\n"
"    dst_p[off + 1] = to_u8(g * 255.0f);\n"
"    dst_p[off + 2] = to_u8(b * 255.0f);\n"
"    if (out_bpp == 4) dst_p[off + 3] = 255;\n"
"}\n"
"\n"
"__global__ void phx_k_fused_noscale_yuv420(\n"
"    const unsigned char* __restrict__ y_p, int y_s,\n"
"    const unsigned char* __restrict__ u_p, int u_s,\n"
"    const unsigned char* __restrict__ v_p, int v_s,\n"
"    unsigned char* __restrict__ dy_p, int dy_s,\n"
"    unsigned char* __restrict__ du_p, int du_s,\n"
"    unsigned char* __restrict__ dv_p, int dv_s,\n"
"    int src_w, int src_h, int crop_x, int crop_y, int dst_w, int dst_h,\n"
"    int in_matrix, int in_range, int out_matrix, int out_range,\n"
"    int do_affine, float m00, float m01, float m02, float b0,\n"
"    float m10, float m11, float m12, float b1,\n"
"    float m20, float m21, float m22, float b2,\n"
"    int do_clamp, float cmin, float cmax,\n"
"    int do_gamma, float gamma_exp\n"
") {\n"
"    int bx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int by = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    int dx0 = bx * 2, dy0 = by * 2;\n"
"    if (dx0 >= dst_w || dy0 >= dst_h) return;\n"
"    GpuColorCoeffs ci = make_coeffs(in_matrix, in_range);\n"
"    GpuColorCoeffs co = make_coeffs(out_matrix, out_range);\n"
"    float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;\n"
"    float cnt = 0.0f;\n"
"    for (int oy = 0; oy < 2; ++oy) {\n"
"        int dy = dy0 + oy;\n"
"        if (dy >= dst_h) continue;\n"
"        for (int ox = 0; ox < 2; ++ox) {\n"
"            int dx = dx0 + ox;\n"
"            if (dx >= dst_w) continue;\n"
"            float r, g, b;\n"
"            load_yuv420_rgb01(y_p, y_s, u_p, u_s, v_p, v_s, crop_x + dx, crop_y + dy, src_w, src_h, ci, r, g, b);\n"
"            apply_post(r, g, b, do_affine, m00, m01, m02, b0, m10, m11, m12, b1, m20, m21, m22, b2,\n"
"                       do_clamp, cmin, cmax, do_gamma, gamma_exp);\n"
"            float r255 = r * 255.0f, g255 = g * 255.0f, b255 = b * 255.0f;\n"
"            float yv = co.y_r * r255 + co.y_g * g255 + co.y_b * b255 + co.y_off;\n"
"            dy_p[dy * dy_s + dx] = to_u8(yv);\n"
"            sum_r += r255; sum_g += g255; sum_b += b255; cnt += 1.0f;\n"
"        }\n"
"    }\n"
"    float inv = 1.0f / cnt;\n"
"    float ar = sum_r * inv, ag = sum_g * inv, ab = sum_b * inv;\n"
"    du_p[by * du_s + bx] = to_u8(co.u_r * ar + co.u_g * ag + co.u_b * ab + 128.0f);\n"
"    dv_p[by * dv_s + bx] = to_u8(co.v_r * ar + co.v_g * ag + co.v_b * ab + 128.0f);\n"
"}\n"
"\n"
"__global__ void phx_k_h_yuv_scale(\n"
"    const unsigned char* __restrict__ y_p, int y_s,\n"
"    const unsigned char* __restrict__ u_p, int u_s,\n"
"    const unsigned char* __restrict__ v_p, int v_s,\n"
"    float* __restrict__ tmp_r, float* __restrict__ tmp_g, float* __restrict__ tmp_b,\n"
"    int src_w, int src_h, int crop_x, int crop_y, int crop_w, int crop_h,\n"
"    int dst_w, int in_matrix, int in_range, int filter_kind\n"
") {\n"
"    int dx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int sy_rel = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    if (dx >= dst_w || sy_rel >= crop_h) return;\n"
"    GpuColorCoeffs c = make_coeffs(in_matrix, in_range);\n"
"    float scale = (float)crop_w / (float)dst_w;\n"
"    float inv_s = (scale > 1.0f) ? (1.0f / scale) : 1.0f;\n"
"    float center = ((float)dx + 0.5f) * scale - 0.5f;\n"
"    float base_rad = (filter_kind == 1) ? 3.0f : 1.0f;\n"
"    float support = base_rad * ((scale > 1.0f) ? scale : 1.0f);\n"
"    int left = (int)floorf(center - support);\n"
"    int right = (int)ceilf(center + support);\n"
"    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, wsum = 0.0f;\n"
"    int sy = crop_y + sy_rel;\n"
"    for (int tap = left; tap <= right; ++tap) {\n"
"        float dist = ((float)tap - center) * inv_s;\n"
"        float w = (filter_kind == 1) ? lanczos3_w(dist) : fmaxf(0.0f, 1.0f - fabsf(dist));\n"
"        if (w == 0.0f) continue;\n"
"        int sx_rel = tap < 0 ? 0 : (tap >= crop_w ? crop_w - 1 : tap);\n"
"        float r, g, b;\n"
"        load_yuv420_rgb01(y_p, y_s, u_p, u_s, v_p, v_s, crop_x + sx_rel, sy, src_w, src_h, c, r, g, b);\n"
"        acc_r = fmaf(r, w, acc_r);\n"
"        acc_g = fmaf(g, w, acc_g);\n"
"        acc_b = fmaf(b, w, acc_b);\n"
"        wsum += w;\n"
"    }\n"
"    float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;\n"
"    int idx = sy_rel * dst_w + dx;\n"
"    tmp_r[idx] = acc_r * inv_w;\n"
"    tmp_g[idx] = acc_g * inv_w;\n"
"    tmp_b[idx] = acc_b * inv_w;\n"
"}\n"
"\n"
"__device__ __forceinline__ void v_sample_rgb(\n"
"    const float* __restrict__ tmp_r, const float* __restrict__ tmp_g, const float* __restrict__ tmp_b,\n"
"    int dx, int dy, int dst_w, int crop_h, int dst_h, int filter_kind,\n"
"    float& out_r, float& out_g, float& out_b\n"
") {\n"
"    float scale = (float)crop_h / (float)dst_h;\n"
"    float inv_s = (scale > 1.0f) ? (1.0f / scale) : 1.0f;\n"
"    float center = ((float)dy + 0.5f) * scale - 0.5f;\n"
"    float base_rad = (filter_kind == 1) ? 3.0f : 1.0f;\n"
"    float support = base_rad * ((scale > 1.0f) ? scale : 1.0f);\n"
"    int top = (int)floorf(center - support);\n"
"    int bot = (int)ceilf(center + support);\n"
"    float ar = 0.0f, ag = 0.0f, ab = 0.0f, wsum = 0.0f;\n"
"    for (int tap = top; tap <= bot; ++tap) {\n"
"        float dist = ((float)tap - center) * inv_s;\n"
"        float w = (filter_kind == 1) ? lanczos3_w(dist) : fmaxf(0.0f, 1.0f - fabsf(dist));\n"
"        if (w == 0.0f) continue;\n"
"        int sy = tap < 0 ? 0 : (tap >= crop_h ? crop_h - 1 : tap);\n"
"        int idx = sy * dst_w + dx;\n"
"        ar = fmaf(tmp_r[idx], w, ar);\n"
"        ag = fmaf(tmp_g[idx], w, ag);\n"
"        ab = fmaf(tmp_b[idx], w, ab);\n"
"        wsum += w;\n"
"    }\n"
"    float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;\n"
"    out_r = ar * inv_w;\n"
"    out_g = ag * inv_w;\n"
"    out_b = ab * inv_w;\n"
"}\n"
"\n"
"__global__ void phx_k_v_scale_rgb(\n"
"    const float* __restrict__ tmp_r, const float* __restrict__ tmp_g, const float* __restrict__ tmp_b,\n"
"    unsigned char* __restrict__ dst_p, int dst_s,\n"
"    int crop_h, int dst_w, int dst_h, int filter_kind, int out_bpp,\n"
"    int do_affine, float m00, float m01, float m02, float b0,\n"
"    float m10, float m11, float m12, float b1,\n"
"    float m20, float m21, float m22, float b2,\n"
"    int do_clamp, float cmin, float cmax,\n"
"    int do_gamma, float gamma_exp\n"
") {\n"
"    int dx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int dy = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    if (dx >= dst_w || dy >= dst_h) return;\n"
"    float r, g, b;\n"
"    v_sample_rgb(tmp_r, tmp_g, tmp_b, dx, dy, dst_w, crop_h, dst_h, filter_kind, r, g, b);\n"
"    apply_post(r, g, b, do_affine, m00, m01, m02, b0, m10, m11, m12, b1, m20, m21, m22, b2,\n"
"               do_clamp, cmin, cmax, do_gamma, gamma_exp);\n"
"    int off = dy * dst_s + dx * out_bpp;\n"
"    dst_p[off]     = to_u8(r * 255.0f);\n"
"    dst_p[off + 1] = to_u8(g * 255.0f);\n"
"    dst_p[off + 2] = to_u8(b * 255.0f);\n"
"    if (out_bpp == 4) dst_p[off + 3] = 255;\n"
"}\n"
"\n"
"__global__ void phx_k_v_scale_yuv420(\n"
"    const float* __restrict__ tmp_r, const float* __restrict__ tmp_g, const float* __restrict__ tmp_b,\n"
"    unsigned char* __restrict__ dy_p, int dy_s,\n"
"    unsigned char* __restrict__ du_p, int du_s,\n"
"    unsigned char* __restrict__ dv_p, int dv_s,\n"
"    int crop_h, int dst_w, int dst_h, int filter_kind, int out_matrix, int out_range,\n"
"    int do_affine, float m00, float m01, float m02, float b0,\n"
"    float m10, float m11, float m12, float b1,\n"
"    float m20, float m21, float m22, float b2,\n"
"    int do_clamp, float cmin, float cmax,\n"
"    int do_gamma, float gamma_exp\n"
") {\n"
"    int bx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int by = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    int dx0 = bx * 2, dy0 = by * 2;\n"
"    if (dx0 >= dst_w || dy0 >= dst_h) return;\n"
"    GpuColorCoeffs co = make_coeffs(out_matrix, out_range);\n"
"    float sr = 0.0f, sg = 0.0f, sb = 0.0f, cnt = 0.0f;\n"
"    for (int oy = 0; oy < 2; ++oy) {\n"
"        int dy = dy0 + oy;\n"
"        if (dy >= dst_h) continue;\n"
"        for (int ox = 0; ox < 2; ++ox) {\n"
"            int dx = dx0 + ox;\n"
"            if (dx >= dst_w) continue;\n"
"            float r, g, b;\n"
"            v_sample_rgb(tmp_r, tmp_g, tmp_b, dx, dy, dst_w, crop_h, dst_h, filter_kind, r, g, b);\n"
"            apply_post(r, g, b, do_affine, m00, m01, m02, b0, m10, m11, m12, b1, m20, m21, m22, b2,\n"
"                       do_clamp, cmin, cmax, do_gamma, gamma_exp);\n"
"            float r255 = r * 255.0f, g255 = g * 255.0f, b255 = b * 255.0f;\n"
"            dy_p[dy * dy_s + dx] = to_u8(co.y_r * r255 + co.y_g * g255 + co.y_b * b255 + co.y_off);\n"
"            sr += r255; sg += g255; sb += b255; cnt += 1.0f;\n"
"        }\n"
"    }\n"
"    float inv = 1.0f / cnt;\n"
"    float ar = sr * inv, ag = sg * inv, ab = sb * inv;\n"
"    du_p[by * du_s + bx] = to_u8(co.u_r * ar + co.u_g * ag + co.u_b * ab + 128.0f);\n"
"    dv_p[by * dv_s + bx] = to_u8(co.v_r * ar + co.v_g * ag + co.v_b * ab + 128.0f);\n"
"}\n"
"\n"
"/* -------------------- Zero-Copy NV12 VRAM Kernels (NVDEC <-> CUDA <-> NVENC) -------------------- */\n"
"\n"
"__device__ __forceinline__ void load_nv12_rgb01(\n"
"    const unsigned char* __restrict__ y_p,\n"
"    const unsigned char* __restrict__ uv_p, int pitch,\n"
"    int sx, int sy, int src_w, int src_h, const GpuColorCoeffs& c,\n"
"    float& r, float& g, float& b\n"
") {\n"
"    int cx = sx >> 1;\n"
"    int cw = (src_w + 1) >> 1;\n"
"    int ch = (src_h + 1) >> 1;\n"
"    int cy0 = sy >> 1;\n"
"    int nbr_cy = ((sy & 1) == 0) ? (cy0 > 0 ? cy0 - 1 : 0) : (cy0 + 1 < ch ? cy0 + 1 : ch - 1);\n"
"    int cx1 = (cx + 1 < cw) ? (cx + 1) : (cw - 1);\n"
"    int o00 = cy0 * pitch + cx * 2;\n"
"    int o01 = cy0 * pitch + cx1 * 2;\n"
"    int o10 = nbr_cy * pitch + cx * 2;\n"
"    int o11 = nbr_cy * pitch + cx1 * 2;\n"
"    float u_h0 = (sx & 1) ? 0.5f * ((float)uv_p[o00] + (float)uv_p[o01]) : (float)uv_p[o00];\n"
"    float v_h0 = (sx & 1) ? 0.5f * ((float)uv_p[o00 + 1] + (float)uv_p[o01 + 1]) : (float)uv_p[o00 + 1];\n"
"    float u_h1 = (sx & 1) ? 0.5f * ((float)uv_p[o10] + (float)uv_p[o11]) : (float)uv_p[o10];\n"
"    float v_h1 = (sx & 1) ? 0.5f * ((float)uv_p[o10 + 1] + (float)uv_p[o11 + 1]) : (float)uv_p[o10 + 1];\n"
"    float u = 0.75f * u_h0 + 0.25f * u_h1;\n"
"    float v = 0.75f * v_h0 + 0.25f * v_h1;\n"
"    float yy = ((float)y_p[sy * pitch + sx] - c.y_off) * c.y_scale;\n"
"    float uu = u - 128.0f;\n"
"    float vv = v - 128.0f;\n"
"    const float inv255 = 1.0f / 255.0f;\n"
"    r = clampf((yy + c.r_v * vv) * inv255, 0.0f, 1.0f);\n"
"    g = clampf((yy + c.g_u * uu + c.g_v * vv) * inv255, 0.0f, 1.0f);\n"
"    b = clampf((yy + c.b_u * uu) * inv255, 0.0f, 1.0f);\n"
"}\n"
"\n"
"__global__ void phx_k_yuv420_to_nv12(\n"
"    const unsigned char* __restrict__ sy_p, int sy_s,\n"
"    const unsigned char* __restrict__ su_p, int su_s,\n"
"    const unsigned char* __restrict__ sv_p, int sv_s,\n"
"    unsigned char* __restrict__ dy_p,\n"
"    unsigned char* __restrict__ duv_p, int dpitch,\n"
"    int w, int h\n"
") {\n"
"    int bx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int by = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    int x0 = bx * 2, y0 = by * 2;\n"
"    if (x0 >= w || y0 >= h) return;\n"
"    for (int oy = 0; oy < 2; ++oy) {\n"
"        int y = y0 + oy;\n"
"        if (y >= h) continue;\n"
"        for (int ox = 0; ox < 2; ++ox) {\n"
"            int x = x0 + ox;\n"
"            if (x < w) dy_p[y * dpitch + x] = sy_p[y * sy_s + x];\n"
"        }\n"
"    }\n"
"    duv_p[by * dpitch + bx * 2]     = su_p[by * su_s + bx];\n"
"    duv_p[by * dpitch + bx * 2 + 1] = sv_p[by * sv_s + bx];\n"
"}\n"
"\n"
"__global__ void phx_k_nv12_fused_noscale_nv12(\n"
"    const unsigned char* __restrict__ sy_p,\n"
"    const unsigned char* __restrict__ suv_p, int spitch,\n"
"    unsigned char* __restrict__ dy_p,\n"
"    unsigned char* __restrict__ duv_p, int dpitch,\n"
"    int src_w, int src_h, int crop_x, int crop_y, int dst_w, int dst_h,\n"
"    int in_matrix, int in_range, int out_matrix, int out_range,\n"
"    int do_affine, float m00, float m01, float m02, float b0,\n"
"    float m10, float m11, float m12, float b1,\n"
"    float m20, float m21, float m22, float b2,\n"
"    int do_clamp, float cmin, float cmax,\n"
"    int do_gamma, float gamma_exp\n"
") {\n"
"    int bx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int by = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    int dx0 = bx * 2, dy0 = by * 2;\n"
"    if (dx0 >= dst_w || dy0 >= dst_h) return;\n"
"    if (!do_affine && !do_clamp && !do_gamma && in_matrix == out_matrix && in_range == out_range) {\n"
"        for (int oy = 0; oy < 2; ++oy) {\n"
"            int dy = dy0 + oy;\n"
"            if (dy >= dst_h) continue;\n"
"            for (int ox = 0; ox < 2; ++ox) {\n"
"                int dx = dx0 + ox;\n"
"                if (dx < dst_w) dy_p[dy * dpitch + dx] = sy_p[(crop_y + dy) * spitch + (crop_x + dx)];\n"
"            }\n"
"        }\n"
"        int scx = (crop_x >> 1) + bx, scy = (crop_y >> 1) + by;\n"
"        duv_p[by * dpitch + bx * 2]     = suv_p[scy * spitch + scx * 2];\n"
"        duv_p[by * dpitch + bx * 2 + 1] = suv_p[scy * spitch + scx * 2 + 1];\n"
"        return;\n"
"    }\n"
"    GpuColorCoeffs ci = make_coeffs(in_matrix, in_range);\n"
"    GpuColorCoeffs co = make_coeffs(out_matrix, out_range);\n"
"    float sr = 0.0f, sg = 0.0f, sb = 0.0f, cnt = 0.0f;\n"
"    for (int oy = 0; oy < 2; ++oy) {\n"
"        int dy = dy0 + oy;\n"
"        if (dy >= dst_h) continue;\n"
"        for (int ox = 0; ox < 2; ++ox) {\n"
"            int dx = dx0 + ox;\n"
"            if (dx >= dst_w) continue;\n"
"            float r, g, b;\n"
"            load_nv12_rgb01(sy_p, suv_p, spitch, crop_x + dx, crop_y + dy, src_w, src_h, ci, r, g, b);\n"
"            apply_post(r, g, b, do_affine, m00, m01, m02, b0, m10, m11, m12, b1, m20, m21, m22, b2,\n"
"                       do_clamp, cmin, cmax, do_gamma, gamma_exp);\n"
"            float r255 = r * 255.0f, g255 = g * 255.0f, b255 = b * 255.0f;\n"
"            dy_p[dy * dpitch + dx] = to_u8(co.y_r * r255 + co.y_g * g255 + co.y_b * b255 + co.y_off);\n"
"            sr += r255; sg += g255; sb += b255; cnt += 1.0f;\n"
"        }\n"
"    }\n"
"    float inv = 1.0f / cnt;\n"
"    float ar = sr * inv, ag = sg * inv, ab = sb * inv;\n"
"    duv_p[by * dpitch + bx * 2]     = to_u8(co.u_r * ar + co.u_g * ag + co.u_b * ab + 128.0f);\n"
"    duv_p[by * dpitch + bx * 2 + 1] = to_u8(co.v_r * ar + co.v_g * ag + co.v_b * ab + 128.0f);\n"
"}\n"
"\n"
"__global__ void phx_k_h_nv12_scale(\n"
"    const unsigned char* __restrict__ sy_p,\n"
"    const unsigned char* __restrict__ suv_p, int spitch,\n"
"    float* __restrict__ tmp_r, float* __restrict__ tmp_g, float* __restrict__ tmp_b,\n"
"    int src_w, int src_h, int crop_x, int crop_y, int crop_w, int crop_h,\n"
"    int dst_w, int in_matrix, int in_range, int filter_kind\n"
") {\n"
"    int dx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int sy_rel = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    if (dx >= dst_w || sy_rel >= crop_h) return;\n"
"    GpuColorCoeffs c = make_coeffs(in_matrix, in_range);\n"
"    float scale = (float)crop_w / (float)dst_w;\n"
"    float inv_s = (scale > 1.0f) ? (1.0f / scale) : 1.0f;\n"
"    float center = ((float)dx + 0.5f) * scale - 0.5f;\n"
"    float base_rad = (filter_kind == 1) ? 3.0f : 1.0f;\n"
"    float support = base_rad * ((scale > 1.0f) ? scale : 1.0f);\n"
"    int left = (int)floorf(center - support);\n"
"    int right = (int)ceilf(center + support);\n"
"    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, wsum = 0.0f;\n"
"    int sy = crop_y + sy_rel;\n"
"    for (int tap = left; tap <= right; ++tap) {\n"
"        float dist = ((float)tap - center) * inv_s;\n"
"        float w = (filter_kind == 1) ? lanczos3_w(dist) : fmaxf(0.0f, 1.0f - fabsf(dist));\n"
"        if (w == 0.0f) continue;\n"
"        int sx_rel = tap < 0 ? 0 : (tap >= crop_w ? crop_w - 1 : tap);\n"
"        float r, g, b;\n"
"        load_nv12_rgb01(sy_p, suv_p, spitch, crop_x + sx_rel, sy, src_w, src_h, c, r, g, b);\n"
"        acc_r = fmaf(r, w, acc_r); acc_g = fmaf(g, w, acc_g); acc_b = fmaf(b, w, acc_b);\n"
"        wsum += w;\n"
"    }\n"
"    float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;\n"
"    int idx = sy_rel * dst_w + dx;\n"
"    tmp_r[idx] = acc_r * inv_w; tmp_g[idx] = acc_g * inv_w; tmp_b[idx] = acc_b * inv_w;\n"
"}\n"
"\n"
"__global__ void phx_k_v_scale_nv12(\n"
"    const float* __restrict__ tmp_r, const float* __restrict__ tmp_g, const float* __restrict__ tmp_b,\n"
"    unsigned char* __restrict__ dy_p,\n"
"    unsigned char* __restrict__ duv_p, int dpitch,\n"
"    int crop_h, int dst_w, int dst_h, int filter_kind, int out_matrix, int out_range,\n"
"    int do_affine, float m00, float m01, float m02, float b0,\n"
"    float m10, float m11, float m12, float b1,\n"
"    float m20, float m21, float m22, float b2,\n"
"    int do_clamp, float cmin, float cmax,\n"
"    int do_gamma, float gamma_exp\n"
") {\n"
"    int bx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int by = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    int dx0 = bx * 2, dy0 = by * 2;\n"
"    if (dx0 >= dst_w || dy0 >= dst_h) return;\n"
"    GpuColorCoeffs co = make_coeffs(out_matrix, out_range);\n"
"    float sr = 0.0f, sg = 0.0f, sb = 0.0f, cnt = 0.0f;\n"
"    for (int oy = 0; oy < 2; ++oy) {\n"
"        int dy = dy0 + oy;\n"
"        if (dy >= dst_h) continue;\n"
"        for (int ox = 0; ox < 2; ++ox) {\n"
"            int dx = dx0 + ox;\n"
"            if (dx >= dst_w) continue;\n"
"            float r, g, b;\n"
"            v_sample_rgb(tmp_r, tmp_g, tmp_b, dx, dy, dst_w, crop_h, dst_h, filter_kind, r, g, b);\n"
"            apply_post(r, g, b, do_affine, m00, m01, m02, b0, m10, m11, m12, b1, m20, m21, m22, b2,\n"
"                       do_clamp, cmin, cmax, do_gamma, gamma_exp);\n"
"            float r255 = r * 255.0f, g255 = g * 255.0f, b255 = b * 255.0f;\n"
"            dy_p[dy * dpitch + dx] = to_u8(co.y_r * r255 + co.y_g * g255 + co.y_b * b255 + co.y_off);\n"
"            sr += r255; sg += g255; sb += b255; cnt += 1.0f;\n"
"        }\n"
"    }\n"
"    float inv = 1.0f / cnt;\n"
"    float ar = sr * inv, ag = sg * inv, ab = sb * inv;\n"
"    duv_p[by * dpitch + bx * 2]     = to_u8(co.u_r * ar + co.u_g * ag + co.u_b * ab + 128.0f);\n"
"    duv_p[by * dpitch + bx * 2 + 1] = to_u8(co.v_r * ar + co.v_g * ag + co.v_b * ab + 128.0f);\n"
"}\n"
"\n"
"__global__ void phx_k_packed_rgb_to_nv12(\n"
"    const unsigned char* __restrict__ src_rgb,\n"
"    int bpp, int is_bgr, int out_matrix, int out_range,\n"
"    unsigned char* __restrict__ dy_p,\n"
"    unsigned char* __restrict__ duv_p,\n"
"    int dpitch, int width, int height\n"
") {\n"
"    int bx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int by = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    int dx0 = bx * 2, dy0 = by * 2;\n"
"    if (dx0 >= width || dy0 >= height) return;\n"
"    GpuColorCoeffs co = make_coeffs(out_matrix, out_range);\n"
"    float sr = 0.0f, sg = 0.0f, sb = 0.0f, cnt = 0.0f;\n"
"    for (int oy = 0; oy < 2; ++oy) {\n"
"        int y = dy0 + oy;\n"
"        if (y >= height) continue;\n"
"        for (int ox = 0; ox < 2; ++ox) {\n"
"            int x = dx0 + ox;\n"
"            if (x >= width) continue;\n"
"            int off = (y * width + x) * bpp;\n"
"            float c0 = (float)src_rgb[off];\n"
"            float c1 = (float)src_rgb[off + 1];\n"
"            float c2 = (float)src_rgb[off + 2];\n"
"            float r = is_bgr ? c2 : c0;\n"
"            float g = c1;\n"
"            float b = is_bgr ? c0 : c2;\n"
"            dy_p[y * dpitch + x] = to_u8(co.y_r * r + co.y_g * g + co.y_b * b + co.y_off);\n"
"            sr += r; sg += g; sb += b; cnt += 1.0f;\n"
"        }\n"
"    }\n"
"    float inv = 1.0f / cnt;\n"
"    float ar = sr * inv, ag = sg * inv, ab = sb * inv;\n"
"    duv_p[by * dpitch + bx * 2]     = to_u8(co.u_r * ar + co.u_g * ag + co.u_b * ab + 128.0f);\n"
"    duv_p[by * dpitch + bx * 2 + 1] = to_u8(co.v_r * ar + co.v_g * ag + co.v_b * ab + 128.0f);\n"
"}\n"
"\n"
"__global__ void phx_k_nv12_pack_pitch(\n"
"    const unsigned char* __restrict__ src_nv12,\n"
"    unsigned char* __restrict__ dy_p,\n"
"    unsigned char* __restrict__ duv_p,\n"
"    int dpitch, int width, int height\n"
") {\n"
"    int bx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int by = blockIdx.y * blockDim.y + threadIdx.y;\n"
"    int dx0 = bx * 2, dy0 = by * 2;\n"
"    if (dx0 >= width || dy0 >= height) return;\n"
"    const unsigned char* src_uv = src_nv12 + width * height;\n"
"    for (int oy = 0; oy < 2; ++oy) {\n"
"        int y = dy0 + oy;\n"
"        if (y >= height) continue;\n"
"        for (int ox = 0; ox < 2; ++ox) {\n"
"            int x = dx0 + ox;\n"
"            if (x < width) dy_p[y * dpitch + x] = src_nv12[y * width + x];\n"
"        }\n"
"    }\n"
"    duv_p[by * dpitch + bx * 2]     = src_uv[by * width + bx * 2];\n"
"    duv_p[by * dpitch + bx * 2 + 1] = src_uv[by * width + bx * 2 + 1];\n"
"}\n"
"\n"
"} // extern C\n";

/* -------------------- Global Runtime State -------------------- */

typedef struct {
    int        loaded;
    int        initialized;
    void*      lib_cuda;
    void*      lib_nvrtc;
    CUdevice   dev;
    CUcontext  ctx;
    CUstream   stream;
    CUmodule   mod;
    CUfunction fn_noscale_rgb;
    CUfunction fn_noscale_yuv420;
    CUfunction fn_h_yuv_scale;
    CUfunction fn_v_scale_rgb;
    CUfunction fn_v_scale_yuv420;
    CUfunction fn_yuv420_to_nv12;
    CUfunction fn_nv12_noscale;
    CUfunction fn_h_nv12_scale;
    CUfunction fn_v_scale_nv12;
    CUfunction fn_packed_rgb_to_nv12;
    CUfunction fn_nv12_pack_pitch;
    CUdeviceptr scratch_dev;
    uint64_t    scratch_cap;
    PhxGpuInfo  info;
    char        last_err[512];

    fn_cuInit                    cuInit;
    fn_cuDeviceGetCount          cuDeviceGetCount;
    fn_cuDeviceGet               cuDeviceGet;
    fn_cuDeviceGetName           cuDeviceGetName;
    fn_cuDeviceTotalMem          cuDeviceTotalMem;
    fn_cuDeviceGetAttribute      cuDeviceGetAttribute;
    fn_cuDevicePrimaryCtxRetain  cuDevicePrimaryCtxRetain;
    fn_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease;
    fn_cuCtxSetCurrent           cuCtxSetCurrent;
    fn_cuMemAlloc                cuMemAlloc;
    fn_cuMemFree                 cuMemFree;
    fn_cuMemcpyHtoDAsync         cuMemcpyHtoDAsync;
    fn_cuMemcpyDtoHAsync         cuMemcpyDtoHAsync;
    fn_cuStreamCreate            cuStreamCreate;
    fn_cuStreamDestroy           cuStreamDestroy;
    fn_cuStreamSynchronize       cuStreamSynchronize;
    fn_cuModuleLoadData          cuModuleLoadData;
    fn_cuModuleUnload            cuModuleUnload;
    fn_cuModuleGetFunction       cuModuleGetFunction;
    fn_cuLaunchKernel            cuLaunchKernel;

    fn_nvrtcCreateProgram        nvrtcCreateProgram;
    fn_nvrtcDestroyProgram       nvrtcDestroyProgram;
    fn_nvrtcCompileProgram       nvrtcCompileProgram;
    fn_nvrtcGetPTXSize           nvrtcGetPTXSize;
    fn_nvrtcGetPTX               nvrtcGetPTX;
    fn_nvrtcGetProgramLogSize    nvrtcGetProgramLogSize;
    fn_nvrtcGetProgramLog        nvrtcGetProgramLog;
} PhxGpuState;

static PhxGpuState g_gpu = {0};

static void gpu_set_err(const char* msg) {
    if (!msg) return;
    snprintf(g_gpu.last_err, sizeof(g_gpu.last_err), "%s", msg);
}

const char* phx_gpu_last_error(void) {
    return g_gpu.last_err;
}

static void* load_sym(void* lib, const char* primary, const char* fallback) {
    void* s = dlsym(lib, primary);
    if (!s && fallback) s = dlsym(lib, fallback);
    return s;
}

static int gpu_load_libs(void) {
    if (g_gpu.loaded) return 1;
    g_gpu.lib_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_gpu.lib_cuda) {
        g_gpu.lib_cuda = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!g_gpu.lib_cuda) {
        gpu_set_err("CUDA driver (libcuda.so.1) not available on this host");
        return 0;
    }

    const char* nvrtc_paths[] = {
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/opt/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so",
        NULL
    };
    for (int i = 0; nvrtc_paths[i] != NULL; ++i) {
        g_gpu.lib_nvrtc = dlopen(nvrtc_paths[i], RTLD_LAZY | RTLD_LOCAL);
        if (g_gpu.lib_nvrtc) break;
    }
    if (!g_gpu.lib_nvrtc) {
        gpu_set_err("NVRTC runtime compiler (libnvrtc.so) not found");
        dlclose(g_gpu.lib_cuda);
        g_gpu.lib_cuda = NULL;
        return 0;
    }

    g_gpu.cuInit = (fn_cuInit)load_sym(g_gpu.lib_cuda, "cuInit", NULL);
    g_gpu.cuDeviceGetCount = (fn_cuDeviceGetCount)load_sym(g_gpu.lib_cuda, "cuDeviceGetCount", NULL);
    g_gpu.cuDeviceGet = (fn_cuDeviceGet)load_sym(g_gpu.lib_cuda, "cuDeviceGet", NULL);
    g_gpu.cuDeviceGetName = (fn_cuDeviceGetName)load_sym(g_gpu.lib_cuda, "cuDeviceGetName", NULL);
    g_gpu.cuDeviceTotalMem = (fn_cuDeviceTotalMem)load_sym(g_gpu.lib_cuda, "cuDeviceTotalMem_v2", "cuDeviceTotalMem");
    g_gpu.cuDeviceGetAttribute = (fn_cuDeviceGetAttribute)load_sym(g_gpu.lib_cuda, "cuDeviceGetAttribute", NULL);
    g_gpu.cuDevicePrimaryCtxRetain = (fn_cuDevicePrimaryCtxRetain)load_sym(g_gpu.lib_cuda, "cuDevicePrimaryCtxRetain", NULL);
    g_gpu.cuDevicePrimaryCtxRelease = (fn_cuDevicePrimaryCtxRelease)load_sym(g_gpu.lib_cuda, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease");
    g_gpu.cuCtxSetCurrent = (fn_cuCtxSetCurrent)load_sym(g_gpu.lib_cuda, "cuCtxSetCurrent", NULL);
    g_gpu.cuMemAlloc = (fn_cuMemAlloc)load_sym(g_gpu.lib_cuda, "cuMemAlloc_v2", "cuMemAlloc");
    g_gpu.cuMemFree = (fn_cuMemFree)load_sym(g_gpu.lib_cuda, "cuMemFree_v2", "cuMemFree");
    g_gpu.cuMemcpyHtoDAsync = (fn_cuMemcpyHtoDAsync)load_sym(g_gpu.lib_cuda, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
    g_gpu.cuMemcpyDtoHAsync = (fn_cuMemcpyDtoHAsync)load_sym(g_gpu.lib_cuda, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
    g_gpu.cuStreamCreate = (fn_cuStreamCreate)load_sym(g_gpu.lib_cuda, "cuStreamCreate", NULL);
    g_gpu.cuStreamDestroy = (fn_cuStreamDestroy)load_sym(g_gpu.lib_cuda, "cuStreamDestroy_v2", "cuStreamDestroy");
    g_gpu.cuStreamSynchronize = (fn_cuStreamSynchronize)load_sym(g_gpu.lib_cuda, "cuStreamSynchronize", NULL);
    g_gpu.cuModuleLoadData = (fn_cuModuleLoadData)load_sym(g_gpu.lib_cuda, "cuModuleLoadData", NULL);
    g_gpu.cuModuleUnload = (fn_cuModuleUnload)load_sym(g_gpu.lib_cuda, "cuModuleUnload", NULL);
    g_gpu.cuModuleGetFunction = (fn_cuModuleGetFunction)load_sym(g_gpu.lib_cuda, "cuModuleGetFunction", NULL);
    g_gpu.cuLaunchKernel = (fn_cuLaunchKernel)load_sym(g_gpu.lib_cuda, "cuLaunchKernel", NULL);

    g_gpu.nvrtcCreateProgram = (fn_nvrtcCreateProgram)load_sym(g_gpu.lib_nvrtc, "nvrtcCreateProgram", NULL);
    g_gpu.nvrtcDestroyProgram = (fn_nvrtcDestroyProgram)load_sym(g_gpu.lib_nvrtc, "nvrtcDestroyProgram", NULL);
    g_gpu.nvrtcCompileProgram = (fn_nvrtcCompileProgram)load_sym(g_gpu.lib_nvrtc, "nvrtcCompileProgram", NULL);
    g_gpu.nvrtcGetPTXSize = (fn_nvrtcGetPTXSize)load_sym(g_gpu.lib_nvrtc, "nvrtcGetPTXSize", NULL);
    g_gpu.nvrtcGetPTX = (fn_nvrtcGetPTX)load_sym(g_gpu.lib_nvrtc, "nvrtcGetPTX", NULL);
    g_gpu.nvrtcGetProgramLogSize = (fn_nvrtcGetProgramLogSize)load_sym(g_gpu.lib_nvrtc, "nvrtcGetProgramLogSize", NULL);
    g_gpu.nvrtcGetProgramLog = (fn_nvrtcGetProgramLog)load_sym(g_gpu.lib_nvrtc, "nvrtcGetProgramLog", NULL);

    if (!g_gpu.cuInit || !g_gpu.cuDeviceGetCount || !g_gpu.cuDeviceGet ||
        !g_gpu.cuDevicePrimaryCtxRetain || !g_gpu.cuCtxSetCurrent ||
        !g_gpu.cuMemAlloc || !g_gpu.cuMemFree || !g_gpu.cuLaunchKernel ||
        !g_gpu.nvrtcCreateProgram || !g_gpu.nvrtcCompileProgram || !g_gpu.nvrtcGetPTX) {
        gpu_set_err("Required CUDA Driver or NVRTC symbols missing");
        dlclose(g_gpu.lib_nvrtc);
        dlclose(g_gpu.lib_cuda);
        g_gpu.lib_nvrtc = NULL;
        g_gpu.lib_cuda = NULL;
        return 0;
    }

    if (g_gpu.cuInit(0) != CUDA_SUCCESS) {
        gpu_set_err("cuInit(0) failed (no CUDA-capable GPU available)");
        return 0;
    }
    g_gpu.loaded = 1;
    return 1;
}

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
