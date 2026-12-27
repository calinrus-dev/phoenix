/* CUDA and NVRTC declarations, backend state and loader. Private to phx_gpu.c, which owns the static state. */
#ifndef PHOENIX_GPU_RUNTIME_H
#define PHOENIX_GPU_RUNTIME_H

#include "phx_gpu.h"

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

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

#endif /* PHOENIX_GPU_RUNTIME_H */
