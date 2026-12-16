/* Phoenix Clean-Room Vulkan 1.1+ Compute SPIR-V 2D/3D Acoustic FDTD IR Baker (MIT OR Apache-2.0).
 * Zero <vulkan/vulkan.h> dependency, 100% runtime dlopen("libvulkan.so.1"), strict C11 -Wall -Wextra -Werror.
 */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "phx_vk_fdtd.h"
#include "phx_vk_fdtd_spv.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float PHX_FDTD_PULSE[18] = {
    0.000123409804f, 0.001930454136f, 0.018315638889f, 0.105399224562f,
    0.367879441171f, 0.778800783071f, 1.000000000000f, 0.778800783071f,
    0.367879441171f, 0.105399224562f, 0.018315638889f, 0.001930454136f,
    0.000123409804f, 0.000004785117f, 0.000000112535f, 0.000000001605f,
    0.000000000014f, 0.000000000000f,
};

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VKF_CALL __stdcall
static void vkf_dlclose(void* lib) { if (lib) FreeLibrary((HMODULE)lib); }
#else
#include <dlfcn.h>
#define VKF_CALL
static void vkf_dlclose(void* lib) { if (lib) dlclose(lib); }
#endif

/* Minimal ABI-exact Vulkan 1.1 handles & structs (zero SDK headers required) */
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t  VkResult;
typedef void*    VkInstance;
typedef void*    VkPhysicalDevice;
typedef void*    VkDevice;
typedef void*    VkQueue;
typedef void*    VkCommandBuffer;
typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;

typedef void (VKF_CALL *PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (VKF_CALL *PFN_vkGetInstanceProcAddr)(VkInstance, const char*);

typedef struct { uint32_t sType; const void* pNext; const char* appName; uint32_t appVer; const char* engName; uint32_t engVer; uint32_t apiVersion; } VkfAppInfo;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; const VkfAppInfo* pApp; uint32_t nLayers; const char* const* ppLayers; uint32_t nExts; const char* const* ppExts; } VkfInstCI;
typedef struct { uint32_t qFlags; uint32_t qCount; uint32_t tsBits; uint32_t minImg[3]; } VkfQFam;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t qFamIdx; uint32_t qCount; const float* pPrio; } VkfDevQCI;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t nQ; const VkfDevQCI* pQ; uint32_t nL; const char* const* ppL; uint32_t nE; const char* const* ppE; const void* pFeat; } VkfDevCI;
typedef struct { uint32_t propFlags; uint32_t heapIdx; } VkfMemType;
typedef struct { VkDeviceSize size; uint32_t flags; } VkfMemHeap;
typedef struct { uint32_t typeCount; VkfMemType types[32]; uint32_t heapCount; VkfMemHeap heaps[16]; } VkfMemProps;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; VkDeviceSize size; uint32_t usage; uint32_t sharing; uint32_t nQ; const uint32_t* pQ; } VkfBufCI;
typedef struct { VkDeviceSize size; VkDeviceSize alignment; uint32_t memTypeBits; } VkfMemReq;
typedef struct { uint32_t sType; const void* pNext; VkDeviceSize allocSize; uint32_t memTypeIdx; } VkfMemAI;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; size_t codeSize; const uint32_t* pCode; } VkfShaderCI;
typedef struct { uint32_t binding; uint32_t descType; uint32_t descCount; uint32_t stageFlags; const void* pImmSamplers; } VkfDSLBind;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t nBinds; const VkfDSLBind* pBinds; } VkfDSLCI;
typedef struct { uint32_t stageFlags; uint32_t offset; uint32_t size; } VkfPCRange;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t nSetLayouts; const VkDescriptorSetLayout* pSetLayouts; uint32_t nPC; const VkfPCRange* pPC; } VkfPLCI;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t stage; VkShaderModule module; const char* pName; const void* pSpec; } VkfStageCI;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; VkfStageCI stage; VkPipelineLayout layout; VkPipeline basePipe; int32_t baseIdx; } VkfCompPipeCI;
typedef struct { uint32_t type; uint32_t descCount; } VkfDPSize;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t maxSets; uint32_t nSizes; const VkfDPSize* pSizes; } VkfDPCI;
typedef struct { uint32_t sType; const void* pNext; VkDescriptorPool pool; uint32_t nSets; const VkDescriptorSetLayout* pLayouts; } VkfDSAI;
typedef struct { VkBuffer buffer; VkDeviceSize offset; VkDeviceSize range; } VkfDBufInfo;
typedef struct { uint32_t sType; const void* pNext; VkDescriptorSet dstSet; uint32_t dstBind; uint32_t dstElem; uint32_t descCount; uint32_t descType; const void* pImg; const VkfDBufInfo* pBuf; const void* pTex; } VkfWriteDS;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t qFamIdx; } VkfCPCI;
typedef struct { uint32_t sType; const void* pNext; VkCommandPool pool; uint32_t level; uint32_t count; } VkfCBAI;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; const void* pInh; } VkfCBBI;
typedef struct { uint32_t sType; const void* pNext; uint32_t srcAccess; uint32_t dstAccess; } VkfMemBarrier;
typedef struct { uint32_t sType; const void* pNext; uint32_t nWait; const void* pWait; const uint32_t* pStage; uint32_t nCB; const VkCommandBuffer* pCB; uint32_t nSig; const void* pSig; } VkfSubmit;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; } VkfFenceCI;
typedef struct { char extensionName[256]; uint32_t specVersion; } VkfExtProps;

typedef struct {
    uint32_t nx, ny, nz, step_idx;
    uint32_t prev_base, curr_base, next_base, src_idx;
    uint32_t dst_idx;
    float    lambda_sq;
    float    src_val;
    uint32_t pad0;
} PhxFdtdPush;

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    VkDeviceSize   size;
    void*          mapped;
} VkfBufObj;

typedef struct {
    void* lib;
    PFN_vkGetInstanceProcAddr get_ipa;
    VkResult (VKF_CALL *CreateInstance)(const VkfInstCI*, const void*, VkInstance*);
    void     (VKF_CALL *DestroyInstance)(VkInstance, const void*);
    VkResult (VKF_CALL *EnumPhys)(VkInstance, uint32_t*, VkPhysicalDevice*);
    VkResult (VKF_CALL *EnumDevExts)(VkPhysicalDevice, const char*, uint32_t*, VkfExtProps*);
    void     (VKF_CALL *GetQProps)(VkPhysicalDevice, uint32_t*, VkfQFam*);
    void     (VKF_CALL *GetMemProps)(VkPhysicalDevice, VkfMemProps*);
    VkResult (VKF_CALL *CreateDevice)(VkPhysicalDevice, const VkfDevCI*, const void*, VkDevice*);
    void     (VKF_CALL *DestroyDevice)(VkDevice, const void*);
    void     (VKF_CALL *GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
    VkResult (VKF_CALL *CreateBuffer)(VkDevice, const VkfBufCI*, const void*, VkBuffer*);
    void     (VKF_CALL *DestroyBuffer)(VkDevice, VkBuffer, const void*);
    void     (VKF_CALL *GetBufMemReq)(VkDevice, VkBuffer, VkfMemReq*);
    VkResult (VKF_CALL *AllocMem)(VkDevice, const VkfMemAI*, const void*, VkDeviceMemory*);
    void     (VKF_CALL *FreeMem)(VkDevice, VkDeviceMemory, const void*);
    VkResult (VKF_CALL *BindBufMem)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult (VKF_CALL *MapMem)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
    void     (VKF_CALL *UnmapMem)(VkDevice, VkDeviceMemory);
    VkResult (VKF_CALL *CreateShader)(VkDevice, const VkfShaderCI*, const void*, VkShaderModule*);
    void     (VKF_CALL *DestroyShader)(VkDevice, VkShaderModule, const void*);
    VkResult (VKF_CALL *CreateDSL)(VkDevice, const VkfDSLCI*, const void*, VkDescriptorSetLayout*);
    void     (VKF_CALL *DestroyDSL)(VkDevice, VkDescriptorSetLayout, const void*);
    VkResult (VKF_CALL *CreatePL)(VkDevice, const VkfPLCI*, const void*, VkPipelineLayout*);
    void     (VKF_CALL *DestroyPL)(VkDevice, VkPipelineLayout, const void*);
    VkResult (VKF_CALL *CreateCompPipe)(VkDevice, uint64_t, uint32_t, const VkfCompPipeCI*, const void*, VkPipeline*);
    void     (VKF_CALL *DestroyPipe)(VkDevice, VkPipeline, const void*);
    VkResult (VKF_CALL *CreateDP)(VkDevice, const VkfDPCI*, const void*, VkDescriptorPool*);
    void     (VKF_CALL *DestroyDP)(VkDevice, VkDescriptorPool, const void*);
    VkResult (VKF_CALL *AllocDS)(VkDevice, const VkfDSAI*, VkDescriptorSet*);
    void     (VKF_CALL *UpdateDS)(VkDevice, uint32_t, const VkfWriteDS*, uint32_t, const void*);
    VkResult (VKF_CALL *CreateCP)(VkDevice, const VkfCPCI*, const void*, VkCommandPool*);
    void     (VKF_CALL *DestroyCP)(VkDevice, VkCommandPool, const void*);
    VkResult (VKF_CALL *AllocCB)(VkDevice, const VkfCBAI*, VkCommandBuffer*);
    VkResult (VKF_CALL *ResetCB)(VkCommandBuffer, VkFlags);
    VkResult (VKF_CALL *BeginCB)(VkCommandBuffer, const VkfCBBI*);
    VkResult (VKF_CALL *EndCB)(VkCommandBuffer);
    void     (VKF_CALL *CmdBindPipe)(VkCommandBuffer, uint32_t, VkPipeline);
    void     (VKF_CALL *CmdBindDS)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
    void     (VKF_CALL *CmdPushConst)(VkCommandBuffer, VkPipelineLayout, uint32_t, uint32_t, uint32_t, const void*);
    void     (VKF_CALL *CmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    void     (VKF_CALL *CmdBarrier)(VkCommandBuffer, uint32_t, uint32_t, VkFlags, uint32_t, const VkfMemBarrier*, uint32_t, const void*, uint32_t, const void*);
    VkResult (VKF_CALL *CreateFence)(VkDevice, const VkfFenceCI*, const void*, VkFence*);
    void     (VKF_CALL *DestroyFence)(VkDevice, VkFence, const void*);
    VkResult (VKF_CALL *WaitFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
    VkResult (VKF_CALL *ResetFences)(VkDevice, uint32_t, const VkFence*);
    VkResult (VKF_CALL *QueueSubmit)(VkQueue, uint32_t, const VkfSubmit*, VkFence);
    VkResult (VKF_CALL *DeviceWaitIdle)(VkDevice);
} VkfApi;

static int vkf_find_mem(const VkfMemProps* mp, uint32_t bits, uint32_t want) {
    for (uint32_t i = 0u; i < mp->typeCount; ++i) {
        if ((bits & (1u << i)) && ((mp->types[i].propFlags & want) == want)) return (int)i;
    }
    return -1;
}

static int vkf_create_buf(const VkfApi* v, VkDevice dev, const VkfMemProps* mp, VkDeviceSize sz, uint32_t mem_flags, VkfBufObj* out) {
    memset(out, 0, sizeof(*out));
    out->size = sz;
    VkfBufCI bci = { 12u, NULL, 0u, sz, 0x00000080u /* STORAGE_BUFFER */, 0u, 0u, NULL };
    if (v->CreateBuffer(dev, &bci, NULL, &out->buf) != 0) return 0;
    VkfMemReq req;
    v->GetBufMemReq(dev, out->buf, &req);
    int idx = vkf_find_mem(mp, req.memTypeBits, mem_flags);
    if (idx < 0) idx = vkf_find_mem(mp, req.memTypeBits, 0x00000006u /* HOST_VISIBLE | HOST_COHERENT */);
    if (idx < 0) { v->DestroyBuffer(dev, out->buf, NULL); out->buf = 0u; return 0; }
    VkfMemAI mai = { 5u, NULL, req.size, (uint32_t)idx };
    if (v->AllocMem(dev, &mai, NULL, &out->mem) != 0) { v->DestroyBuffer(dev, out->buf, NULL); out->buf = 0u; return 0; }
    if (v->BindBufMem(dev, out->buf, out->mem, 0u) != 0) { v->FreeMem(dev, out->mem, NULL); v->DestroyBuffer(dev, out->buf, NULL); return 0; }
    if (mem_flags & 0x00000002u) {
        if (v->MapMem(dev, out->mem, 0u, sz, 0u, &out->mapped) != 0) {
            v->FreeMem(dev, out->mem, NULL); v->DestroyBuffer(dev, out->buf, NULL); return 0;
        }
    }
    return 1;
}

static void vkf_destroy_buf(const VkfApi* v, VkDevice dev, VkfBufObj* b) {
    if (b->mapped) { v->UnmapMem(dev, b->mem); b->mapped = NULL; }
    if (b->buf) { v->DestroyBuffer(dev, b->buf, NULL); b->buf = 0u; }
    if (b->mem) { v->FreeMem(dev, b->mem, NULL); b->mem = 0u; }
}

static void vkf_build_pml(float* sigma, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t pw) {
    const float max_s = 0.35f;
    int is_3d = nz > 1u;
    for (uint32_t z = 0u; z < nz; ++z) {
        for (uint32_t y = 0u; y < ny; ++y) {
            for (uint32_t x = 0u; x < nx; ++x) {
                int d = 0;
                if (pw > 0u) {
                    int ipw = (int)pw;
                    int d0 = ipw - (int)x;
                    int d1 = (int)x - ((int)nx - 1 - ipw);
                    int d2 = ipw - (int)y;
                    int d3 = (int)y - ((int)ny - 1 - ipw);
                    if (d0 > d) d = d0;
                    if (d1 > d) d = d1;
                    if (d2 > d) d = d2;
                    if (d3 > d) d = d3;
                    if (is_3d) {
                        int d4 = ipw - (int)z;
                        int d5 = (int)z - ((int)nz - 1 - ipw);
                        if (d4 > d) d = d4;
                        if (d5 > d) d = d5;
                    }
                }
                float s = 0.0f;
                if (d > 0 && pw > 0u) {
                    float r = (float)d / (float)pw;
                    s = max_s * r * r;
                }
                sigma[(size_t)z * nx * ny + (size_t)y * nx + x] = s;
            }
        }
    }
}

int32_t phx_vk_fdtd_bake(
    const PhxFdtdBakeDesc* desc,
    const uint8_t*         voxel_mat,
    const float*           mat_absorb,
    float*                 out_ir
) {
    if (!desc || !out_ir || desc->nx < 8u || desc->ny < 8u || desc->nz < 1u ||
        desc->sample_rate == 0u || desc->num_steps == 0u || desc->dx_m <= 1e-6f) {
        return -1;
    }
    double c_sound = (desc->speed_of_sound > 1.0f) ? (double)desc->speed_of_sound : 343.0;
    double lam = c_sound / ((double)desc->sample_rate * (double)desc->dx_m);
    double cfl_max = (desc->nz > 1u) ? 0.5773502691896257 : 0.7071067811865475;
    if (lam > cfl_max) {
        return -2; /* CFL stability violation */
    }

    VkfApi v;
    memset(&v, 0, sizeof(v));
#if defined(__APPLE__)
    static const char* const mac_vk_paths[] = {
        "libvulkan.1.dylib",
        "libvulkan.dylib",
        "libMoltenVK.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
    };
    for (size_t i = 0u; i < sizeof(mac_vk_paths) / sizeof(mac_vk_paths[0]) && !v.lib; ++i) {
        v.lib = dlopen(mac_vk_paths[i], RTLD_LAZY | RTLD_LOCAL);
    }
    if (!v.lib) return -3;
    {
        void* sym = dlsym(v.lib, "vkGetInstanceProcAddr");
        memcpy(&v.get_ipa, &sym, sizeof(v.get_ipa));
    }
#elif !defined(_WIN32)
    v.lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!v.lib) v.lib = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    if (!v.lib) return -3;
    {
        void* sym = dlsym(v.lib, "vkGetInstanceProcAddr");
        memcpy(&v.get_ipa, &sym, sizeof(v.get_ipa));
    }
#else
    v.lib = (void*)LoadLibraryA("vulkan-1.dll");
    if (!v.lib) return -3;
    {
        FARPROC sym = GetProcAddress((HMODULE)v.lib, "vkGetInstanceProcAddr");
        memcpy(&v.get_ipa, &sym, sizeof(v.get_ipa));
    }
#endif
    if (!v.get_ipa) { vkf_dlclose(v.lib); return -3; }
    {
        PFN_vkVoidFunction fn_ci = v.get_ipa(NULL, "vkCreateInstance");
        memcpy(&v.CreateInstance, &fn_ci, sizeof(v.CreateInstance));
    }
    if (!v.CreateInstance) { vkf_dlclose(v.lib); return -3; }

    VkfAppInfo app = { 0u, NULL, "PhoenixFDTD", 1u, "Phoenix", 1u, (1u << 22) | (1u << 12) };
    VkInstance inst = NULL;
#if defined(__APPLE__)
    const char* port_inst_exts[1] = { "VK_KHR_portability_enumeration" };
    VkfInstCI ici_port = { 1u, NULL, 0x00000001u /* ENUMERATE_PORTABILITY */, &app, 0u, NULL, 1u, port_inst_exts };
    if (v.CreateInstance(&ici_port, NULL, &inst) != 0 || !inst) {
        VkfInstCI ici = { 1u, NULL, 0u, &app, 0u, NULL, 0u, NULL };
        if (v.CreateInstance(&ici, NULL, &inst) != 0 || !inst) { vkf_dlclose(v.lib); return -3; }
    }
#else
    VkfInstCI ici = { 1u, NULL, 0u, &app, 0u, NULL, 0u, NULL };
    if (v.CreateInstance(&ici, NULL, &inst) != 0 || !inst) { vkf_dlclose(v.lib); return -3; }
#endif

#define LOAD_VK(fn, sym) do { PFN_vkVoidFunction _p = v.get_ipa(inst, sym); memcpy(&v.fn, &_p, sizeof(v.fn)); } while (0)
    LOAD_VK(DestroyInstance, "vkDestroyInstance");
    LOAD_VK(EnumPhys, "vkEnumeratePhysicalDevices");
    LOAD_VK(EnumDevExts, "vkEnumerateDeviceExtensionProperties");
    LOAD_VK(GetQProps, "vkGetPhysicalDeviceQueueFamilyProperties");
    LOAD_VK(GetMemProps, "vkGetPhysicalDeviceMemoryProperties");
    LOAD_VK(CreateDevice, "vkCreateDevice");
    LOAD_VK(DestroyDevice, "vkDestroyDevice");
    LOAD_VK(GetDeviceQueue, "vkGetDeviceQueue");
    LOAD_VK(CreateBuffer, "vkCreateBuffer");
    LOAD_VK(DestroyBuffer, "vkDestroyBuffer");
    LOAD_VK(GetBufMemReq, "vkGetBufferMemoryRequirements");
    LOAD_VK(AllocMem, "vkAllocateMemory");
    LOAD_VK(FreeMem, "vkFreeMemory");
    LOAD_VK(BindBufMem, "vkBindBufferMemory");
    LOAD_VK(MapMem, "vkMapMemory");
    LOAD_VK(UnmapMem, "vkUnmapMemory");
    LOAD_VK(CreateShader, "vkCreateShaderModule");
    LOAD_VK(DestroyShader, "vkDestroyShaderModule");
    LOAD_VK(CreateDSL, "vkCreateDescriptorSetLayout");
    LOAD_VK(DestroyDSL, "vkDestroyDescriptorSetLayout");
    LOAD_VK(CreatePL, "vkCreatePipelineLayout");
    LOAD_VK(DestroyPL, "vkDestroyPipelineLayout");
    LOAD_VK(CreateCompPipe, "vkCreateComputePipelines");
    LOAD_VK(DestroyPipe, "vkDestroyPipeline");
    LOAD_VK(CreateDP, "vkCreateDescriptorPool");
    LOAD_VK(DestroyDP, "vkDestroyDescriptorPool");
    LOAD_VK(AllocDS, "vkAllocateDescriptorSets");
    LOAD_VK(UpdateDS, "vkUpdateDescriptorSets");
    LOAD_VK(CreateCP, "vkCreateCommandPool");
    LOAD_VK(DestroyCP, "vkDestroyCommandPool");
    LOAD_VK(AllocCB, "vkAllocateCommandBuffers");
    LOAD_VK(ResetCB, "vkResetCommandBuffer");
    LOAD_VK(BeginCB, "vkBeginCommandBuffer");
    LOAD_VK(EndCB, "vkEndCommandBuffer");
    LOAD_VK(CmdBindPipe, "vkCmdBindPipeline");
    LOAD_VK(CmdBindDS, "vkCmdBindDescriptorSets");
    LOAD_VK(CmdPushConst, "vkCmdPushConstants");
    LOAD_VK(CmdDispatch, "vkCmdDispatch");
    LOAD_VK(CmdBarrier, "vkCmdPipelineBarrier");
    LOAD_VK(CreateFence, "vkCreateFence");
    LOAD_VK(DestroyFence, "vkDestroyFence");
    LOAD_VK(WaitFences, "vkWaitForFences");
    LOAD_VK(ResetFences, "vkResetFences");
    LOAD_VK(QueueSubmit, "vkQueueSubmit");
    LOAD_VK(DeviceWaitIdle, "vkDeviceWaitIdle");
#undef LOAD_VK

    uint32_t nphys = 0u;
    if (v.EnumPhys(inst, &nphys, NULL) != 0 || nphys == 0u) { v.DestroyInstance(inst, NULL); vkf_dlclose(v.lib); return -3; }
    VkPhysicalDevice phys_list[8];
    if (nphys > 8u) nphys = 8u;
    v.EnumPhys(inst, &nphys, phys_list);
    VkPhysicalDevice phys = phys_list[0];

    uint32_t nqf = 0u;
    v.GetQProps(phys, &nqf, NULL);
    VkfQFam qfs[16];
    if (nqf > 16u) nqf = 16u;
    v.GetQProps(phys, &nqf, qfs);
    uint32_t qfam = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < nqf; ++i) {
        if (qfs[i].qFlags & 0x00000002u /* COMPUTE */) { qfam = i; break; }
    }
    if (qfam == 0xFFFFFFFFu) { v.DestroyInstance(inst, NULL); vkf_dlclose(v.lib); return -3; }

    const char* dev_exts[1] = { "VK_KHR_portability_subset" };
    uint32_t dev_ext_count = 0u;
    if (v.EnumDevExts) {
        uint32_t n_ext = 0u;
        if (v.EnumDevExts(phys, NULL, &n_ext, NULL) == 0 && n_ext > 0u) {
            VkfExtProps* exts = (VkfExtProps*)calloc(n_ext, sizeof(VkfExtProps));
            if (exts) {
                if (v.EnumDevExts(phys, NULL, &n_ext, exts) == 0) {
                    for (uint32_t i = 0u; i < n_ext; ++i) {
                        if (strcmp(exts[i].extensionName, "VK_KHR_portability_subset") == 0) {
                            dev_ext_count = 1u;
                            break;
                        }
                    }
                }
                free(exts);
            }
        }
    }

    float prio = 1.0f;
    VkfDevQCI dqci = { 2u, NULL, 0u, qfam, 1u, &prio };
    VkfDevCI dci = { 3u, NULL, 0u, 1u, &dqci, 0u, NULL, dev_ext_count, dev_ext_count ? dev_exts : NULL, NULL };
    VkDevice dev = NULL;
    if (v.CreateDevice(phys, &dci, NULL, &dev) != 0 || !dev) { v.DestroyInstance(inst, NULL); vkf_dlclose(v.lib); return -3; }
    VkQueue queue = NULL;
    v.GetDeviceQueue(dev, qfam, 0u, &queue);

    VkfMemProps mp;
    v.GetMemProps(phys, &mp);

    size_t n_cells = (size_t)desc->nx * (size_t)desc->ny * (size_t)desc->nz;
    VkfBufObj b_fields, b_sigma, b_solid, b_absorb, b_ir;
    memset(&b_fields, 0, sizeof(b_fields)); memset(&b_sigma, 0, sizeof(b_sigma));
    memset(&b_solid, 0, sizeof(b_solid)); memset(&b_absorb, 0, sizeof(b_absorb)); memset(&b_ir, 0, sizeof(b_ir));

    int32_t ret = -4;
    uint32_t host_vis = 0x00000006u; /* HOST_VISIBLE | HOST_COHERENT */
    if (!vkf_create_buf(&v, dev, &mp, (VkDeviceSize)(3u * n_cells * sizeof(float)), host_vis, &b_fields) ||
        !vkf_create_buf(&v, dev, &mp, (VkDeviceSize)(n_cells * sizeof(float)), host_vis, &b_sigma) ||
        !vkf_create_buf(&v, dev, &mp, (VkDeviceSize)(n_cells * sizeof(uint32_t)), host_vis, &b_solid) ||
        !vkf_create_buf(&v, dev, &mp, (VkDeviceSize)(16u * sizeof(float)), host_vis, &b_absorb) ||
        !vkf_create_buf(&v, dev, &mp, (VkDeviceSize)((size_t)desc->num_steps * sizeof(float)), host_vis, &b_ir)) {
        goto cleanup_bufs;
    }

    memset(b_fields.mapped, 0, 3u * n_cells * sizeof(float));
    vkf_build_pml((float*)b_sigma.mapped, desc->nx, desc->ny, desc->nz, desc->pml_width);
    uint32_t* s_u32 = (uint32_t*)b_solid.mapped;
    if (voxel_mat) {
        for (size_t i = 0u; i < n_cells; ++i) s_u32[i] = (uint32_t)voxel_mat[i];
    } else {
        memset(s_u32, 0, n_cells * sizeof(uint32_t));
    }
    float* ab_f = (float*)b_absorb.mapped;
    if (mat_absorb) {
        memcpy(ab_f, mat_absorb, 16u * sizeof(float));
    } else {
        ab_f[0] = 0.0f;
        for (int i = 1; i < 16; ++i) ab_f[i] = 0.15f;
    }
    memset(b_ir.mapped, 0, (size_t)desc->num_steps * sizeof(float));

    VkShaderModule smod = 0u;
    VkDescriptorSetLayout dsl = 0u;
    VkPipelineLayout playout = 0u;
    VkPipeline pipe = 0u;
    VkDescriptorPool dpool = 0u;
    VkCommandPool cpool = 0u;
    VkFence fence = 0u;

    VkfShaderCI sci = { 16u, NULL, 0u, sizeof(phx_spv_fdtd_wave), phx_spv_fdtd_wave };
    if (v.CreateShader(dev, &sci, NULL, &smod) != 0) goto cleanup_pipe;

    VkfDSLBind binds[5];
    for (uint32_t i = 0u; i < 5u; ++i) {
        binds[i].binding = i; binds[i].descType = 7u /* STORAGE_BUFFER */;
        binds[i].descCount = 1u; binds[i].stageFlags = 0x20u /* COMPUTE */; binds[i].pImmSamplers = NULL;
    }
    VkfDSLCI dslci = { 32u, NULL, 0u, 5u, binds };
    if (v.CreateDSL(dev, &dslci, NULL, &dsl) != 0) goto cleanup_pipe;

    VkfPCRange pcr = { 0x20u, 0u, (uint32_t)sizeof(PhxFdtdPush) };
    VkfPLCI plci = { 30u, NULL, 0u, 1u, &dsl, 1u, &pcr };
    if (v.CreatePL(dev, &plci, NULL, &playout) != 0) goto cleanup_pipe;

    VkfCompPipeCI cpci = { 29u, NULL, 0u, { 18u, NULL, 0u, 0x20u, smod, "main", NULL }, playout, 0u, -1 };
    if (v.CreateCompPipe(dev, 0u, 1u, &cpci, NULL, &pipe) != 0) goto cleanup_pipe;

    VkfDPSize dps = { 7u, 5u };
    VkfDPCI dpci = { 33u, NULL, 0u, 1u, 1u, &dps };
    if (v.CreateDP(dev, &dpci, NULL, &dpool) != 0) goto cleanup_pipe;
    VkDescriptorSet dset = 0u;
    VkfDSAI dsai = { 34u, NULL, dpool, 1u, &dsl };
    if (v.AllocDS(dev, &dsai, &dset) != 0) goto cleanup_pipe;

    VkfDBufInfo binfo[5] = {
        { b_fields.buf, 0u, b_fields.size },
        { b_sigma.buf,  0u, b_sigma.size  },
        { b_solid.buf,  0u, b_solid.size  },
        { b_absorb.buf, 0u, b_absorb.size },
        { b_ir.buf,     0u, b_ir.size     },
    };
    VkfWriteDS wds[5];
    for (uint32_t i = 0u; i < 5u; ++i) {
        VkfWriteDS w = { 35u, NULL, dset, i, 0u, 1u, 7u, NULL, &binfo[i], NULL };
        wds[i] = w;
    }
    v.UpdateDS(dev, 5u, wds, 0u, NULL);

    VkfCPCI cpoolci = { 39u, NULL, 0x00000002u /* RESET_COMMAND_BUFFER */, qfam };
    if (v.CreateCP(dev, &cpoolci, NULL, &cpool) != 0) goto cleanup_pipe;
    VkCommandBuffer cb = NULL;
    VkfCBAI cbai = { 40u, NULL, cpool, 0u, 1u };
    if (v.AllocCB(dev, &cbai, &cb) != 0) goto cleanup_pipe;
    VkfFenceCI fci = { 8u, NULL, 0u };
    if (v.CreateFence(dev, &fci, NULL, &fence) != 0) goto cleanup_pipe;

    uint32_t gx = (desc->nx + 7u) / 8u;
    uint32_t gy = (desc->ny + 7u) / 8u;
    uint32_t gz = desc->nz;
    uint32_t slice = desc->nx * desc->ny;
    uint32_t src_idx = desc->src_z * slice + desc->src_y * desc->nx + desc->src_x;
    uint32_t dst_idx = desc->dst_z * slice + desc->dst_y * desc->nx + desc->dst_x;
    uint32_t bases[3] = { 0u, (uint32_t)n_cells, (uint32_t)(2u * n_cells) };
    uint32_t i_prev = 0u, i_curr = 1u, i_next = 2u;

    /* Batch up to 512 time steps per GPU submit to stay watchdog-safe with zero host syncs per step */
    for (uint32_t start_t = 0u; start_t < desc->num_steps; start_t += 512u) {
        uint32_t end_t = start_t + 512u;
        if (end_t > desc->num_steps) end_t = desc->num_steps;

        v.ResetCB(cb, 0u);
        VkfCBBI cbbi = { 42u, NULL, 0x00000001u /* ONE_TIME_SUBMIT */, NULL };
        if (v.BeginCB(cb, &cbbi) != 0) goto cleanup_pipe;
        v.CmdBindPipe(cb, 1u /* COMPUTE */, pipe);
        v.CmdBindDS(cb, 1u, playout, 0u, 1u, &dset, 0u, NULL);

        for (uint32_t t = start_t; t < end_t; ++t) {
            float sval = (t < 18u) ? PHX_FDTD_PULSE[t] : 0.0f;
            PhxFdtdPush pc = {
                desc->nx, desc->ny, desc->nz, t,
                bases[i_prev], bases[i_curr], bases[i_next],
                src_idx, dst_idx, (float)(lam * lam), sval, 0u
            };
            v.CmdPushConst(cb, playout, 0x20u, 0u, (uint32_t)sizeof(pc), &pc);
            v.CmdDispatch(cb, gx, gy, gz);
            VkfMemBarrier mb = { 46u, NULL, 0x00000040u /* SHADER_WRITE */, 0x00000060u /* SHADER_R|W */ };
            v.CmdBarrier(cb, 0x00000800u /* COMPUTE */, 0x00000800u, 0u, 1u, &mb, 0u, NULL, 0u, NULL);
            uint32_t tmp = i_prev; i_prev = i_curr; i_curr = i_next; i_next = tmp;
        }
        if (v.EndCB(cb) != 0) goto cleanup_pipe;

        VkfSubmit sub = { 4u, NULL, 0u, NULL, NULL, 1u, &cb, 0u, NULL };
        if (v.QueueSubmit(queue, 1u, &sub, fence) != 0) goto cleanup_pipe;
        if (v.WaitFences(dev, 1u, &fence, 1u, 30000000000ull) != 0) goto cleanup_pipe;
        v.ResetFences(dev, 1u, &fence);
    }

    memcpy(out_ir, b_ir.mapped, (size_t)desc->num_steps * sizeof(float));
    if (desc->normalize_ir) {
        float peak = 0.0f;
        for (uint32_t t = 0u; t < desc->num_steps; ++t) {
            float a = out_ir[t] < 0.0f ? -out_ir[t] : out_ir[t];
            if (a > peak) peak = a;
        }
        if (peak > 1e-9f) {
            float inv = 0.95f / peak;
            for (uint32_t t = 0u; t < desc->num_steps; ++t) out_ir[t] *= inv;
        }
    }
    ret = 0;

cleanup_pipe:
    v.DeviceWaitIdle(dev);
    if (fence)   v.DestroyFence(dev, fence, NULL);
    if (cpool)   v.DestroyCP(dev, cpool, NULL);
    if (dpool)   v.DestroyDP(dev, dpool, NULL);
    if (pipe)    v.DestroyPipe(dev, pipe, NULL);
    if (playout) v.DestroyPL(dev, playout, NULL);
    if (dsl)     v.DestroyDSL(dev, dsl, NULL);
    if (smod)    v.DestroyShader(dev, smod, NULL);
cleanup_bufs:
    vkf_destroy_buf(&v, dev, &b_ir);
    vkf_destroy_buf(&v, dev, &b_absorb);
    vkf_destroy_buf(&v, dev, &b_solid);
    vkf_destroy_buf(&v, dev, &b_sigma);
    vkf_destroy_buf(&v, dev, &b_fields);
    v.DestroyDevice(dev, NULL);
    v.DestroyInstance(inst, NULL);
    vkf_dlclose(v.lib);
    return ret;
}
