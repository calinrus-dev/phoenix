/* Vulkan backend state, runtime loader and reusable buffers. Private to phx_vk.c, which owns the static state. */
#ifndef PHOENIX_VK_RUNTIME_H
#define PHOENIX_VK_RUNTIME_H

#include "phx_vk.h"
#include "phx_vk_abi.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void*          mapped;
    VkDeviceSize   cap;
} VkHostBuf;

typedef struct {
    int        loaded;
    int        initialized;
    void*      lib_vk;
    PhxVkInfo  info;
    char       last_err[256];

    PFN_vkGetInstanceProcAddr                    vkGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr                      vkGetDeviceProcAddr;
    PFN_vkCreateInstance                         vkCreateInstance;
    PFN_vkDestroyInstance                        vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices               vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties            vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties      vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkCreateDevice                           vkCreateDevice;
    PFN_vkDestroyDevice                          vkDestroyDevice;
    PFN_vkGetDeviceQueue                         vkGetDeviceQueue;
    PFN_vkCreateBuffer                           vkCreateBuffer;
    PFN_vkDestroyBuffer                          vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements            vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory                         vkAllocateMemory;
    PFN_vkFreeMemory                             vkFreeMemory;
    PFN_vkBindBufferMemory                       vkBindBufferMemory;
    PFN_vkMapMemory                              vkMapMemory;
    PFN_vkUnmapMemory                            vkUnmapMemory;
    PFN_vkCreateShaderModule                     vkCreateShaderModule;
    PFN_vkDestroyShaderModule                    vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout              vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout             vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout                   vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout                  vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines                 vkCreateComputePipelines;
    PFN_vkDestroyPipeline                        vkDestroyPipeline;
    PFN_vkCreateDescriptorPool                   vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool                  vkDestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets                 vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                   vkUpdateDescriptorSets;
    PFN_vkCreateCommandPool                      vkCreateCommandPool;
    PFN_vkDestroyCommandPool                     vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers                 vkAllocateCommandBuffers;
    PFN_vkResetCommandBuffer                     vkResetCommandBuffer;
    PFN_vkBeginCommandBuffer                     vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer                       vkEndCommandBuffer;
    PFN_vkCmdBindPipeline                        vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                  vkCmdBindDescriptorSets;
    PFN_vkCmdDispatch                            vkCmdDispatch;
    PFN_vkCmdCopyBuffer                          vkCmdCopyBuffer;
    PFN_vkCmdPipelineBarrier                     vkCmdPipelineBarrier;
    PFN_vkCreateFence                            vkCreateFence;
    PFN_vkDestroyFence                           vkDestroyFence;
    PFN_vkResetFences                            vkResetFences;
    PFN_vkWaitForFences                          vkWaitForFences;
    PFN_vkQueueSubmit                            vkQueueSubmit;
    PFN_vkDeviceWaitIdle                         vkDeviceWaitIdle;

    VkInstance       instance;
    VkPhysicalDevice phys;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t         qfamily;
    VkDevice         device;
    VkQueue          queue;
    VkCommandPool    cmd_pool;
    VkCommandBuffer  cmd_buf;
    VkFence          fence;

    VkDescriptorSetLayout ds_layout;
    VkPipelineLayout      pipe_layout;
    VkDescriptorPool      ds_pool;
    VkDescriptorSet       ds_noscale;
    VkDescriptorSet       ds_hscale;
    VkDescriptorSet       ds_vscale;

    VkPipeline pipe_noscale;
    VkPipeline pipe_hscale;
    VkPipeline pipe_vscale;

    /* Reusable VRAM compute buffers + HOST_CACHED readback staging (zero uncached PCIe reads!). */
    VkHostBuf b_src_y, b_src_u, b_src_v;
    VkHostBuf b_dst_0, b_dst_1, b_dst_2; /* DEVICE_LOCAL VRAM compute targets */
    VkHostBuf b_rb_0, b_rb_1, b_rb_2;    /* HOST_CACHED fast CPU readback staging */
    VkHostBuf b_tmp_rgb;                 /* DEVICE_LOCAL intermediate for 2-pass Lanczos3 */
    VkHostBuf b_ubo;
} PhxVkState;

static PhxVkState g_vk = {0};

static void vk_set_err(const char* msg) {
    snprintf(g_vk.last_err, sizeof(g_vk.last_err), "%s", msg ? msg : "unknown");
}

const char* phx_vk_last_error(void) {
    return g_vk.last_err;
}

static int vk_load_loader(void) {
    if (g_vk.loaded) return 1;
    g_vk.lib_vk = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_vk.lib_vk) g_vk.lib_vk = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_vk.lib_vk) g_vk.lib_vk = dlopen("libvulkan.1.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (!g_vk.lib_vk) {
        vk_set_err("libvulkan.so.1 not found");
        return 0;
    }
    union { void* p; PFN_vkGetInstanceProcAddr f; } u;
    u.p = dlsym(g_vk.lib_vk, "vkGetInstanceProcAddr");
    g_vk.vkGetInstanceProcAddr = u.f;
    if (!g_vk.vkGetInstanceProcAddr) {
        vk_set_err("vkGetInstanceProcAddr missing");
        dlclose(g_vk.lib_vk);
        g_vk.lib_vk = NULL;
        return 0;
    }
    g_vk.vkCreateInstance = (PFN_vkCreateInstance)g_vk.vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    if (!g_vk.vkCreateInstance) {
        vk_set_err("vkCreateInstance missing");
        return 0;
    }
    g_vk.loaded = 1;
    return 1;
}

static int vk_pick_mem_type(uint32_t type_bits, VkFlags req_flags, VkFlags pref_flags) {
    int fallback = -1;
    for (uint32_t i = 0; i < g_vk.mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) continue;
        VkFlags f = g_vk.mem_props.memoryTypes[i].propertyFlags;
        if ((f & req_flags) == req_flags) {
            if ((f & pref_flags) == pref_flags) return (int)i;
            if (fallback < 0) fallback = (int)i;
        }
    }
    return fallback;
}

static void vk_free_buf(VkHostBuf* b) {
    if (!b || !g_vk.device) return;
    if (b->mapped && b->mem) {
        g_vk.vkUnmapMemory(g_vk.device, b->mem);
        b->mapped = NULL;
    }
    if (b->buf) {
        g_vk.vkDestroyBuffer(g_vk.device, b->buf, NULL);
        b->buf = VK_NULL_HANDLE;
    }
    if (b->mem) {
        g_vk.vkFreeMemory(g_vk.device, b->mem, NULL);
        b->mem = VK_NULL_HANDLE;
    }
    b->cap = 0;
}

static int vk_ensure_buf(VkHostBuf* b, VkDeviceSize need, VkFlags usage, int mem_mode) {
    /* mem_mode: 0 = DEVICE_LOCAL, 1 = HOST_VISIBLE prefer DEVICE_LOCAL (WC H2D), 2 = HOST_VISIBLE prefer HOST_CACHED (fast D2H) */
    if (need < 64u) need = 64u;
    need = (need + 255u) & ~((VkDeviceSize)255u);
    if (b->buf != VK_NULL_HANDLE && b->cap >= need) return 1;
    vk_free_buf(b);

    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = need;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (g_vk.vkCreateBuffer(g_vk.device, &bci, NULL, &b->buf) != VK_SUCCESS) {
        vk_set_err("vkCreateBuffer failed");
        return 0;
    }
    VkMemoryRequirements req = {0};
    g_vk.vkGetBufferMemoryRequirements(g_vk.device, b->buf, &req);
    int mt = -1;
    if (mem_mode == 0) {
        mt = vk_pick_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } else if (mem_mode == 1) {
        mt = vk_pick_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } else {
        mt = vk_pick_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (mt < 0) {
        mt = vk_pick_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
    }
    if (mt < 0) {
        vk_free_buf(b);
        vk_set_err("No suitable Vulkan memory type");
        return 0;
    }
    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (g_vk.vkAllocateMemory(g_vk.device, &mai, NULL, &b->mem) != VK_SUCCESS) {
        vk_free_buf(b);
        vk_set_err("vkAllocateMemory failed");
        return 0;
    }
    if (g_vk.vkBindBufferMemory(g_vk.device, b->buf, b->mem, 0) != VK_SUCCESS) {
        vk_free_buf(b);
        vk_set_err("vkBindBufferMemory failed");
        return 0;
    }
    if (mem_mode != 0) {
        if (g_vk.vkMapMemory(g_vk.device, b->mem, 0, need, 0, &b->mapped) != VK_SUCCESS) {
            vk_free_buf(b);
            vk_set_err("vkMapMemory failed");
            return 0;
        }
    }
    b->cap = need;
    return 1;
}

#endif /* PHOENIX_VK_RUNTIME_H */
