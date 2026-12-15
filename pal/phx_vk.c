#define _POSIX_C_SOURCE 200809L

#include "phx_vk.h"
#include "phx_pal.h"
#include "phx_vk_spv.h"

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Clean-room zero-header Vulkan 1.1 Compute runtime loader (MIT OR Apache-2.0).
 * Compiles with zero libvulkan-dev dependency and loads libvulkan.so.1 dynamically at runtime.
 */

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t  VkResult;

typedef struct VkInstance_T*       VkInstance;
typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
typedef struct VkDevice_T*         VkDevice;
typedef struct VkQueue_T*          VkQueue;
typedef struct VkCommandBuffer_T*  VkCommandBuffer;

typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;

#define VK_SUCCESS 0
#define VK_NULL_HANDLE 0ULL
#define VK_WHOLE_SIZE (~0ULL)
#define VK_API_VERSION_1_1 ((1u << 22) | (1u << 12))

#define VK_STRUCTURE_TYPE_APPLICATION_INFO                  0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO              1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO          2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO                       4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO              5
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                 8
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO         16
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO      29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO       30
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO       33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO      34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET              35
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO          39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO      40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO         42
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER                    46

#define VK_QUEUE_COMPUTE_BIT            0x00000002u
#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT   0x00000001u
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT   0x00000002u
#define VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT 0x00000010u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u
#define VK_SHARING_MODE_EXCLUSIVE       0
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT  0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT   0x00000008u
#define VK_SHADER_STAGE_COMPUTE_BIT     0x00000020u
#define VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER 6
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_PIPELINE_BIND_POINT_COMPUTE  1
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002u
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001u
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000800u
#define VK_PIPELINE_STAGE_TRANSFER_BIT       0x00001000u
#define VK_ACCESS_SHADER_READ_BIT       0x00000020u
#define VK_ACCESS_SHADER_WRITE_BIT      0x00000040u
#define VK_ACCESS_TRANSFER_READ_BIT     0x00000800u
#define VK_ACCESS_TRANSFER_WRITE_BIT    0x00001000u

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct {
    int32_t     sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t    applicationVersion;
    const char* pEngineName;
    uint32_t    engineVersion;
    uint32_t    apiVersion;
} VkApplicationInfo;

typedef struct {
    int32_t                  sType;
    const void*              pNext;
    VkFlags                  flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char* const*       ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char* const*       ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    int32_t  deviceType;
    char     deviceName[256];
    uint8_t  pipelineCacheUUID[16];
    uint8_t  _rest[824 - 292];
} VkPhysicalDeviceProperties;
_Static_assert(sizeof(VkPhysicalDeviceProperties) == 824, "VkPhysicalDeviceProperties ABI");

typedef struct {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags      flags;
} VkMemoryHeap;

typedef struct {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;
_Static_assert(sizeof(VkPhysicalDeviceMemoryProperties) == 520, "VkPhysicalDeviceMemoryProperties ABI");

typedef struct {
    VkFlags  queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;
_Static_assert(sizeof(VkQueueFamilyProperties) == 24, "VkQueueFamilyProperties ABI");

typedef struct {
    int32_t      sType;
    const void*  pNext;
    VkFlags      flags;
    uint32_t     queueFamilyIndex;
    uint32_t     queueCount;
    const float* pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    int32_t                        sType;
    const void*                    pNext;
    VkFlags                        flags;
    uint32_t                       queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t                       enabledLayerCount;
    const char* const*             ppEnabledLayerNames;
    uint32_t                       enabledExtensionCount;
    const char* const*             ppEnabledExtensionNames;
    const void*                    pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    int32_t         sType;
    const void*     pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    int32_t         sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    int32_t      sType;
    const void*  pNext;
    VkDeviceSize allocationSize;
    uint32_t     memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
    int32_t         sType;
    const void*     pNext;
    VkFlags         flags;
    size_t          codeSize;
    const uint32_t* pCode;
} VkShaderModuleCreateInfo;

typedef struct {
    uint32_t    binding;
    int32_t     descriptorType;
    uint32_t    descriptorCount;
    VkFlags     stageFlags;
    const void* pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    int32_t                             sType;
    const void*                         pNext;
    VkFlags                             flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
    int32_t                      sType;
    const void*                  pNext;
    VkFlags                      flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const void*                  pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
    int32_t        sType;
    const void*    pNext;
    VkFlags        flags;
    VkFlags        stage;
    VkShaderModule module;
    const char*    pName;
    const void*    pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
    int32_t                         sType;
    const void*                     pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
} VkComputePipelineCreateInfo;
_Static_assert(sizeof(VkComputePipelineCreateInfo) == 96, "VkComputePipelineCreateInfo ABI");

typedef struct {
    int32_t  type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    int32_t                     sType;
    const void*                 pNext;
    VkFlags                     flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
    int32_t                      sType;
    const void*                  pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    int32_t                       sType;
    const void*                   pNext;
    VkDescriptorSet               dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    int32_t                       descriptorType;
    const void*                   pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void*                   pTexelBufferView;
} VkWriteDescriptorSet;
_Static_assert(sizeof(VkWriteDescriptorSet) == 64, "VkWriteDescriptorSet ABI");

typedef struct {
    int32_t     sType;
    const void* pNext;
    VkFlags     flags;
    uint32_t    queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    int32_t       sType;
    const void*   pNext;
    VkCommandPool commandPool;
    int32_t       level;
    uint32_t      commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    int32_t     sType;
    const void* pNext;
    VkFlags     flags;
    const void* pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    int32_t     sType;
    const void* pNext;
    VkFlags     srcAccessMask;
    VkFlags     dstAccessMask;
} VkMemoryBarrier;

typedef struct {
    int32_t                sType;
    const void*            pNext;
    uint32_t               waitSemaphoreCount;
    const void*            pWaitSemaphores;
    const VkFlags*         pWaitDstStageMask;
    uint32_t               commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t               signalSemaphoreCount;
    const void*            pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
    int32_t     sType;
    const void* pNext;
    VkFlags     flags;
} VkFenceCreateInfo;

/* Matches std140 UBO PlanParams in pal/shaders compute shaders */
typedef struct {
    int32_t src_w, src_h, src_y_stride, src_uv_stride;
    int32_t crop_x, crop_y, crop_w, crop_h;
    int32_t dst_w, dst_h, dst_s0, dst_s1;
    int32_t in_matrix, in_range, out_matrix, out_range;
    int32_t out_pix_fmt, filter_kind, do_affine, do_clamp;
    int32_t do_gamma;
    float   clamp_min, clamp_max, gamma_exp;
    float   aff_r[4];
    float   aff_g[4];
    float   aff_b[4];
} PhxVkUboParams;
_Static_assert(sizeof(PhxVkUboParams) == 144, "PhxVkUboParams std140 ABI");

typedef void (*PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char*);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice, const char*);

typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
typedef void     (*PFN_vkDestroyInstance)(VkInstance, const void*);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
typedef void     (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
typedef void     (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
typedef void     (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
typedef void     (*PFN_vkDestroyDevice)(VkDevice, const void*);
typedef void     (*PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
typedef VkResult (*PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
typedef void     (*PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void*);
typedef void     (*PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
typedef void     (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void*);
typedef VkResult (*PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
typedef void     (*PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (*PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
typedef void     (*PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*);
typedef VkResult (*PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
typedef void     (*PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*);
typedef VkResult (*PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
typedef void     (*PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*);
typedef VkResult (*PFN_vkCreateComputePipelines)(VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
typedef void     (*PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void*);
typedef VkResult (*PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
typedef void     (*PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*);
typedef VkResult (*PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
typedef void     (*PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
typedef VkResult (*PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
typedef void     (*PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*);
typedef VkResult (*PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
typedef VkResult (*PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef VkResult (*PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
typedef VkResult (*PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void     (*PFN_vkCmdBindPipeline)(VkCommandBuffer, int32_t, VkPipeline);
typedef void     (*PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, int32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
typedef void     (*PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void     (*PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
typedef void     (*PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
typedef VkResult (*PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
typedef void     (*PFN_vkDestroyFence)(VkDevice, VkFence, const void*);
typedef VkResult (*PFN_vkResetFences)(VkDevice, uint32_t, const VkFence*);
typedef VkResult (*PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
typedef VkResult (*PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
typedef VkResult (*PFN_vkDeviceWaitIdle)(VkDevice);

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

static int vk_create_compute_pipe(const uint32_t* spv, size_t spv_bytes, VkPipeline* out_pipe) {
    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (g_vk.vkCreateShaderModule(g_vk.device, &smci, NULL, &mod) != VK_SUCCESS) {
        vk_set_err("vkCreateShaderModule failed");
        return 0;
    }
    VkComputePipelineCreateInfo pci = {0};
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = mod;
    pci.stage.pName = "main";
    pci.layout = g_vk.pipe_layout;
    VkResult r = g_vk.vkCreateComputePipelines(g_vk.device, VK_NULL_HANDLE, 1, &pci, NULL, out_pipe);
    g_vk.vkDestroyShaderModule(g_vk.device, mod, NULL);
    if (r != VK_SUCCESS) {
        vk_set_err("vkCreateComputePipelines failed");
        return 0;
    }
    return 1;
}

static int vk_select_physical_device(VkInstance inst, VkPhysicalDevice* out_pd, uint32_t* out_qf, PhxVkInfo* out_info) {
    uint32_t count = 0;
    if (g_vk.vkEnumeratePhysicalDevices(inst, &count, NULL) != VK_SUCCESS || count == 0) {
        vk_set_err("No Vulkan physical devices found");
        return 0;
    }
    VkPhysicalDevice* devs = (VkPhysicalDevice*)calloc(count, sizeof(VkPhysicalDevice));
    if (!devs) return 0;
    g_vk.vkEnumeratePhysicalDevices(inst, &count, devs);

    int best_idx = -1;
    uint32_t best_qf = 0;
    int best_score = -1;
    VkPhysicalDeviceProperties best_props = {0};
    VkPhysicalDeviceMemoryProperties best_mem = {0};

    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props = {0};
        g_vk.vkGetPhysicalDeviceProperties(devs[i], &props);
        uint32_t qcnt = 0;
        g_vk.vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qcnt, NULL);
        if (qcnt == 0) continue;
        VkQueueFamilyProperties* qps = (VkQueueFamilyProperties*)calloc(qcnt, sizeof(VkQueueFamilyProperties));
        if (!qps) continue;
        g_vk.vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qcnt, qps);
        int found_qf = -1;
        for (uint32_t q = 0; q < qcnt; ++q) {
            if (qps[q].queueCount > 0 && (qps[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                found_qf = (int)q;
                break;
            }
        }
        free(qps);
        if (found_qf < 0) continue;
        /* Prefer discrete GPU (2), then integrated GPU (1), over virtual/CPU (3/4). */
        int score = (props.deviceType == 2) ? 100 : ((props.deviceType == 1) ? 50 : 10);
        if (score > best_score) {
            best_score = score;
            best_idx = (int)i;
            best_qf = (uint32_t)found_qf;
            best_props = props;
            g_vk.vkGetPhysicalDeviceMemoryProperties(devs[i], &best_mem);
        }
    }

    if (best_idx < 0) {
        free(devs);
        vk_set_err("No Vulkan compute-capable queue found");
        return 0;
    }

    if (out_pd) *out_pd = devs[best_idx];
    if (out_qf) *out_qf = best_qf;
    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        out_info->available = 1;
        out_info->vendor_id = best_props.vendorID;
        out_info->device_id = best_props.deviceID;
        out_info->api_major = (best_props.apiVersion >> 22) & 0x7Fu;
        out_info->api_minor = (best_props.apiVersion >> 12) & 0x3FFu;
        out_info->api_patch = best_props.apiVersion & 0xFFFu;
        snprintf(out_info->name, sizeof(out_info->name), "%s", best_props.deviceName);
        uint64_t vram = 0;
        for (uint32_t h = 0; h < best_mem.memoryHeapCount; ++h) {
            if ((best_mem.memoryHeaps[h].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                if (best_mem.memoryHeaps[h].size > vram) vram = best_mem.memoryHeaps[h].size;
            }
        }
        out_info->device_local_vram_bytes = vram;
    }
    free(devs);
    return 1;
}

int32_t phx_vk_probe(PhxVkInfo* out_info) {
    if (!out_info) return PHX_PAL_ERR_INVALID;
    memset(out_info, 0, sizeof(*out_info));
    if (g_vk.initialized) {
        *out_info = g_vk.info;
        return PHX_PAL_OK;
    }
    if (!vk_load_loader()) return PHX_PAL_ERR_IO;

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "phoenix";
    app.pEngineName = "phoenix";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = NULL;
    if (g_vk.vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS || !inst) {
        vk_set_err("vkCreateInstance failed");
        return PHX_PAL_ERR_IO;
    }

    g_vk.vkDestroyInstance = (PFN_vkDestroyInstance)g_vk.vkGetInstanceProcAddr(inst, "vkDestroyInstance");
    g_vk.vkEnumeratePhysicalDevices = (PFN_vkEnumeratePhysicalDevices)g_vk.vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDevices");
    g_vk.vkGetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)g_vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties");
    g_vk.vkGetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)g_vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties");
    g_vk.vkGetPhysicalDeviceQueueFamilyProperties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)g_vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceQueueFamilyProperties");

    int ok = vk_select_physical_device(inst, NULL, NULL, out_info);
    g_vk.vkDestroyInstance(inst, NULL);
    return ok ? PHX_PAL_OK : PHX_PAL_ERR_IO;
}

int32_t phx_vk_init(void) {
    if (g_vk.initialized) return PHX_PAL_OK;
    if (!vk_load_loader()) return PHX_PAL_ERR_IO;

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "phoenix";
    app.pEngineName = "phoenix";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (g_vk.vkCreateInstance(&ici, NULL, &g_vk.instance) != VK_SUCCESS || !g_vk.instance) {
        vk_set_err("vkCreateInstance failed");
        return PHX_PAL_ERR_IO;
    }

#define LOAD_INST(fn) g_vk.fn = (PFN_##fn)g_vk.vkGetInstanceProcAddr(g_vk.instance, #fn)
    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkGetPhysicalDeviceProperties);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkGetDeviceProcAddr);
#undef LOAD_INST

    if (!vk_select_physical_device(g_vk.instance, &g_vk.phys, &g_vk.qfamily, &g_vk.info)) {
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }
    g_vk.vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &g_vk.mem_props);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = g_vk.qfamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (g_vk.vkCreateDevice(g_vk.phys, &dci, NULL, &g_vk.device) != VK_SUCCESS || !g_vk.device) {
        vk_set_err("vkCreateDevice failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

#define LOAD_DEV(fn) g_vk.fn = (PFN_##fn)g_vk.vkGetDeviceProcAddr(g_vk.device, #fn)
    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);
    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkResetCommandBuffer);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCmdCopyBuffer);
    LOAD_DEV(vkCmdPipelineBarrier);
    LOAD_DEV(vkCreateFence);
    LOAD_DEV(vkDestroyFence);
    LOAD_DEV(vkResetFences);
    LOAD_DEV(vkWaitForFences);
    LOAD_DEV(vkQueueSubmit);
    LOAD_DEV(vkDeviceWaitIdle);
#undef LOAD_DEV

    g_vk.vkGetDeviceQueue(g_vk.device, g_vk.qfamily, 0, &g_vk.queue);

    /* Unified 7-binding descriptor layout: 6 SSBOs (0..5) + 1 UBO (6). */
    VkDescriptorSetLayoutBinding bindings[7];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 6; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[6].binding = 6;
    bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[6].descriptorCount = 1;
    bindings[6].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 7;
    dslci.pBindings = bindings;
    if (g_vk.vkCreateDescriptorSetLayout(g_vk.device, &dslci, NULL, &g_vk.ds_layout) != VK_SUCCESS) {
        vk_set_err("vkCreateDescriptorSetLayout failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &g_vk.ds_layout;
    if (g_vk.vkCreatePipelineLayout(g_vk.device, &plci, NULL, &g_vk.pipe_layout) != VK_SUCCESS) {
        vk_set_err("vkCreatePipelineLayout failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    if (!vk_create_compute_pipe(phx_spv_noscale, sizeof(phx_spv_noscale), &g_vk.pipe_noscale) ||
        !vk_create_compute_pipe(phx_spv_h_scale, sizeof(phx_spv_h_scale), &g_vk.pipe_hscale) ||
        !vk_create_compute_pipe(phx_spv_v_scale, sizeof(phx_spv_v_scale), &g_vk.pipe_vscale)) {
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    VkDescriptorPoolSize psizes[2] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 24 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4 },
    };
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 3;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = psizes;
    if (g_vk.vkCreateDescriptorPool(g_vk.device, &dpci, NULL, &g_vk.ds_pool) != VK_SUCCESS) {
        vk_set_err("vkCreateDescriptorPool failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    VkDescriptorSetLayout layouts[3] = { g_vk.ds_layout, g_vk.ds_layout, g_vk.ds_layout };
    VkDescriptorSet sets[3] = {0};
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = g_vk.ds_pool;
    dsai.descriptorSetCount = 3;
    dsai.pSetLayouts = layouts;
    if (g_vk.vkAllocateDescriptorSets(g_vk.device, &dsai, sets) != VK_SUCCESS) {
        vk_set_err("vkAllocateDescriptorSets failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }
    g_vk.ds_noscale = sets[0];
    g_vk.ds_hscale = sets[1];
    g_vk.ds_vscale = sets[2];

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = g_vk.qfamily;
    if (g_vk.vkCreateCommandPool(g_vk.device, &cpci, NULL, &g_vk.cmd_pool) != VK_SUCCESS) {
        vk_set_err("vkCreateCommandPool failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g_vk.cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (g_vk.vkAllocateCommandBuffers(g_vk.device, &cbai, &g_vk.cmd_buf) != VK_SUCCESS) {
        vk_set_err("vkAllocateCommandBuffers failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (g_vk.vkCreateFence(g_vk.device, &fci, NULL, &g_vk.fence) != VK_SUCCESS) {
        vk_set_err("vkCreateFence failed");
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    if (!vk_ensure_buf(&g_vk.b_ubo, sizeof(PhxVkUboParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 1)) {
        phx_vk_shutdown();
        return PHX_PAL_ERR_IO;
    }

    g_vk.initialized = 1;
    return PHX_PAL_OK;
}

void phx_vk_shutdown(void) {
    if (g_vk.device) {
        if (g_vk.vkDeviceWaitIdle) g_vk.vkDeviceWaitIdle(g_vk.device);
        vk_free_buf(&g_vk.b_src_y);
        vk_free_buf(&g_vk.b_src_u);
        vk_free_buf(&g_vk.b_src_v);
        vk_free_buf(&g_vk.b_dst_0);
        vk_free_buf(&g_vk.b_dst_1);
        vk_free_buf(&g_vk.b_dst_2);
        vk_free_buf(&g_vk.b_rb_0);
        vk_free_buf(&g_vk.b_rb_1);
        vk_free_buf(&g_vk.b_rb_2);
        vk_free_buf(&g_vk.b_tmp_rgb);
        vk_free_buf(&g_vk.b_ubo);
        if (g_vk.fence) g_vk.vkDestroyFence(g_vk.device, g_vk.fence, NULL);
        if (g_vk.cmd_pool) g_vk.vkDestroyCommandPool(g_vk.device, g_vk.cmd_pool, NULL);
        if (g_vk.ds_pool) g_vk.vkDestroyDescriptorPool(g_vk.device, g_vk.ds_pool, NULL);
        if (g_vk.pipe_noscale) g_vk.vkDestroyPipeline(g_vk.device, g_vk.pipe_noscale, NULL);
        if (g_vk.pipe_hscale) g_vk.vkDestroyPipeline(g_vk.device, g_vk.pipe_hscale, NULL);
        if (g_vk.pipe_vscale) g_vk.vkDestroyPipeline(g_vk.device, g_vk.pipe_vscale, NULL);
        if (g_vk.pipe_layout) g_vk.vkDestroyPipelineLayout(g_vk.device, g_vk.pipe_layout, NULL);
        if (g_vk.ds_layout) g_vk.vkDestroyDescriptorSetLayout(g_vk.device, g_vk.ds_layout, NULL);
        g_vk.vkDestroyDevice(g_vk.device, NULL);
        g_vk.device = NULL;
    }
    if (g_vk.instance) {
        g_vk.vkDestroyInstance(g_vk.instance, NULL);
        g_vk.instance = NULL;
    }
    g_vk.fence = VK_NULL_HANDLE;
    g_vk.cmd_pool = VK_NULL_HANDLE;
    g_vk.ds_pool = VK_NULL_HANDLE;
    g_vk.pipe_noscale = VK_NULL_HANDLE;
    g_vk.pipe_hscale = VK_NULL_HANDLE;
    g_vk.pipe_vscale = VK_NULL_HANDLE;
    g_vk.pipe_layout = VK_NULL_HANDLE;
    g_vk.ds_layout = VK_NULL_HANDLE;
    g_vk.initialized = 0;
}

static void vk_bind_7(
    VkDescriptorSet ds,
    VkBuffer b0, VkBuffer b1, VkBuffer b2,
    VkBuffer b3, VkBuffer b4, VkBuffer b5,
    VkBuffer ubo
) {
    VkDescriptorBufferInfo bi[7] = {
        { b0, 0, VK_WHOLE_SIZE }, { b1, 0, VK_WHOLE_SIZE }, { b2, 0, VK_WHOLE_SIZE },
        { b3, 0, VK_WHOLE_SIZE }, { b4, 0, VK_WHOLE_SIZE }, { b5, 0, VK_WHOLE_SIZE },
        { ubo, 0, sizeof(PhxVkUboParams) },
    };
    VkWriteDescriptorSet wr[7];
    memset(wr, 0, sizeof(wr));
    for (uint32_t i = 0; i < 7; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = (i < 6) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    g_vk.vkUpdateDescriptorSets(g_vk.device, 7, wr, 0, NULL);
}

int32_t phx_vk_exec_video_plan_host(
    const PhxGpuVideoPlan* plan,
    const uint8_t* src_y, int32_t src_y_stride,
    const uint8_t* src_u, int32_t src_u_stride,
    const uint8_t* src_v, int32_t src_v_stride,
    uint8_t* dst_p0, int32_t dst_s0,
    uint8_t* dst_p1, int32_t dst_s1,
    uint8_t* dst_p2, int32_t dst_s2,
    int32_t vram_iters
) {
    if (!plan || !src_y || !src_u || !src_v || !dst_p0) return PHX_PAL_ERR_INVALID;
    if (!g_vk.initialized && phx_vk_init() != PHX_PAL_OK) return PHX_PAL_ERR_IO;
    if (vram_iters < 1) vram_iters = 1;

    int32_t sw = plan->src_w, sh = plan->src_h;
    int32_t dw = plan->dst_w, dh = plan->dst_h;
    int32_t crop_w = plan->crop_w > 0 ? plan->crop_w : sw;
    int32_t crop_h = plan->crop_h > 0 ? plan->crop_h : sh;
    int32_t uv_h = sh >> 1;
    int32_t duv_h = dh >> 1;

    /* Align strides to multiple of 4 bytes inside Vulkan staging buffers for packed uint32 access. */
    int32_t sy_s = (sw + 3) & ~3;
    int32_t suv_s = ((sw >> 1) + 3) & ~3;
    /* PIX_YUV420P=1, PIX_RGB24=2, PIX_RGBA=3 */
    int32_t is_rgba_out = (plan->out_pix_fmt == 2 || plan->out_pix_fmt == 3);
    int32_t d0_s = is_rgba_out ? (dw * 4) : ((dw + 7) & ~7);
    int32_t d1_s = is_rgba_out ? 16 : (((dw >> 1) + 3) & ~3);

    VkDeviceSize sy_bytes = (VkDeviceSize)sy_s * (VkDeviceSize)sh;
    VkDeviceSize suv_bytes = (VkDeviceSize)suv_s * (VkDeviceSize)uv_h;
    VkDeviceSize d0_bytes = (VkDeviceSize)d0_s * (VkDeviceSize)dh;
    VkDeviceSize d1_bytes = is_rgba_out ? 64u : ((VkDeviceSize)d1_s * (VkDeviceSize)duv_h);

    if (!vk_ensure_buf(&g_vk.b_src_y, sy_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) ||
        !vk_ensure_buf(&g_vk.b_src_u, suv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) ||
        !vk_ensure_buf(&g_vk.b_src_v, suv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) ||
        !vk_ensure_buf(&g_vk.b_dst_0, d0_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0) ||
        !vk_ensure_buf(&g_vk.b_dst_1, d1_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0) ||
        !vk_ensure_buf(&g_vk.b_dst_2, d1_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0) ||
        !vk_ensure_buf(&g_vk.b_rb_0, d0_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 2) ||
        !vk_ensure_buf(&g_vk.b_rb_1, d1_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 2) ||
        !vk_ensure_buf(&g_vk.b_rb_2, d1_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 2)) {
        return PHX_PAL_ERR_IO;
    }

    if (plan->do_scale) {
        VkDeviceSize tmp_bytes = (VkDeviceSize)dw * (VkDeviceSize)crop_h * 16u; /* vec4 float */
        if (!vk_ensure_buf(&g_vk.b_tmp_rgb, tmp_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0)) {
            return PHX_PAL_ERR_IO;
        }
    }

    /* Copy input planes into host-coherent staging buffers. */
    uint8_t* m_y = (uint8_t*)g_vk.b_src_y.mapped;
    for (int32_t r = 0; r < sh; ++r) {
        memcpy(m_y + (size_t)r * (size_t)sy_s, src_y + (size_t)r * (size_t)src_y_stride, (size_t)sw);
    }
    uint8_t* m_u = (uint8_t*)g_vk.b_src_u.mapped;
    uint8_t* m_v = (uint8_t*)g_vk.b_src_v.mapped;
    for (int32_t r = 0; r < uv_h; ++r) {
        memcpy(m_u + (size_t)r * (size_t)suv_s, src_u + (size_t)r * (size_t)src_u_stride, (size_t)(sw >> 1));
        memcpy(m_v + (size_t)r * (size_t)suv_s, src_v + (size_t)r * (size_t)src_v_stride, (size_t)(sw >> 1));
    }

    PhxVkUboParams ubo = {0};
    ubo.src_w = sw; ubo.src_h = sh; ubo.src_y_stride = sy_s; ubo.src_uv_stride = suv_s;
    ubo.crop_x = plan->crop_x; ubo.crop_y = plan->crop_y; ubo.crop_w = crop_w; ubo.crop_h = crop_h;
    ubo.dst_w = dw; ubo.dst_h = dh; ubo.dst_s0 = d0_s; ubo.dst_s1 = d1_s;
    ubo.in_matrix = plan->in_matrix; ubo.in_range = plan->in_range;
    ubo.out_matrix = plan->out_matrix; ubo.out_range = plan->out_range;
    ubo.out_pix_fmt = is_rgba_out ? 2 : 0;
    ubo.filter_kind = plan->filter_kind;
    ubo.do_affine = plan->do_affine; ubo.do_clamp = plan->do_clamp; ubo.do_gamma = plan->do_gamma;
    ubo.clamp_min = plan->clamp_min; ubo.clamp_max = plan->clamp_max; ubo.gamma_exp = plan->gamma_exp;
    for (int k = 0; k < 4; ++k) {
        ubo.aff_r[k] = plan->m[k];
        ubo.aff_g[k] = plan->m[4 + k];
        ubo.aff_b[k] = plan->m[8 + k];
    }
    memcpy(g_vk.b_ubo.mapped, &ubo, sizeof(ubo));

    if (!plan->do_scale) {
        vk_bind_7(g_vk.ds_noscale, g_vk.b_src_y.buf, g_vk.b_src_u.buf, g_vk.b_src_v.buf,
                  g_vk.b_dst_0.buf, g_vk.b_dst_1.buf, g_vk.b_dst_2.buf, g_vk.b_ubo.buf);
    } else {
        vk_bind_7(g_vk.ds_hscale, g_vk.b_src_y.buf, g_vk.b_src_u.buf, g_vk.b_src_v.buf,
                  g_vk.b_tmp_rgb.buf, g_vk.b_dst_1.buf, g_vk.b_dst_2.buf, g_vk.b_ubo.buf);
        vk_bind_7(g_vk.ds_vscale, g_vk.b_tmp_rgb.buf, g_vk.b_src_u.buf, g_vk.b_src_v.buf,
                  g_vk.b_dst_0.buf, g_vk.b_dst_1.buf, g_vk.b_dst_2.buf, g_vk.b_ubo.buf);
    }

    g_vk.vkResetCommandBuffer(g_vk.cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {0};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    g_vk.vkBeginCommandBuffer(g_vk.cmd_buf, &cbbi);

    VkMemoryBarrier bar = {0};
    bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    uint32_t out_gx = is_rgba_out ? (uint32_t)((dw + 15) / 16) : (uint32_t)((((dw + 7) / 8) + 15) / 16);
    uint32_t out_gy = is_rgba_out ? (uint32_t)((dh + 15) / 16) : (uint32_t)((((dh + 1) / 2) + 15) / 16);

    for (int32_t it = 0; it < vram_iters; ++it) {
        if (!plan->do_scale) {
            g_vk.vkCmdBindPipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_noscale);
            g_vk.vkCmdBindDescriptorSets(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout, 0, 1, &g_vk.ds_noscale, 0, NULL);
            g_vk.vkCmdDispatch(g_vk.cmd_buf, out_gx, out_gy, 1);
        } else {
            uint32_t hgx = (uint32_t)((dw + 15) / 16);
            uint32_t hgy = (uint32_t)((crop_h + 15) / 16);
            g_vk.vkCmdBindPipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_hscale);
            g_vk.vkCmdBindDescriptorSets(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout, 0, 1, &g_vk.ds_hscale, 0, NULL);
            g_vk.vkCmdDispatch(g_vk.cmd_buf, hgx, hgy, 1);
            g_vk.vkCmdPipelineBarrier(
                g_vk.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &bar, 0, NULL, 0, NULL
            );
            g_vk.vkCmdBindPipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_vscale);
            g_vk.vkCmdBindDescriptorSets(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout, 0, 1, &g_vk.ds_vscale, 0, NULL);
            g_vk.vkCmdDispatch(g_vk.cmd_buf, out_gx, out_gy, 1);
        }
        if (it + 1 < vram_iters) {
            g_vk.vkCmdPipelineBarrier(
                g_vk.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &bar, 0, NULL, 0, NULL
            );
        }
    }

    /* DMA-copy final DEVICE_LOCAL compute output once into HOST_CACHED staging for fast CPU readback. */
    VkMemoryBarrier xfer_bar = {0};
    xfer_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    xfer_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    xfer_bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    g_vk.vkCmdPipelineBarrier(
        g_vk.cmd_buf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &xfer_bar, 0, NULL, 0, NULL
    );
    VkBufferCopy cp0 = { 0, 0, d0_bytes };
    g_vk.vkCmdCopyBuffer(g_vk.cmd_buf, g_vk.b_dst_0.buf, g_vk.b_rb_0.buf, 1, &cp0);
    if (!is_rgba_out) {
        VkBufferCopy cp1 = { 0, 0, d1_bytes };
        g_vk.vkCmdCopyBuffer(g_vk.cmd_buf, g_vk.b_dst_1.buf, g_vk.b_rb_1.buf, 1, &cp1);
        g_vk.vkCmdCopyBuffer(g_vk.cmd_buf, g_vk.b_dst_2.buf, g_vk.b_rb_2.buf, 1, &cp1);
    }

    g_vk.vkEndCommandBuffer(g_vk.cmd_buf);
    g_vk.vkResetFences(g_vk.device, 1, &g_vk.fence);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_vk.cmd_buf;
    if (g_vk.vkQueueSubmit(g_vk.queue, 1, &si, g_vk.fence) != VK_SUCCESS) {
        vk_set_err("vkQueueSubmit failed");
        return PHX_PAL_ERR_IO;
    }
    if (g_vk.vkWaitForFences(g_vk.device, 1, &g_vk.fence, 1, 10000000000ULL) != VK_SUCCESS) {
        vk_set_err("vkWaitForFences failed");
        return PHX_PAL_ERR_IO;
    }

    /* Copy output planes from HOST_CACHED staging to caller host frame. */
    const uint8_t* o0 = (const uint8_t*)g_vk.b_rb_0.mapped;
    if (plan->out_pix_fmt == 2) {
        /* Pack RGBA8 staging output into caller RGB24 stride. */
        for (int32_t r = 0; r < dh; ++r) {
            const uint8_t* sr = o0 + (size_t)r * (size_t)d0_s;
            uint8_t* dr = dst_p0 + (size_t)r * (size_t)dst_s0;
            for (int32_t x = 0; x < dw; ++x) {
                dr[x * 3 + 0] = sr[x * 4 + 0];
                dr[x * 3 + 1] = sr[x * 4 + 1];
                dr[x * 3 + 2] = sr[x * 4 + 2];
            }
        }
    } else if (plan->out_pix_fmt == 3) {
        for (int32_t r = 0; r < dh; ++r) {
            memcpy(dst_p0 + (size_t)r * (size_t)dst_s0, o0 + (size_t)r * (size_t)d0_s, (size_t)dw * 4u);
        }
    } else {
        for (int32_t r = 0; r < dh; ++r) {
            memcpy(dst_p0 + (size_t)r * (size_t)dst_s0, o0 + (size_t)r * (size_t)d0_s, (size_t)dw);
        }
        if (dst_p1 && dst_p2) {
            const uint8_t* o1 = (const uint8_t*)g_vk.b_rb_1.mapped;
            const uint8_t* o2 = (const uint8_t*)g_vk.b_rb_2.mapped;
            for (int32_t r = 0; r < duv_h; ++r) {
                memcpy(dst_p1 + (size_t)r * (size_t)dst_s1, o1 + (size_t)r * (size_t)d1_s, (size_t)(dw >> 1));
                memcpy(dst_p2 + (size_t)r * (size_t)dst_s2, o2 + (size_t)r * (size_t)d1_s, (size_t)(dw >> 1));
            }
        }
    }
    return PHX_PAL_OK;
}
