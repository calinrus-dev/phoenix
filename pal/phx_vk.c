#define _POSIX_C_SOURCE 200809L

#include "phx_vk.h"
#include "phx_pal.h"
#include "phx_vk_runtime.h"
#include "phx_vk_spv.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
