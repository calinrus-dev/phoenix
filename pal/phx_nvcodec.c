#define _POSIX_C_SOURCE 200809L

#include "phx_nvcodec.h"
#include "phx_gpu.h"
#include "phx_pal.h"

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal CUDA driver typedefs required by NVIDIA MIT Video Codec SDK headers. */
#define CUDA_VERSION 12000
#define CUDAAPI
typedef int      CUresult;
typedef void*              CUcontext;
typedef void*              CUstream;
typedef void*              CUarray;
typedef unsigned long long CUdeviceptr;
#define CUDA_SUCCESS 0

#include "third_party/nvidia/dynlink_nvcuvid.h"
#include "third_party/nvidia/nvEncodeAPI.h"

_Static_assert(sizeof(PhxNvDecFrame) == 40, "PhxNvDecFrame ABI size mismatch");
_Static_assert(offsetof(PhxNvDecFrame, uv_dev_ptr) == 8, "PhxNvDecFrame uv offset");
_Static_assert(offsetof(PhxNvDecFrame, pitch) == 16, "PhxNvDecFrame pitch offset");
_Static_assert(offsetof(PhxNvDecFrame, pts) == 32, "PhxNvDecFrame pts offset");

/* -------------------- Dynamic Loader State -------------------- */

typedef NVENCSTATUS (NVENCAPI *fn_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST*);
typedef NVENCSTATUS (NVENCAPI *fn_NvEncodeAPIGetMaxSupportedVersion)(uint32_t*);

typedef struct {
    int  probed;
    uint32_t caps;
    void* lib_cuvid;
    void* lib_nvenc;

    tcuvidCreateVideoParser*  cuvidCreateVideoParser;
    tcuvidParseVideoData*     cuvidParseVideoData;
    tcuvidDestroyVideoParser* cuvidDestroyVideoParser;
    tcuvidCreateDecoder*      cuvidCreateDecoder;
    tcuvidDestroyDecoder*     cuvidDestroyDecoder;
    tcuvidDecodePicture*      cuvidDecodePicture;
    tcuvidMapVideoFrame64*    cuvidMapVideoFrame64;
    tcuvidUnmapVideoFrame64*  cuvidUnmapVideoFrame64;

    fn_NvEncodeAPICreateInstance         NvEncodeAPICreateInstance;
    fn_NvEncodeAPIGetMaxSupportedVersion NvEncodeAPIGetMaxSupportedVersion;
    char last_err[512];
} PhxNvState;

static PhxNvState g_nv = {0};

static void nv_set_err(const char* msg) {
    if (!msg) return;
    snprintf(g_nv.last_err, sizeof(g_nv.last_err), "%s", msg);
}

const char* phx_nvcodec_last_error(void) {
    return g_nv.last_err;
}

uint32_t phx_nvcodec_caps(void) {
    if (g_nv.probed) return g_nv.caps;
    g_nv.probed = 1;
    g_nv.caps = 0u;

    PhxGpuInfo ginfo;
    if (phx_gpu_probe(&ginfo) != PHX_PAL_OK || !ginfo.available) {
        nv_set_err("No NVIDIA CUDA GPU available for NVDEC/NVENC");
        return 0u;
    }

    g_nv.lib_cuvid = dlopen("libnvcuvid.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_nv.lib_cuvid) g_nv.lib_cuvid = dlopen("libnvcuvid.so", RTLD_LAZY | RTLD_LOCAL);
    if (g_nv.lib_cuvid) {
        g_nv.cuvidCreateVideoParser = (tcuvidCreateVideoParser*)dlsym(g_nv.lib_cuvid, "cuvidCreateVideoParser");
        g_nv.cuvidParseVideoData = (tcuvidParseVideoData*)dlsym(g_nv.lib_cuvid, "cuvidParseVideoData");
        g_nv.cuvidDestroyVideoParser = (tcuvidDestroyVideoParser*)dlsym(g_nv.lib_cuvid, "cuvidDestroyVideoParser");
        g_nv.cuvidCreateDecoder = (tcuvidCreateDecoder*)dlsym(g_nv.lib_cuvid, "cuvidCreateDecoder");
        g_nv.cuvidDestroyDecoder = (tcuvidDestroyDecoder*)dlsym(g_nv.lib_cuvid, "cuvidDestroyDecoder");
        g_nv.cuvidDecodePicture = (tcuvidDecodePicture*)dlsym(g_nv.lib_cuvid, "cuvidDecodePicture");
        g_nv.cuvidMapVideoFrame64 = (tcuvidMapVideoFrame64*)dlsym(g_nv.lib_cuvid, "cuvidMapVideoFrame64");
        g_nv.cuvidUnmapVideoFrame64 = (tcuvidUnmapVideoFrame64*)dlsym(g_nv.lib_cuvid, "cuvidUnmapVideoFrame64");
        if (g_nv.cuvidCreateVideoParser && g_nv.cuvidParseVideoData && g_nv.cuvidCreateDecoder &&
            g_nv.cuvidDecodePicture && g_nv.cuvidMapVideoFrame64 && g_nv.cuvidUnmapVideoFrame64) {
            g_nv.caps |= PHX_HWCAP_NVDEC;
        }
    }

    g_nv.lib_nvenc = dlopen("libnvidia-encode.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_nv.lib_nvenc) g_nv.lib_nvenc = dlopen("libnvidia-encode.so", RTLD_LAZY | RTLD_LOCAL);
    if (g_nv.lib_nvenc) {
        g_nv.NvEncodeAPICreateInstance = (fn_NvEncodeAPICreateInstance)dlsym(g_nv.lib_nvenc, "NvEncodeAPICreateInstance");
        g_nv.NvEncodeAPIGetMaxSupportedVersion = (fn_NvEncodeAPIGetMaxSupportedVersion)dlsym(g_nv.lib_nvenc, "NvEncodeAPIGetMaxSupportedVersion");
        if (g_nv.NvEncodeAPICreateInstance && g_nv.NvEncodeAPIGetMaxSupportedVersion) {
            uint32_t max_ver = 0;
            if (g_nv.NvEncodeAPIGetMaxSupportedVersion(&max_ver) == NV_ENC_SUCCESS) {
                uint32_t drv_maj = max_ver >> 4;
                if (drv_maj >= 12u) {
                    g_nv.caps |= PHX_HWCAP_NVENC;
                }
            }
        }
    }
    return g_nv.caps;
}

/* ==================== NVDEC Hardware Decoder (VRAM NV12) ==================== */

#define PHX_NVDEC_RING 64

typedef struct {
    CUvideoparser       parser;
    CUvideodecoder      decoder;
    int32_t             width;
    int32_t             height;
    int32_t             surface_h;
    int32_t             failed;
    CUVIDPARSERDISPINFO disp_ring[PHX_NVDEC_RING];
    int32_t             disp_head;
    int32_t             disp_tail;
    int32_t             disp_count;
} PhxNvDec;

static int CUDAAPI nvdec_seq_cb(void* user_data, CUVIDEOFORMAT* fmt) {
    PhxNvDec* st = (PhxNvDec*)user_data;
    if (!st || !fmt) return 0;

    int32_t w = (int32_t)(fmt->display_area.right - fmt->display_area.left);
    int32_t h = (int32_t)(fmt->display_area.bottom - fmt->display_area.top);
    if (w <= 0) w = (int32_t)fmt->coded_width;
    if (h <= 0) h = (int32_t)fmt->coded_height;

    unsigned long num_surf = (unsigned long)(fmt->min_num_decode_surfaces > 0 ? fmt->min_num_decode_surfaces : 8) + 4ul;
    if (st->decoder && st->width == w && st->height == h) {
        return (int)num_surf;
    }
    if (st->decoder) {
        g_nv.cuvidDestroyDecoder(st->decoder);
        st->decoder = NULL;
    }

    CUVIDDECODECREATEINFO ci;
    memset(&ci, 0, sizeof(ci));
    ci.CodecType = fmt->codec;
    ci.ChromaFormat = fmt->chroma_format;
    ci.OutputFormat = cudaVideoSurfaceFormat_NV12;
    ci.bitDepthMinus8 = fmt->bit_depth_luma_minus8;
    ci.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    ci.ulNumOutputSurfaces = 4;
    ci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    ci.ulNumDecodeSurfaces = num_surf;
    ci.ulWidth = fmt->coded_width;
    ci.ulHeight = fmt->coded_height;
    ci.ulMaxWidth = fmt->coded_width;
    ci.ulMaxHeight = fmt->coded_height;
    ci.ulTargetWidth = (unsigned long)w;
    ci.ulTargetHeight = (unsigned long)h;
    ci.display_area.left = (short)fmt->display_area.left;
    ci.display_area.top = (short)fmt->display_area.top;
    ci.display_area.right = (short)fmt->display_area.right;
    ci.display_area.bottom = (short)fmt->display_area.bottom;

    CUresult r = g_nv.cuvidCreateDecoder(&st->decoder, &ci);
    if (r != CUDA_SUCCESS) {
        snprintf(g_nv.last_err, sizeof(g_nv.last_err), "cuvidCreateDecoder failed (code=%d)", r);
        st->failed = 1;
        return 0;
    }
    st->width = w;
    st->height = h;
    st->surface_h = h;
    return (int)num_surf;
}

static int CUDAAPI nvdec_decode_cb(void* user_data, CUVIDPICPARAMS* pic) {
    PhxNvDec* st = (PhxNvDec*)user_data;
    if (!st || !st->decoder || !pic) return 0;
    CUresult r = g_nv.cuvidDecodePicture(st->decoder, pic);
    if (r != CUDA_SUCCESS) {
        snprintf(g_nv.last_err, sizeof(g_nv.last_err), "cuvidDecodePicture failed (code=%d)", r);
        st->failed = 1;
        return 0;
    }
    return 1;
}

static int CUDAAPI nvdec_disp_cb(void* user_data, CUVIDPARSERDISPINFO* disp) {
    PhxNvDec* st = (PhxNvDec*)user_data;
    if (!st || !disp) return 1;
    if (st->disp_count < PHX_NVDEC_RING) {
        st->disp_ring[st->disp_tail] = *disp;
        st->disp_tail = (st->disp_tail + 1) % PHX_NVDEC_RING;
        st->disp_count += 1;
    }
    return 1;
}

void* phx_nvdec_open(int32_t codec_id) {
    if ((phx_nvcodec_caps() & PHX_HWCAP_NVDEC) == 0u) return NULL;
    if (!phx_gpu_get_cuda_context()) return NULL;

    cudaVideoCodec c_codec = cudaVideoCodec_H264;
    if (codec_id == PHX_HW_CODEC_HEVC) c_codec = cudaVideoCodec_HEVC;
    else if (codec_id == PHX_HW_CODEC_AV1) c_codec = cudaVideoCodec_AV1;

    PhxNvDec* st = (PhxNvDec*)calloc(1, sizeof(PhxNvDec));
    if (!st) return NULL;

    CUVIDPARSERPARAMS pp;
    memset(&pp, 0, sizeof(pp));
    pp.CodecType = c_codec;
    pp.ulMaxNumDecodeSurfaces = 20;
    pp.ulMaxDisplayDelay = 2;
    pp.pUserData = st;
    pp.pfnSequenceCallback = nvdec_seq_cb;
    pp.pfnDecodePicture = nvdec_decode_cb;
    pp.pfnDisplayPicture = nvdec_disp_cb;

    CUresult r = g_nv.cuvidCreateVideoParser(&st->parser, &pp);
    if (r != CUDA_SUCCESS) {
        snprintf(g_nv.last_err, sizeof(g_nv.last_err), "cuvidCreateVideoParser failed (code=%d)", r);
        free(st);
        return NULL;
    }
    return st;
}

int32_t phx_nvdec_send(void* ctx, const uint8_t* data, uint32_t size, int64_t pts, int32_t eos) {
    if (!ctx) return PHX_CODEC_ERR;
    PhxNvDec* st = (PhxNvDec*)ctx;
    phx_gpu_get_cuda_context();

    CUVIDSOURCEDATAPACKET pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.payload = data;
    pkt.payload_size = size;
    pkt.timestamp = (CUvideotimestamp)pts;
    pkt.flags = eos ? CUVID_PKT_ENDOFSTREAM : CUVID_PKT_TIMESTAMP;

    CUresult r = g_nv.cuvidParseVideoData(st->parser, &pkt);
    if (r != CUDA_SUCCESS || st->failed) {
        return PHX_CODEC_ERR;
    }
    return PHX_CODEC_OK;
}

int32_t phx_nvdec_map_vram(void* ctx, PhxNvDecFrame* out_frame) {
    if (!ctx || !out_frame) return PHX_CODEC_ERR;
    PhxNvDec* st = (PhxNvDec*)ctx;
    if (st->disp_count <= 0 || !st->decoder) return PHX_CODEC_AGAIN;

    CUVIDPARSERDISPINFO disp = st->disp_ring[st->disp_head];
    st->disp_head = (st->disp_head + 1) % PHX_NVDEC_RING;
    st->disp_count -= 1;

    CUVIDPROCPARAMS proc;
    memset(&proc, 0, sizeof(proc));
    proc.progressive_frame = disp.progressive_frame;
    proc.second_field = 0;
    proc.top_field_first = disp.top_field_first;
    proc.output_stream = (CUstream)phx_gpu_get_cuda_stream();

    CUdeviceptr dev_ptr = 0;
    unsigned int pitch = 0;
    CUresult r = g_nv.cuvidMapVideoFrame64(st->decoder, disp.picture_index, &dev_ptr, &pitch, &proc);
    if (r != CUDA_SUCCESS) {
        snprintf(g_nv.last_err, sizeof(g_nv.last_err), "cuvidMapVideoFrame64 failed (code=%d)", r);
        return PHX_CODEC_ERR;
    }
    out_frame->y_dev_ptr = (uint64_t)dev_ptr;
    out_frame->uv_dev_ptr = (uint64_t)dev_ptr + (uint64_t)pitch * (uint64_t)st->surface_h;
    out_frame->pitch = (int32_t)pitch;
    out_frame->width = st->width;
    out_frame->height = st->height;
    out_frame->_pad = 0;
    out_frame->pts = (int64_t)disp.timestamp;
    return PHX_CODEC_OK;
}

void phx_nvdec_unmap_vram(void* ctx, uint64_t y_dev_ptr) {
    if (!ctx || y_dev_ptr == 0u) return;
    PhxNvDec* st = (PhxNvDec*)ctx;
    if (st->decoder) {
        g_nv.cuvidUnmapVideoFrame64(st->decoder, (CUdeviceptr)y_dev_ptr);
    }
}

void phx_nvdec_close(void* ctx) {
    if (!ctx) return;
    PhxNvDec* st = (PhxNvDec*)ctx;
    phx_gpu_get_cuda_context();
    if (st->parser) g_nv.cuvidDestroyVideoParser(st->parser);
    if (st->decoder) g_nv.cuvidDestroyDecoder(st->decoder);
    free(st);
}

/* ==================== NVENC Hardware Encoder (VRAM NV12) ==================== */

typedef struct {
    NV_ENCODE_API_FUNCTION_LIST api;
    void*           enc;
    int32_t         width;
    int32_t         height;
    int32_t         pitch;
    void*           nv12_gpu_buf;
    NV_ENC_REGISTERED_PTR reg_res;
    NV_ENC_OUTPUT_PTR     bs_buf;
    void*           host_yuv_gpu_buf;
    uint8_t*        pkt_buf;
    uint32_t        pkt_cap;
} PhxNvEnc;

static GUID pick_nvenc_preset(int32_t preset) {
    if (preset <= 1) return NV_ENC_PRESET_P1_GUID;
    if (preset == 2) return NV_ENC_PRESET_P2_GUID;
    if (preset == 3) return NV_ENC_PRESET_P3_GUID;
    if (preset == 4) return NV_ENC_PRESET_P4_GUID;
    if (preset == 5) return NV_ENC_PRESET_P5_GUID;
    if (preset == 6) return NV_ENC_PRESET_P6_GUID;
    return NV_ENC_PRESET_P4_GUID;
}

void* phx_nvenc_open(
    int32_t codec_id,
    int32_t width,
    int32_t height,
    int32_t fps_num,
    int32_t fps_den,
    int32_t bitrate_bps,
    int32_t keyint,
    int32_t preset
) {
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) return NULL;
    if ((phx_nvcodec_caps() & PHX_HWCAP_NVENC) == 0u) return NULL;
    void* cu_ctx = phx_gpu_get_cuda_context();
    if (!cu_ctx) return NULL;

    PhxNvEnc* st = (PhxNvEnc*)calloc(1, sizeof(PhxNvEnc));
    if (!st) return NULL;
    st->width = width;
    st->height = height;
    st->pitch = (width + 255) & ~255;

    st->api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    if (g_nv.NvEncodeAPICreateInstance(&st->api) != NV_ENC_SUCCESS) {
        nv_set_err("NvEncodeAPICreateInstance failed");
        free(st);
        return NULL;
    }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open_p;
    memset(&open_p, 0, sizeof(open_p));
    open_p.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open_p.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    open_p.device = cu_ctx;
    open_p.apiVersion = NVENCAPI_VERSION;
    if (st->api.nvEncOpenEncodeSessionEx(&open_p, &st->enc) != NV_ENC_SUCCESS || !st->enc) {
        nv_set_err("nvEncOpenEncodeSessionEx failed");
        free(st);
        return NULL;
    }

    GUID codec_guid = (codec_id == PHX_HW_CODEC_HEVC) ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
    GUID preset_guid = pick_nvenc_preset(preset);

    NV_ENC_PRESET_CONFIG preset_cfg;
    memset(&preset_cfg, 0, sizeof(preset_cfg));
    preset_cfg.version = NV_ENC_PRESET_CONFIG_VER;
    preset_cfg.presetCfg.version = NV_ENC_CONFIG_VER;
    if (st->api.nvEncGetEncodePresetConfigEx(
            st->enc, codec_guid, preset_guid, NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset_cfg
        ) != NV_ENC_SUCCESS) {
        nv_set_err("nvEncGetEncodePresetConfigEx failed");
        st->api.nvEncDestroyEncoder(st->enc);
        free(st);
        return NULL;
    }

    NV_ENC_CONFIG enc_cfg = preset_cfg.presetCfg;
    enc_cfg.version = NV_ENC_CONFIG_VER;
    uint32_t gop = (uint32_t)(keyint > 0 ? keyint : 60);
    uint32_t br = (uint32_t)(bitrate_bps > 0 ? bitrate_bps : 4000000);
    enc_cfg.gopLength = gop;
    enc_cfg.frameIntervalP = 1; /* IPPP low-latency: exact monotonic PTS==DTS */
    enc_cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
    enc_cfg.rcParams.averageBitRate = br;
    enc_cfg.rcParams.maxBitRate = br * 2u;
    if (codec_id == PHX_HW_CODEC_HEVC) {
        enc_cfg.encodeCodecConfig.hevcConfig.idrPeriod = gop;
        enc_cfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;
    } else {
        enc_cfg.encodeCodecConfig.h264Config.idrPeriod = gop;
        enc_cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
    }

    NV_ENC_INITIALIZE_PARAMS init_p;
    memset(&init_p, 0, sizeof(init_p));
    init_p.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init_p.encodeGUID = codec_guid;
    init_p.presetGUID = preset_guid;
    init_p.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    init_p.encodeWidth = (uint32_t)width;
    init_p.encodeHeight = (uint32_t)height;
    init_p.darWidth = (uint32_t)width;
    init_p.darHeight = (uint32_t)height;
    init_p.frameRateNum = (uint32_t)(fps_num > 0 ? fps_num : 30);
    init_p.frameRateDen = (uint32_t)(fps_den > 0 ? fps_den : 1);
    init_p.enablePTD = 1;
    init_p.encodeConfig = &enc_cfg;

    NVENCSTATUS st_init = st->api.nvEncInitializeEncoder(st->enc, &init_p);
    if (st_init != NV_ENC_SUCCESS) {
        snprintf(g_nv.last_err, sizeof(g_nv.last_err), "nvEncInitializeEncoder failed (status=%d)", (int)st_init);
        st->api.nvEncDestroyEncoder(st->enc);
        free(st);
        return NULL;
    }

    /* Allocate persistent NV12 VRAM input surface registered with NVENC (zero-copy!). */
    uint64_t nv12_bytes = (uint64_t)st->pitch * (uint64_t)height * 3u / 2u;
    st->nv12_gpu_buf = phx_gpu_buf_alloc(nv12_bytes);
    if (!st->nv12_gpu_buf) {
        st->api.nvEncDestroyEncoder(st->enc);
        free(st);
        return NULL;
    }

    NV_ENC_REGISTER_RESOURCE reg;
    memset(&reg, 0, sizeof(reg));
    reg.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width = (uint32_t)width;
    reg.height = (uint32_t)height;
    reg.pitch = (uint32_t)st->pitch;
    reg.resourceToRegister = (void*)(uintptr_t)phx_gpu_buf_device_ptr(st->nv12_gpu_buf);
    reg.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    reg.bufferUsage = NV_ENC_INPUT_IMAGE;
    if (st->api.nvEncRegisterResource(st->enc, &reg) != NV_ENC_SUCCESS) {
        nv_set_err("nvEncRegisterResource failed");
        phx_gpu_buf_release(st->nv12_gpu_buf);
        st->api.nvEncDestroyEncoder(st->enc);
        free(st);
        return NULL;
    }
    st->reg_res = reg.registeredResource;

    NV_ENC_CREATE_BITSTREAM_BUFFER bs;
    memset(&bs, 0, sizeof(bs));
    bs.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    if (st->api.nvEncCreateBitstreamBuffer(st->enc, &bs) != NV_ENC_SUCCESS) {
        nv_set_err("nvEncCreateBitstreamBuffer failed");
        st->api.nvEncUnregisterResource(st->enc, st->reg_res);
        phx_gpu_buf_release(st->nv12_gpu_buf);
        st->api.nvEncDestroyEncoder(st->enc);
        free(st);
        return NULL;
    }
    st->bs_buf = bs.bitstreamBuffer;
    return st;
}

uint64_t phx_nvenc_input_y_dev(void* ctx) {
    if (!ctx) return 0u;
    PhxNvEnc* st = (PhxNvEnc*)ctx;
    return phx_gpu_buf_device_ptr(st->nv12_gpu_buf);
}

uint64_t phx_nvenc_input_uv_dev(void* ctx) {
    if (!ctx) return 0u;
    PhxNvEnc* st = (PhxNvEnc*)ctx;
    return phx_gpu_buf_device_ptr(st->nv12_gpu_buf) + (uint64_t)st->pitch * (uint64_t)st->height;
}

int32_t phx_nvenc_input_pitch(void* ctx) {
    return ctx ? ((PhxNvEnc*)ctx)->pitch : 0;
}

int32_t phx_nvenc_encode_vram(void* ctx, int64_t pts, PhxEncodedPacket* out_pkt) {
    if (!ctx || !out_pkt) return PHX_CODEC_ERR;
    PhxNvEnc* st = (PhxNvEnc*)ctx;
    phx_gpu_sync();

    NV_ENC_MAP_INPUT_RESOURCE map;
    memset(&map, 0, sizeof(map));
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = st->reg_res;
    if (st->api.nvEncMapInputResource(st->enc, &map) != NV_ENC_SUCCESS) {
        nv_set_err("nvEncMapInputResource failed");
        return PHX_CODEC_ERR;
    }

    NV_ENC_PIC_PARAMS pic;
    memset(&pic, 0, sizeof(pic));
    pic.version = NV_ENC_PIC_PARAMS_VER;
    pic.inputWidth = (uint32_t)st->width;
    pic.inputHeight = (uint32_t)st->height;
    pic.inputPitch = (uint32_t)st->pitch;
    pic.inputBuffer = map.mappedResource;
    pic.outputBitstream = st->bs_buf;
    pic.bufferFmt = map.mappedBufferFmt;
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.inputTimeStamp = (uint64_t)pts;
    if (pts == 0) {
        pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    }

    NVENCSTATUS er = st->api.nvEncEncodePicture(st->enc, &pic);
    if (er == NV_ENC_ERR_NEED_MORE_INPUT) {
        st->api.nvEncUnmapInputResource(st->enc, map.mappedResource);
        return PHX_CODEC_AGAIN;
    }
    if (er != NV_ENC_SUCCESS) {
        snprintf(g_nv.last_err, sizeof(g_nv.last_err), "nvEncEncodePicture failed (status=%d)", (int)er);
        st->api.nvEncUnmapInputResource(st->enc, map.mappedResource);
        return PHX_CODEC_ERR;
    }

    NV_ENC_LOCK_BITSTREAM lock;
    memset(&lock, 0, sizeof(lock));
    lock.version = NV_ENC_LOCK_BITSTREAM_VER;
    lock.outputBitstream = st->bs_buf;
    if (st->api.nvEncLockBitstream(st->enc, &lock) != NV_ENC_SUCCESS) {
        st->api.nvEncUnmapInputResource(st->enc, map.mappedResource);
        return PHX_CODEC_ERR;
    }

    uint32_t sz = lock.bitstreamSizeInBytes;
    if (sz > st->pkt_cap) {
        uint8_t* fresh = (uint8_t*)realloc(st->pkt_buf, (size_t)sz);
        if (!fresh) {
            st->api.nvEncUnlockBitstream(st->enc, st->bs_buf);
            st->api.nvEncUnmapInputResource(st->enc, map.mappedResource);
            return PHX_CODEC_ERR;
        }
        st->pkt_buf = fresh;
        st->pkt_cap = sz;
    }
    if (sz > 0 && lock.bitstreamBufferPtr) {
        memcpy(st->pkt_buf, lock.bitstreamBufferPtr, sz);
    }

    out_pkt->data = st->pkt_buf;
    out_pkt->size = sz;
    out_pkt->pts = (int64_t)lock.outputTimeStamp;
    out_pkt->dts = (int64_t)lock.outputTimeStamp;
    out_pkt->is_keyframe = (lock.pictureType == NV_ENC_PIC_TYPE_IDR || lock.pictureType == NV_ENC_PIC_TYPE_I) ? 1u : 0u;

    st->api.nvEncUnlockBitstream(st->enc, st->bs_buf);
    st->api.nvEncUnmapInputResource(st->enc, map.mappedResource);
    return PHX_CODEC_OK;
}

int32_t phx_nvenc_encode_host_yuv420(
    void* ctx,
    const uint8_t* y_ptr, int32_t y_stride,
    const uint8_t* u_ptr, int32_t u_stride,
    const uint8_t* v_ptr, int32_t v_stride,
    int64_t pts,
    PhxEncodedPacket* out_pkt
) {
    if (!ctx || !y_ptr || !u_ptr || !v_ptr || !out_pkt) return PHX_CODEC_ERR;
    PhxNvEnc* st = (PhxNvEnc*)ctx;
    int32_t w = st->width, h = st->height;
    int32_t cw = w / 2, ch = h / 2;
    uint64_t y_bytes = (uint64_t)y_stride * (uint64_t)h;
    uint64_t u_bytes = (uint64_t)u_stride * (uint64_t)ch;
    uint64_t v_bytes = (uint64_t)v_stride * (uint64_t)ch;
    uint64_t total = y_bytes + u_bytes + v_bytes;

    if (!st->host_yuv_gpu_buf || phx_gpu_buf_size(st->host_yuv_gpu_buf) < total) {
        if (st->host_yuv_gpu_buf) phx_gpu_buf_release(st->host_yuv_gpu_buf);
        st->host_yuv_gpu_buf = phx_gpu_buf_alloc(total);
        if (!st->host_yuv_gpu_buf) return PHX_CODEC_ERR;
    }
    if (phx_gpu_memcpy_h2d(st->host_yuv_gpu_buf, 0u, y_ptr, y_bytes) != PHX_PAL_OK ||
        phx_gpu_memcpy_h2d(st->host_yuv_gpu_buf, y_bytes, u_ptr, u_bytes) != PHX_PAL_OK ||
        phx_gpu_memcpy_h2d(st->host_yuv_gpu_buf, y_bytes + u_bytes, v_ptr, v_bytes) != PHX_PAL_OK) {
        return PHX_CODEC_ERR;
    }
    uint64_t base = phx_gpu_buf_device_ptr(st->host_yuv_gpu_buf);
    if (phx_gpu_yuv420_to_nv12(
            base, y_stride, base + y_bytes, u_stride, base + y_bytes + u_bytes, v_stride,
            phx_nvenc_input_y_dev(st), phx_nvenc_input_uv_dev(st), st->pitch, w, h
        ) != PHX_PAL_OK) {
        return PHX_CODEC_ERR;
    }
    (void)cw;
    return phx_nvenc_encode_vram(st, pts, out_pkt);
}

void phx_nvenc_close(void* ctx) {
    if (!ctx) return;
    PhxNvEnc* st = (PhxNvEnc*)ctx;
    if (st->enc) {
        NV_ENC_PIC_PARAMS eos;
        memset(&eos, 0, sizeof(eos));
        eos.version = NV_ENC_PIC_PARAMS_VER;
        eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
        st->api.nvEncEncodePicture(st->enc, &eos);

        if (st->bs_buf) st->api.nvEncDestroyBitstreamBuffer(st->enc, st->bs_buf);
        if (st->reg_res) st->api.nvEncUnregisterResource(st->enc, st->reg_res);
        st->api.nvEncDestroyEncoder(st->enc);
    }
    if (st->nv12_gpu_buf) phx_gpu_buf_release(st->nv12_gpu_buf);
    if (st->host_yuv_gpu_buf) phx_gpu_buf_release(st->host_yuv_gpu_buf);
    free(st->pkt_buf);
    free(st);
}
