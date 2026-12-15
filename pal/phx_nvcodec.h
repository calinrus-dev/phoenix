#ifndef PHOENIX_NVCODEC_H
#define PHOENIX_NVCODEC_H

#include <stdint.h>
#include "phx_codecs.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phoenix Zero-Copy Hardware Video Codec Backend (NVDEC + NVENC over CUDA VRAM).
 * Loaded 100% dynamically via dlopen("libnvcuvid.so.1") + dlopen("libnvidia-encode.so.1"):
 * zero link-time GPU dependency, degrades cleanly on CPU-only hosts.
 */

#define PHX_HWCAP_NVDEC  (1u << 0)
#define PHX_HWCAP_NVENC  (1u << 1)

#define PHX_HW_CODEC_H264 1
#define PHX_HW_CODEC_HEVC 2
#define PHX_HW_CODEC_AV1  3

/* Borrowed NVDEC VRAM NV12 surface (must be unmapped via phx_nvdec_unmap_vram). */
typedef struct {
    uint64_t y_dev_ptr;
    uint64_t uv_dev_ptr;
    int32_t  pitch;
    int32_t  width;
    int32_t  height;
    int32_t  _pad;
    int64_t  pts;
} PhxNvDecFrame;

uint32_t phx_nvcodec_caps(void);
const char* phx_nvcodec_last_error(void);

/* -------------------- NVDEC Hardware Decoder (VRAM NV12 output) -------------------- */
void*   phx_nvdec_open(int32_t codec_id);
int32_t phx_nvdec_send(void* ctx, const uint8_t* data, uint32_t size, int64_t pts, int32_t eos);
int32_t phx_nvdec_map_vram(void* ctx, PhxNvDecFrame* out_frame);
void    phx_nvdec_unmap_vram(void* ctx, uint64_t y_dev_ptr);
void    phx_nvdec_close(void* ctx);

/* -------------------- NVENC Hardware Encoder (VRAM NV12 input) -------------------- */
void*    phx_nvenc_open(
    int32_t codec_id,
    int32_t width,
    int32_t height,
    int32_t fps_num,
    int32_t fps_den,
    int32_t bitrate_bps,
    int32_t keyint,
    int32_t preset
);
uint64_t phx_nvenc_input_y_dev(void* ctx);
uint64_t phx_nvenc_input_uv_dev(void* ctx);
int32_t  phx_nvenc_input_pitch(void* ctx);
int32_t  phx_nvenc_encode_vram(void* ctx, int64_t pts, PhxEncodedPacket* out_pkt);
int32_t  phx_nvenc_encode_host_yuv420(
    void* ctx,
    const uint8_t* y_ptr, int32_t y_stride,
    const uint8_t* u_ptr, int32_t u_stride,
    const uint8_t* v_ptr, int32_t v_stride,
    int64_t pts,
    PhxEncodedPacket* out_pkt
);
void     phx_nvenc_close(void* ctx);

#ifdef __cplusplus
}
#endif

#endif /* PHOENIX_NVCODEC_H */
