#ifndef PHOENIX_CODECS_H
#define PHOENIX_CODECS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phoenix C11 Clean-Room Codec Backends (BSD-2 / BSD-3 licensed only; zero libav*).
 * Backends compiled conditionally via pkg-config:
 *   - AV1 decode:   libdav1d     (PHX_HAVE_DAV1D)
 *   - AV1 encode:   libSvtAv1Enc (PHX_HAVE_SVTAV1)
 *   - H.264 dec/enc: libopenh264 (PHX_HAVE_OPENH264)
 *   - Opus dec/enc: libopus      (PHX_HAVE_OPUS)
 */

#define PHX_CODEC_OK        0
#define PHX_CODEC_AGAIN     1
#define PHX_CODEC_EOF       2
#define PHX_CODEC_ERR      -1
#define PHX_CODEC_UNAVAIL  -2

/* Capability bitmask returned by phx_codec_caps(). */
#define PHX_CAP_DAV1D     (1u << 0)
#define PHX_CAP_SVTAV1    (1u << 1)
#define PHX_CAP_OPENH264  (1u << 2)
#define PHX_CAP_OPUS      (1u << 3)
#define PHX_CAP_FLAC      (1u << 4)

uint32_t phx_codec_caps(void);

/* Decoded YUV420p video picture view (borrowed until next call or unref). */
typedef struct {
    int32_t        width;
    int32_t        height;
    int32_t        bit_depth;
    int32_t        color_matrix;   /* Phx MATRIX_* */
    int32_t        color_range;    /* Phx RANGE_* */
    int64_t        pts;
    int32_t        y_stride;
    int32_t        u_stride;
    int32_t        v_stride;
    const uint8_t* y_ptr;
    const uint8_t* u_ptr;
    const uint8_t* v_ptr;
} PhxDecodedVideoFrame;

/* Encoded bitstream packet view (valid until next encoder call or close). */
typedef struct {
    const uint8_t* data;
    uint32_t       size;
    int64_t        pts;
    int64_t        dts;
    uint32_t       is_keyframe;
} PhxEncodedPacket;

/* -------------------- AV1 Decoder (dav1d) -------------------- */
void*   phx_av1dec_open(int32_t threads);
int32_t phx_av1dec_send(void* ctx, const uint8_t* data, uint32_t size, int64_t pts);
int32_t phx_av1dec_receive(void* ctx, PhxDecodedVideoFrame* out_frame);
void    phx_av1dec_close(void* ctx);

/* -------------------- AV1 Encoder (SVT-AV1) -------------------- */
void*   phx_av1enc_open(
    int32_t width,
    int32_t height,
    int32_t fps_num,
    int32_t fps_den,
    int32_t preset,
    int32_t crf,
    int32_t keyint,
    int32_t threads,
    int32_t color_matrix,
    int32_t color_range
);
int32_t phx_av1enc_header(void* ctx, const uint8_t** out_data, uint32_t* out_size);
int32_t phx_av1enc_send(
    void* ctx,
    const uint8_t* y_ptr, int32_t y_stride,
    const uint8_t* u_ptr, int32_t u_stride,
    const uint8_t* v_ptr, int32_t v_stride,
    int64_t pts
);
int32_t phx_av1enc_flush(void* ctx);
int32_t phx_av1enc_receive(void* ctx, int32_t draining, PhxEncodedPacket* out_pkt);
void    phx_av1enc_close(void* ctx);

/* -------------------- H.264 Decoder (OpenH264) -------------------- */
void*   phx_h264dec_open(int32_t threads);
int32_t phx_h264dec_decode(
    void* ctx,
    const uint8_t* annexb_data,
    uint32_t size,
    int64_t pts,
    PhxDecodedVideoFrame* out_frame
);
int32_t phx_h264dec_flush(void* ctx, PhxDecodedVideoFrame* out_frame);
void    phx_h264dec_close(void* ctx);

/* -------------------- H.264 Encoder (OpenH264) -------------------- */
void*   phx_h264enc_open(
    int32_t width,
    int32_t height,
    int32_t fps_num,
    int32_t fps_den,
    int32_t bitrate_bps,
    int32_t keyint,
    int32_t threads
);
int32_t phx_h264enc_encode(
    void* ctx,
    const uint8_t* y_ptr, int32_t y_stride,
    const uint8_t* u_ptr, int32_t u_stride,
    const uint8_t* v_ptr, int32_t v_stride,
    int64_t pts,
    PhxEncodedPacket* out_pkt
);
void    phx_h264enc_close(void* ctx);

/* -------------------- Opus Audio Decoder / Encoder (libopus) -------------------- */
void*   phx_opusdec_open(int32_t sample_rate, int32_t channels);
int32_t phx_opusdec_decode_f32(
    void* ctx,
    const uint8_t* pkt_data,
    uint32_t pkt_size,
    float* out_pcm,
    int32_t max_frame_size
);
void    phx_opusdec_close(void* ctx);

void*   phx_opusenc_open(int32_t sample_rate, int32_t channels, int32_t bitrate_bps);
int32_t phx_opusenc_encode_f32(
    void* ctx,
    const float* pcm_in,
    int32_t frame_size,
    uint8_t* out_buf,
    int32_t max_out_bytes
);
int32_t phx_opusenc_lookahead(void* ctx);
void    phx_opusenc_close(void* ctx);

/* -------------------- FLAC Lossless Audio (libFLAC) -------------------- */
int32_t phx_flac_encode_file(
    const char* path,
    const float* pcm_f32,
    uint64_t num_samples,
    int32_t sample_rate,
    int32_t channels,
    int32_t bits_per_sample,
    int32_t compression_level
);

/* Decoded FLAC result (caller frees pcm_f32 via phx_free_aligned). */
typedef struct {
    float*   pcm_f32;
    uint64_t num_samples;
    int32_t  sample_rate;
    int32_t  channels;
    int32_t  bits_per_sample;
    int32_t  _pad;
} PhxDecodedFlac;

int32_t phx_flac_decode_file(const char* path, PhxDecodedFlac* out_flac);
int32_t phx_flac_decode_mem(const uint8_t* data, uint64_t size, PhxDecodedFlac* out_flac);

#ifdef __cplusplus
}
#endif

#endif /* PHOENIX_CODECS_H */
