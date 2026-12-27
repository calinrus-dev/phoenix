#define _POSIX_C_SOURCE 200809L

#include "phx_codecs.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#ifdef PHX_HAVE_OPUS
#include <opus/opus.h>
#endif

#ifdef PHX_HAVE_FLAC
#include <FLAC/stream_decoder.h>
#include <FLAC/stream_encoder.h>
#include "phx_pal.h"
#endif

/* ==================== Opus Audio Decoder & Encoder (libopus) ==================== */

#ifdef PHX_HAVE_OPUS

void* phx_opusdec_open(int32_t sample_rate, int32_t channels) {
    int err = 0;
    OpusDecoder* dec = opus_decoder_create((opus_int32)sample_rate, (int)channels, &err);
    return (err == OPUS_OK) ? (void*)dec : NULL;
}

int32_t phx_opusdec_decode_f32(
    void* ctx,
    const uint8_t* pkt_data,
    uint32_t pkt_size,
    float* out_pcm,
    int32_t max_frame_size
) {
    if (!ctx || !out_pcm || max_frame_size <= 0) return PHX_CODEC_ERR;
    int n = opus_decode_float((OpusDecoder*)ctx, pkt_data, (opus_int32)pkt_size, out_pcm, (int)max_frame_size, 0);
    return (n >= 0) ? (int32_t)n : PHX_CODEC_ERR;
}

void phx_opusdec_close(void* ctx) {
    if (ctx) opus_decoder_destroy((OpusDecoder*)ctx);
}

void* phx_opusenc_open(int32_t sample_rate, int32_t channels, int32_t bitrate_bps) {
    int err = 0;
    OpusEncoder* enc = opus_encoder_create((opus_int32)sample_rate, (int)channels, OPUS_APPLICATION_AUDIO, &err);
    if (err != OPUS_OK || !enc) return NULL;
    if (bitrate_bps > 0) {
        opus_encoder_ctl(enc, OPUS_SET_BITRATE((opus_int32)bitrate_bps));
    }
    return (void*)enc;
}

int32_t phx_opusenc_encode_f32(
    void* ctx,
    const float* pcm_in,
    int32_t frame_size,
    uint8_t* out_buf,
    int32_t max_out_bytes
) {
    if (!ctx || !pcm_in || !out_buf || frame_size <= 0 || max_out_bytes <= 0) return PHX_CODEC_ERR;
    opus_int32 n = opus_encode_float((OpusEncoder*)ctx, pcm_in, (int)frame_size, out_buf, (opus_int32)max_out_bytes);
    return (n >= 0) ? (int32_t)n : PHX_CODEC_ERR;
}

int32_t phx_opusenc_lookahead(void* ctx) {
    if (!ctx) return 0;
    opus_int32 la = 0;
    opus_encoder_ctl((OpusEncoder*)ctx, OPUS_GET_LOOKAHEAD(&la));
    return (int32_t)la;
}

void phx_opusenc_close(void* ctx) {
    if (ctx) opus_encoder_destroy((OpusEncoder*)ctx);
}

#else
void*   phx_opusdec_open(int32_t sr, int32_t ch) { (void)sr;(void)ch; return NULL; }
int32_t phx_opusdec_decode_f32(void* c,const uint8_t* d,uint32_t s,float* o,int32_t m) { (void)c;(void)d;(void)s;(void)o;(void)m; return PHX_CODEC_UNAVAIL; }
void    phx_opusdec_close(void* c) { (void)c; }
void*   phx_opusenc_open(int32_t sr, int32_t ch, int32_t b) { (void)sr;(void)ch;(void)b; return NULL; }
int32_t phx_opusenc_encode_f32(void* c,const float* p,int32_t f,uint8_t* o,int32_t m) { (void)c;(void)p;(void)f;(void)o;(void)m; return PHX_CODEC_UNAVAIL; }
int32_t phx_opusenc_lookahead(void* c) { (void)c; return 0; }
void    phx_opusenc_close(void* c) { (void)c; }
#endif

/* ==================== FLAC Lossless Audio (libFLAC) ==================== */

#ifdef PHX_HAVE_FLAC

int32_t phx_flac_encode_file(
    const char* path,
    const float* pcm_f32,
    uint64_t num_samples,
    int32_t sample_rate,
    int32_t channels,
    int32_t bits_per_sample,
    int32_t compression_level
) {
    if (!path || !pcm_f32 || sample_rate <= 0 || channels <= 0 || channels > 8) {
        return PHX_CODEC_ERR;
    }
    int32_t bps = (bits_per_sample == 24) ? 24 : 16;
    int32_t lvl = (compression_level < 0) ? 5 : (compression_level > 8 ? 8 : compression_level);

    FLAC__StreamEncoder* enc = FLAC__stream_encoder_new();
    if (!enc) return PHX_CODEC_ERR;

    FLAC__stream_encoder_set_verify(enc, false);
    FLAC__stream_encoder_set_compression_level(enc, (unsigned)lvl);
    FLAC__stream_encoder_set_channels(enc, (unsigned)channels);
    FLAC__stream_encoder_set_bits_per_sample(enc, (unsigned)bps);
    FLAC__stream_encoder_set_sample_rate(enc, (unsigned)sample_rate);
    FLAC__stream_encoder_set_total_samples_estimate(enc, num_samples);

    if (FLAC__stream_encoder_init_file(enc, path, NULL, NULL) != FLAC__STREAM_ENCODER_INIT_STATUS_OK) {
        FLAC__stream_encoder_delete(enc);
        return PHX_CODEC_ERR;
    }

    const uint64_t chunk = 4096u;
    FLAC__int32* ibuf = (FLAC__int32*)malloc((size_t)(chunk * (uint64_t)channels) * sizeof(FLAC__int32));
    if (!ibuf) {
        FLAC__stream_encoder_delete(enc);
        return PHX_CODEC_ERR;
    }
    const double scale = (bps == 24) ? 8388607.0 : 32767.0;
    const int32_t min_v = (bps == 24) ? -8388608 : -32768;
    const int32_t max_v = (bps == 24) ? 8388607 : 32767;

    int32_t status = PHX_CODEC_OK;
    uint64_t pos = 0;
    while (pos < num_samples) {
        uint64_t n = num_samples - pos;
        if (n > chunk) n = chunk;
        uint64_t total_vals = n * (uint64_t)channels;
        const float* src = pcm_f32 + pos * (uint64_t)channels;
        for (uint64_t i = 0; i < total_vals; ++i) {
            double v = (double)src[i] * scale;
            int32_t iv = (int32_t)(v >= 0.0 ? (v + 0.5) : (v - 0.5));
            if (iv < min_v) iv = min_v;
            if (iv > max_v) iv = max_v;
            ibuf[i] = (FLAC__int32)iv;
        }
        if (!FLAC__stream_encoder_process_interleaved(enc, ibuf, (unsigned)n)) {
            status = PHX_CODEC_ERR;
            break;
        }
        pos += n;
    }
    free(ibuf);
    if (!FLAC__stream_encoder_finish(enc)) status = PHX_CODEC_ERR;
    FLAC__stream_encoder_delete(enc);
    return status;
}

typedef struct {
    const uint8_t* mem_data;
    uint64_t       mem_size;
    uint64_t       mem_pos;
    float*         pcm;
    uint64_t       frames_written;
    uint64_t       frames_cap;
    int32_t        sample_rate;
    int32_t        channels;
    int32_t        bps;
    int32_t        error;
} PhxFlacDecCtx;

static FLAC__StreamDecoderReadStatus flac_mem_read_cb(
    const FLAC__StreamDecoder* dec,
    FLAC__byte buffer[],
    size_t* bytes,
    void* client_data
) {
    (void)dec;
    PhxFlacDecCtx* ctx = (PhxFlacDecCtx*)client_data;
    if (*bytes == 0) return FLAC__STREAM_DECODER_READ_STATUS_ABORT;
    if (ctx->mem_pos >= ctx->mem_size) {
        *bytes = 0;
        return FLAC__STREAM_DECODER_READ_STATUS_END_OF_STREAM;
    }
    uint64_t rem = ctx->mem_size - ctx->mem_pos;
    size_t to_copy = (*bytes < rem) ? *bytes : (size_t)rem;
    memcpy(buffer, ctx->mem_data + ctx->mem_pos, to_copy);
    ctx->mem_pos += (uint64_t)to_copy;
    *bytes = to_copy;
    return FLAC__STREAM_DECODER_READ_STATUS_CONTINUE;
}

static FLAC__StreamDecoderWriteStatus flac_write_cb(
    const FLAC__StreamDecoder* dec,
    const FLAC__Frame* frame,
    const FLAC__int32* const buffer[],
    void* client_data
) {
    (void)dec;
    PhxFlacDecCtx* ctx = (PhxFlacDecCtx*)client_data;
    uint32_t bs = frame->header.blocksize;
    uint32_t ch = frame->header.channels;
    uint32_t bps = frame->header.bits_per_sample;
    if (ch == 0 || ch > 8 || bps == 0 || bps > 32) {
        ctx->error = 1;
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    ctx->sample_rate = (int32_t)frame->header.sample_rate;
    ctx->channels = (int32_t)ch;
    ctx->bps = (int32_t)bps;

    uint64_t need = ctx->frames_written + (uint64_t)bs;
    if (need > 200000000ULL) { /* OOM guard */
        ctx->error = 1;
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    if (need > ctx->frames_cap) {
        uint64_t new_cap = ctx->frames_cap ? (ctx->frames_cap * 2u) : 65536u;
        while (new_cap < need) new_cap *= 2u;
        float* fresh = (float*)phx_alloc_aligned(new_cap * (uint64_t)ch * sizeof(float), 64u);
        if (!fresh) {
            ctx->error = 1;
            return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
        }
        if (ctx->pcm && ctx->frames_written > 0) {
            memcpy(fresh, ctx->pcm, (size_t)(ctx->frames_written * (uint64_t)ch) * sizeof(float));
        }
        phx_free_aligned(ctx->pcm);
        ctx->pcm = fresh;
        ctx->frames_cap = new_cap;
    }

    double inv_scale = 1.0 / (double)(1ULL << (bps - 1u));
    float* dst = ctx->pcm + ctx->frames_written * (uint64_t)ch;
    for (uint32_t i = 0; i < bs; ++i) {
        for (uint32_t c = 0; c < ch; ++c) {
            dst[(size_t)i * ch + c] = (float)((double)buffer[c][i] * inv_scale);
        }
    }
    ctx->frames_written += (uint64_t)bs;
    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}

static void flac_error_cb(
    const FLAC__StreamDecoder* dec,
    FLAC__StreamDecoderErrorStatus status,
    void* client_data
) {
    (void)dec; (void)status;
    PhxFlacDecCtx* ctx = (PhxFlacDecCtx*)client_data;
    ctx->error = 1;
}

int32_t phx_flac_decode_file(const char* path, PhxDecodedFlac* out_flac) {
    if (!path || !out_flac) return PHX_CODEC_ERR;
    memset(out_flac, 0, sizeof(*out_flac));
    FLAC__StreamDecoder* dec = FLAC__stream_decoder_new();
    if (!dec) return PHX_CODEC_ERR;

    PhxFlacDecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    FLAC__StreamDecoderInitStatus init_st = FLAC__stream_decoder_init_file(
        dec, path, flac_write_cb, NULL, flac_error_cb, &ctx
    );
    if (init_st != FLAC__STREAM_DECODER_INIT_STATUS_OK) {
        FLAC__stream_decoder_delete(dec);
        return PHX_CODEC_ERR;
    }
    FLAC__bool ok = FLAC__stream_decoder_process_until_end_of_stream(dec);
    FLAC__stream_decoder_finish(dec);
    FLAC__stream_decoder_delete(dec);
    if (!ok || ctx.error || !ctx.pcm || ctx.frames_written == 0) {
        phx_free_aligned(ctx.pcm);
        return PHX_CODEC_ERR;
    }
    out_flac->pcm_f32 = ctx.pcm;
    out_flac->num_samples = ctx.frames_written;
    out_flac->sample_rate = ctx.sample_rate;
    out_flac->channels = ctx.channels;
    out_flac->bits_per_sample = ctx.bps;
    return PHX_CODEC_OK;
}

int32_t phx_flac_decode_mem(const uint8_t* data, uint64_t size, PhxDecodedFlac* out_flac) {
    if (!data || size == 0 || !out_flac) return PHX_CODEC_ERR;
    memset(out_flac, 0, sizeof(*out_flac));
    FLAC__StreamDecoder* dec = FLAC__stream_decoder_new();
    if (!dec) return PHX_CODEC_ERR;

    PhxFlacDecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mem_data = data;
    ctx.mem_size = size;
    FLAC__StreamDecoderInitStatus init_st = FLAC__stream_decoder_init_stream(
        dec, flac_mem_read_cb, NULL, NULL, NULL, NULL, flac_write_cb, NULL, flac_error_cb, &ctx
    );
    if (init_st != FLAC__STREAM_DECODER_INIT_STATUS_OK) {
        FLAC__stream_decoder_delete(dec);
        return PHX_CODEC_ERR;
    }
    FLAC__bool ok = FLAC__stream_decoder_process_until_end_of_stream(dec);
    FLAC__stream_decoder_finish(dec);
    FLAC__stream_decoder_delete(dec);
    if (!ok || ctx.error || !ctx.pcm || ctx.frames_written == 0) {
        phx_free_aligned(ctx.pcm);
        return PHX_CODEC_ERR;
    }
    out_flac->pcm_f32 = ctx.pcm;
    out_flac->num_samples = ctx.frames_written;
    out_flac->sample_rate = ctx.sample_rate;
    out_flac->channels = ctx.channels;
    out_flac->bits_per_sample = ctx.bps;
    return PHX_CODEC_OK;
}

#else
int32_t phx_flac_encode_file(const char* p,const float* f,uint64_t n,int32_t sr,int32_t ch,int32_t b,int32_t l) { (void)p;(void)f;(void)n;(void)sr;(void)ch;(void)b;(void)l; return PHX_CODEC_UNAVAIL; }
int32_t phx_flac_decode_file(const char* p, PhxDecodedFlac* o) { (void)p;(void)o; return PHX_CODEC_UNAVAIL; }
int32_t phx_flac_decode_mem(const uint8_t* d, uint64_t s, PhxDecodedFlac* o) { (void)d;(void)s;(void)o; return PHX_CODEC_UNAVAIL; }
#endif
