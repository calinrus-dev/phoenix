#define _POSIX_C_SOURCE 200809L

#include "phx_codecs.h"

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(PhxDecodedVideoFrame) == 72, "PhxDecodedVideoFrame ABI size mismatch");
_Static_assert(offsetof(PhxDecodedVideoFrame, pts) == 24, "PhxDecodedVideoFrame pts offset mismatch");
_Static_assert(offsetof(PhxDecodedVideoFrame, y_stride) == 32, "PhxDecodedVideoFrame y_stride offset mismatch");
_Static_assert(offsetof(PhxDecodedVideoFrame, y_ptr) == 48, "PhxDecodedVideoFrame y_ptr offset mismatch");
_Static_assert(sizeof(PhxEncodedPacket) == 40, "PhxEncodedPacket ABI size mismatch");
_Static_assert(offsetof(PhxEncodedPacket, pts) == 16, "PhxEncodedPacket pts offset mismatch");
_Static_assert(offsetof(PhxEncodedPacket, is_keyframe) == 32, "PhxEncodedPacket keyframe offset mismatch");

#ifdef PHX_HAVE_DAV1D
#include <dav1d/dav1d.h>
#endif

#ifdef PHX_HAVE_SVTAV1
#include <EbSvtAv1Enc.h>
#endif

#ifdef PHX_HAVE_OPENH264
#include <wels/codec_api.h>
#endif

#ifdef PHX_HAVE_OPUS
#include <opus/opus.h>
#endif

#ifdef PHX_HAVE_FLAC
#include <FLAC/stream_decoder.h>
#include <FLAC/stream_encoder.h>
#include "phx_pal.h"
#endif

_Static_assert(sizeof(PhxDecodedFlac) == 32, "PhxDecodedFlac ABI size mismatch");
_Static_assert(offsetof(PhxDecodedFlac, num_samples) == 8, "PhxDecodedFlac num_samples offset");
_Static_assert(offsetof(PhxDecodedFlac, sample_rate) == 16, "PhxDecodedFlac sr offset");

uint32_t phx_codec_caps(void) {
    uint32_t caps = 0u;
#ifdef PHX_HAVE_DAV1D
    caps |= PHX_CAP_DAV1D;
#endif
#ifdef PHX_HAVE_SVTAV1
    caps |= PHX_CAP_SVTAV1;
#endif
#ifdef PHX_HAVE_OPENH264
    caps |= PHX_CAP_OPENH264;
#endif
#ifdef PHX_HAVE_OPUS
    caps |= PHX_CAP_OPUS;
#endif
#ifdef PHX_HAVE_FLAC
    caps |= PHX_CAP_FLAC;
#endif
    return caps;
}

/* ==================== AV1 Decoder (dav1d) ==================== */

#ifdef PHX_HAVE_DAV1D

typedef struct {
    Dav1dContext* dec;
    Dav1dPicture  pic;
    int           has_pic;
    uint8_t*      down_y;
    uint8_t*      down_u;
    uint8_t*      down_v;
    size_t        down_cap_y;
    size_t        down_cap_c;
} PhxAv1Dec;

static int32_t map_dav1d_matrix(enum Dav1dMatrixCoefficients m) {
    if (m == DAV1D_MC_BT601 || m == DAV1D_MC_BT470BG) return 1;
    if (m == DAV1D_MC_BT2020_NCL || m == DAV1D_MC_BT2020_CL) return 3;
    return 2; /* BT.709 default */
}

void* phx_av1dec_open(int32_t threads) {
    PhxAv1Dec* st = (PhxAv1Dec*)calloc(1, sizeof(PhxAv1Dec));
    if (!st) return NULL;
    Dav1dSettings s;
    dav1d_default_settings(&s);
    if (threads > 0) {
        s.n_threads = threads;
    }
    s.apply_grain = 1;
    if (dav1d_open(&st->dec, &s) < 0) {
        free(st);
        return NULL;
    }
    return st;
}

int32_t phx_av1dec_send(void* ctx, const uint8_t* data, uint32_t size, int64_t pts) {
    if (!ctx) return PHX_CODEC_ERR;
    PhxAv1Dec* st = (PhxAv1Dec*)ctx;
    if (!data || size == 0) {
        return PHX_CODEC_OK;
    }
    Dav1dData pkt;
    memset(&pkt, 0, sizeof(pkt));
    uint8_t* dst = dav1d_data_create(&pkt, (size_t)size);
    if (!dst) return PHX_CODEC_ERR;
    memcpy(dst, data, (size_t)size);
    pkt.m.timestamp = pts;
    int r = dav1d_send_data(st->dec, &pkt);
    if (r == DAV1D_ERR(EAGAIN)) {
        dav1d_data_unref(&pkt);
        return PHX_CODEC_AGAIN;
    }
    if (r < 0) {
        dav1d_data_unref(&pkt);
        return PHX_CODEC_ERR;
    }
    return PHX_CODEC_OK;
}

int32_t phx_av1dec_receive(void* ctx, PhxDecodedVideoFrame* out_frame) {
    if (!ctx || !out_frame) return PHX_CODEC_ERR;
    PhxAv1Dec* st = (PhxAv1Dec*)ctx;
    if (st->has_pic) {
        dav1d_picture_unref(&st->pic);
        st->has_pic = 0;
    }
    memset(&st->pic, 0, sizeof(st->pic));
    int r = dav1d_get_picture(st->dec, &st->pic);
    if (r == DAV1D_ERR(EAGAIN)) return PHX_CODEC_AGAIN;
    if (r < 0) return PHX_CODEC_ERR;
    st->has_pic = 1;

    int32_t w = st->pic.p.w;
    int32_t h = st->pic.p.h;
    int32_t bpc = st->pic.p.bpc;
    if (st->pic.p.layout != DAV1D_PIXEL_LAYOUT_I420) {
        return PHX_CODEC_ERR;
    }

    memset(out_frame, 0, sizeof(*out_frame));
    out_frame->width = w;
    out_frame->height = h;
    out_frame->bit_depth = 8;
    out_frame->pts = st->pic.m.timestamp;
    out_frame->color_matrix = st->pic.seq_hdr ? map_dav1d_matrix(st->pic.seq_hdr->mtrx) : 2;
    out_frame->color_range = (st->pic.seq_hdr && st->pic.seq_hdr->color_range) ? 1 : 0;

    if (bpc == 8) {
        out_frame->y_ptr = (const uint8_t*)st->pic.data[0];
        out_frame->u_ptr = (const uint8_t*)st->pic.data[1];
        out_frame->v_ptr = (const uint8_t*)st->pic.data[2];
        out_frame->y_stride = (int32_t)st->pic.stride[0];
        out_frame->u_stride = (int32_t)st->pic.stride[1];
        out_frame->v_stride = (int32_t)st->pic.stride[1];
        return PHX_CODEC_OK;
    }

    /* 10/12-bit -> 8-bit rounded shift into reusable scratch planes. */
    int shift = (bpc > 8) ? (bpc - 8) : 0;
    int bias = shift > 0 ? (1 << (shift - 1)) : 0;
    int32_t cw = (w + 1) / 2, ch = (h + 1) / 2;
    size_t need_y = (size_t)w * (size_t)h;
    size_t need_c = (size_t)cw * (size_t)ch;
    if (st->down_cap_y < need_y) {
        free(st->down_y);
        st->down_y = (uint8_t*)malloc(need_y);
        st->down_cap_y = st->down_y ? need_y : 0;
    }
    if (st->down_cap_c < need_c) {
        free(st->down_u);
        free(st->down_v);
        st->down_u = (uint8_t*)malloc(need_c);
        st->down_v = (uint8_t*)malloc(need_c);
        st->down_cap_c = (st->down_u && st->down_v) ? need_c : 0;
    }
    if (!st->down_y || !st->down_u || !st->down_v) return PHX_CODEC_ERR;

    for (int32_t y = 0; y < h; ++y) {
        const uint16_t* src = (const uint16_t*)((const uint8_t*)st->pic.data[0] + (ptrdiff_t)y * st->pic.stride[0]);
        uint8_t* dst = st->down_y + (size_t)y * (size_t)w;
        for (int32_t x = 0; x < w; ++x) {
            int v = ((int)src[x] + bias) >> shift;
            dst[x] = (uint8_t)(v > 255 ? 255 : v);
        }
    }
    for (int32_t y = 0; y < ch; ++y) {
        const uint16_t* su = (const uint16_t*)((const uint8_t*)st->pic.data[1] + (ptrdiff_t)y * st->pic.stride[1]);
        const uint16_t* sv = (const uint16_t*)((const uint8_t*)st->pic.data[2] + (ptrdiff_t)y * st->pic.stride[1]);
        uint8_t* du = st->down_u + (size_t)y * (size_t)cw;
        uint8_t* dv = st->down_v + (size_t)y * (size_t)cw;
        for (int32_t x = 0; x < cw; ++x) {
            int vu = ((int)su[x] + bias) >> shift;
            int vv = ((int)sv[x] + bias) >> shift;
            du[x] = (uint8_t)(vu > 255 ? 255 : vu);
            dv[x] = (uint8_t)(vv > 255 ? 255 : vv);
        }
    }
    out_frame->y_ptr = st->down_y;
    out_frame->u_ptr = st->down_u;
    out_frame->v_ptr = st->down_v;
    out_frame->y_stride = w;
    out_frame->u_stride = cw;
    out_frame->v_stride = cw;
    return PHX_CODEC_OK;
}

void phx_av1dec_close(void* ctx) {
    if (!ctx) return;
    PhxAv1Dec* st = (PhxAv1Dec*)ctx;
    if (st->has_pic) dav1d_picture_unref(&st->pic);
    if (st->dec) dav1d_close(&st->dec);
    free(st->down_y);
    free(st->down_u);
    free(st->down_v);
    free(st);
}

#else
void*   phx_av1dec_open(int32_t t) { (void)t; return NULL; }
int32_t phx_av1dec_send(void* c, const uint8_t* d, uint32_t s, int64_t p) { (void)c;(void)d;(void)s;(void)p; return PHX_CODEC_UNAVAIL; }
int32_t phx_av1dec_receive(void* c, PhxDecodedVideoFrame* o) { (void)c;(void)o; return PHX_CODEC_UNAVAIL; }
void    phx_av1dec_close(void* c) { (void)c; }
#endif

/* ==================== AV1 Encoder (SVT-AV1) ==================== */

#ifdef PHX_HAVE_SVTAV1

#if SVT_AV1_CHECK_VERSION(4, 0, 0)
static void phx_svt_silent_log(void* ctx, SvtAv1LogLevel level, const char* tag, const char* fmt, va_list args) {
    (void)ctx; (void)level; (void)tag; (void)fmt; (void)args;
}
#endif

typedef struct {
    EbComponentType*         handle;
    EbSvtAv1EncConfiguration cfg;
    int32_t                  width;
    int32_t                  height;
    uint8_t*                 hdr_buf;
    uint32_t                 hdr_size;
    uint8_t*                 pkt_buf;
    uint32_t                 pkt_cap;
    int                      eos_seen;
} PhxAv1Enc;

void* phx_av1enc_open(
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
) {
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) return NULL;
    PhxAv1Enc* st = (PhxAv1Enc*)calloc(1, sizeof(PhxAv1Enc));
    if (!st) return NULL;
    st->width = width;
    st->height = height;

#if SVT_AV1_CHECK_VERSION(4, 0, 0)
    svt_av1_set_log_callback(phx_svt_silent_log, NULL);
#endif
#if SVT_AV1_CHECK_VERSION(3, 0, 0)
    EbErrorType err = svt_av1_enc_init_handle(&st->handle, &st->cfg);
#else
    EbErrorType err = svt_av1_enc_init_handle(&st->handle, NULL, &st->cfg);
#endif
    if (err != EB_ErrorNone || !st->handle) {
        free(st);
        return NULL;
    }

    st->cfg.source_width = (uint32_t)width;
    st->cfg.source_height = (uint32_t)height;
    st->cfg.encoder_bit_depth = 8;
    st->cfg.encoder_color_format = EB_YUV420;
    st->cfg.frame_rate_numerator = (uint32_t)(fps_num > 0 ? fps_num : 30);
    st->cfg.frame_rate_denominator = (uint32_t)(fps_den > 0 ? fps_den : 1);
    st->cfg.enc_mode = (int8_t)(preset < 0 ? 8 : (preset > 13 ? 13 : preset));
    st->cfg.rate_control_mode = 0; /* CRF / CQP */
    st->cfg.qp = (uint32_t)(crf < 1 ? 32 : (crf > 63 ? 63 : crf));
    st->cfg.intra_period_length = (keyint > 0) ? (keyint - 1) : -1;

    if (color_matrix == 1) {
        st->cfg.color_primaries = EB_CICP_CP_BT_601;
        st->cfg.transfer_characteristics = EB_CICP_TC_BT_601;
        st->cfg.matrix_coefficients = EB_CICP_MC_BT_601;
    } else if (color_matrix == 3) {
        st->cfg.color_primaries = EB_CICP_CP_BT_2020;
        st->cfg.transfer_characteristics = EB_CICP_TC_BT_2020_10_BIT;
        st->cfg.matrix_coefficients = EB_CICP_MC_BT_2020_NCL;
    } else {
        st->cfg.color_primaries = EB_CICP_CP_BT_709;
        st->cfg.transfer_characteristics = EB_CICP_TC_BT_709;
        st->cfg.matrix_coefficients = EB_CICP_MC_BT_709;
    }
    st->cfg.color_range = (color_range == 1) ? EB_CR_FULL_RANGE : EB_CR_STUDIO_RANGE;

#if SVT_AV1_CHECK_VERSION(3, 0, 0)
    if (threads > 0) {
        st->cfg.level_of_parallelism = (uint32_t)(threads > 6 ? 6 : threads);
    }
#else
    if (threads > 0) {
        st->cfg.logical_processors = (uint32_t)threads;
    }
#endif

    if (svt_av1_enc_set_parameter(st->handle, &st->cfg) != EB_ErrorNone ||
        svt_av1_enc_init(st->handle) != EB_ErrorNone) {
        svt_av1_enc_deinit_handle(st->handle);
        free(st);
        return NULL;
    }

    EbBufferHeaderType* hdr_pkt = NULL;
    if (svt_av1_enc_stream_header(st->handle, &hdr_pkt) == EB_ErrorNone && hdr_pkt) {
        if (hdr_pkt->p_buffer && hdr_pkt->n_filled_len > 0) {
            st->hdr_buf = (uint8_t*)malloc(hdr_pkt->n_filled_len);
            if (st->hdr_buf) {
                memcpy(st->hdr_buf, hdr_pkt->p_buffer, hdr_pkt->n_filled_len);
                st->hdr_size = hdr_pkt->n_filled_len;
            }
        }
        svt_av1_enc_stream_header_release(hdr_pkt);
    }
    return st;
}

int32_t phx_av1enc_header(void* ctx, const uint8_t** out_data, uint32_t* out_size) {
    if (!ctx || !out_data || !out_size) return PHX_CODEC_ERR;
    PhxAv1Enc* st = (PhxAv1Enc*)ctx;
    *out_data = st->hdr_buf;
    *out_size = st->hdr_size;
    return st->hdr_buf ? PHX_CODEC_OK : PHX_CODEC_ERR;
}

int32_t phx_av1enc_send(
    void* ctx,
    const uint8_t* y_ptr, int32_t y_stride,
    const uint8_t* u_ptr, int32_t u_stride,
    const uint8_t* v_ptr, int32_t v_stride,
    int64_t pts
) {
    if (!ctx || !y_ptr || !u_ptr || !v_ptr) return PHX_CODEC_ERR;
    PhxAv1Enc* st = (PhxAv1Enc*)ctx;
    EbSvtIOFormat io;
    memset(&io, 0, sizeof(io));
    io.luma = (uint8_t*)y_ptr;
    io.cb = (uint8_t*)u_ptr;
    io.cr = (uint8_t*)v_ptr;
    io.y_stride = (uint32_t)y_stride;
    io.cb_stride = (uint32_t)u_stride;
    io.cr_stride = (uint32_t)v_stride;

    EbBufferHeaderType hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.size = sizeof(hdr);
    hdr.p_buffer = (uint8_t*)&io;
    hdr.n_filled_len = (uint32_t)((size_t)st->width * (size_t)st->height * 3u / 2u);
    hdr.pts = pts;
    hdr.pic_type = EB_AV1_INVALID_PICTURE;

    EbErrorType r = svt_av1_enc_send_picture(st->handle, &hdr);
    return (r == EB_ErrorNone) ? PHX_CODEC_OK : PHX_CODEC_ERR;
}

int32_t phx_av1enc_flush(void* ctx) {
    if (!ctx) return PHX_CODEC_ERR;
    PhxAv1Enc* st = (PhxAv1Enc*)ctx;
    EbBufferHeaderType eos;
    memset(&eos, 0, sizeof(eos));
    eos.size = sizeof(eos);
    eos.flags = EB_BUFFERFLAG_EOS;
    EbErrorType r = svt_av1_enc_send_picture(st->handle, &eos);
    return (r == EB_ErrorNone) ? PHX_CODEC_OK : PHX_CODEC_ERR;
}

int32_t phx_av1enc_receive(void* ctx, int32_t draining, PhxEncodedPacket* out_pkt) {
    if (!ctx || !out_pkt) return PHX_CODEC_ERR;
    PhxAv1Enc* st = (PhxAv1Enc*)ctx;
    if (st->eos_seen) return PHX_CODEC_EOF;

    EbBufferHeaderType* pkt = NULL;
    EbErrorType r = svt_av1_enc_get_packet(st->handle, &pkt, (uint8_t)(draining ? 1 : 0));
    if (r == EB_NoErrorEmptyQueue) {
        return draining ? PHX_CODEC_EOF : PHX_CODEC_AGAIN;
    }
    if (r != EB_ErrorNone || !pkt) return PHX_CODEC_ERR;

    if ((pkt->flags & EB_BUFFERFLAG_EOS) && pkt->n_filled_len == 0) {
        st->eos_seen = 1;
        svt_av1_enc_release_out_buffer(&pkt);
        return PHX_CODEC_EOF;
    }

    uint32_t sz = pkt->n_filled_len;
    if (sz > st->pkt_cap) {
        uint8_t* fresh = (uint8_t*)realloc(st->pkt_buf, (size_t)sz);
        if (!fresh) {
            svt_av1_enc_release_out_buffer(&pkt);
            return PHX_CODEC_ERR;
        }
        st->pkt_buf = fresh;
        st->pkt_cap = sz;
    }
    if (sz > 0 && pkt->p_buffer) {
        memcpy(st->pkt_buf, pkt->p_buffer, sz);
    }

    out_pkt->data = st->pkt_buf;
    out_pkt->size = sz;
    out_pkt->pts = pkt->pts;
    out_pkt->dts = pkt->dts;
    out_pkt->is_keyframe = (pkt->pic_type == EB_AV1_KEY_PICTURE || pkt->pic_type == EB_AV1_INTRA_ONLY_PICTURE) ? 1u : 0u;
    if (pkt->flags & EB_BUFFERFLAG_EOS) {
        st->eos_seen = 1;
    }
    svt_av1_enc_release_out_buffer(&pkt);
    return PHX_CODEC_OK;
}

void phx_av1enc_close(void* ctx) {
    if (!ctx) return;
    PhxAv1Enc* st = (PhxAv1Enc*)ctx;
    if (st->handle) {
        svt_av1_enc_deinit(st->handle);
        svt_av1_enc_deinit_handle(st->handle);
    }
    free(st->hdr_buf);
    free(st->pkt_buf);
    free(st);
}

#else
void*   phx_av1enc_open(int32_t w,int32_t h,int32_t fn,int32_t fd,int32_t pr,int32_t c,int32_t k,int32_t t,int32_t m,int32_t r) { (void)w;(void)h;(void)fn;(void)fd;(void)pr;(void)c;(void)k;(void)t;(void)m;(void)r; return NULL; }
int32_t phx_av1enc_header(void* c, const uint8_t** d, uint32_t* s) { (void)c;(void)d;(void)s; return PHX_CODEC_UNAVAIL; }
int32_t phx_av1enc_send(void* c,const uint8_t* y,int32_t ys,const uint8_t* u,int32_t us,const uint8_t* v,int32_t vs,int64_t p) { (void)c;(void)y;(void)ys;(void)u;(void)us;(void)v;(void)vs;(void)p; return PHX_CODEC_UNAVAIL; }
int32_t phx_av1enc_flush(void* c) { (void)c; return PHX_CODEC_UNAVAIL; }
int32_t phx_av1enc_receive(void* c, int32_t d, PhxEncodedPacket* o) { (void)c;(void)d;(void)o; return PHX_CODEC_UNAVAIL; }
void    phx_av1enc_close(void* c) { (void)c; }
#endif

/* ==================== H.264 Decoder & Encoder (OpenH264) ==================== */

#ifdef PHX_HAVE_OPENH264

typedef struct {
    ISVCDecoder* dec;
    int          eos_sent;
} PhxH264Dec;

void* phx_h264dec_open(int32_t threads) {
    (void)threads;
    PhxH264Dec* st = (PhxH264Dec*)calloc(1, sizeof(PhxH264Dec));
    if (!st) return NULL;
    if (WelsCreateDecoder(&st->dec) != 0 || !st->dec) {
        free(st);
        return NULL;
    }
    int log_lvl = WELS_LOG_QUIET;
    (*st->dec)->SetOption(st->dec, DECODER_OPTION_TRACE_LEVEL, &log_lvl);

    SDecodingParam param;
    memset(&param, 0, sizeof(param));
    param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC;
    param.eEcActiveIdc = ERROR_CON_SLICE_COPY;
    if ((*st->dec)->Initialize(st->dec, &param) != 0) {
        WelsDestroyDecoder(st->dec);
        free(st);
        return NULL;
    }
    return st;
}

static void fill_h264_frame(const SBufferInfo* info, uint8_t* const dst[3], PhxDecodedVideoFrame* out) {
    memset(out, 0, sizeof(*out));
    out->width = info->UsrData.sSystemBuffer.iWidth;
    out->height = info->UsrData.sSystemBuffer.iHeight;
    out->bit_depth = 8;
    out->color_matrix = 2; /* BT.709 default */
    out->color_range = 0;  /* Limited default */
    out->pts = (int64_t)info->uiOutYuvTimeStamp;
    out->y_stride = info->UsrData.sSystemBuffer.iStride[0];
    out->u_stride = info->UsrData.sSystemBuffer.iStride[1];
    out->v_stride = info->UsrData.sSystemBuffer.iStride[1];
    out->y_ptr = dst[0];
    out->u_ptr = dst[1];
    out->v_ptr = dst[2];
}

int32_t phx_h264dec_decode(
    void* ctx,
    const uint8_t* annexb_data,
    uint32_t size,
    int64_t pts,
    PhxDecodedVideoFrame* out_frame
) {
    if (!ctx || !out_frame || !annexb_data || size == 0) return PHX_CODEC_ERR;
    PhxH264Dec* st = (PhxH264Dec*)ctx;
    uint8_t* dst[3] = { NULL, NULL, NULL };
    SBufferInfo info;
    memset(&info, 0, sizeof(info));
    info.uiInBsTimeStamp = (unsigned long long)pts;

    DECODING_STATE ds = (*st->dec)->DecodeFrameNoDelay(st->dec, annexb_data, (int)size, dst, &info);
    if (ds != dsErrorFree && info.iBufferStatus != 1) {
        return (ds == dsFramePending) ? PHX_CODEC_AGAIN : PHX_CODEC_ERR;
    }
    if (info.iBufferStatus == 1 && dst[0] && dst[1] && dst[2]) {
        fill_h264_frame(&info, dst, out_frame);
        return PHX_CODEC_OK;
    }
    return PHX_CODEC_AGAIN;
}

int32_t phx_h264dec_flush(void* ctx, PhxDecodedVideoFrame* out_frame) {
    if (!ctx || !out_frame) return PHX_CODEC_ERR;
    PhxH264Dec* st = (PhxH264Dec*)ctx;
    if (!st->eos_sent) {
        bool eos = true;
        (*st->dec)->SetOption(st->dec, DECODER_OPTION_END_OF_STREAM, &eos);
        st->eos_sent = 1;
    }
    uint8_t* dst[3] = { NULL, NULL, NULL };
    SBufferInfo info;
    memset(&info, 0, sizeof(info));
    (*st->dec)->FlushFrame(st->dec, dst, &info);
    if (info.iBufferStatus == 1 && dst[0] && dst[1] && dst[2]) {
        fill_h264_frame(&info, dst, out_frame);
        return PHX_CODEC_OK;
    }
    return PHX_CODEC_EOF;
}

void phx_h264dec_close(void* ctx) {
    if (!ctx) return;
    PhxH264Dec* st = (PhxH264Dec*)ctx;
    if (st->dec) {
        (*st->dec)->Uninitialize(st->dec);
        WelsDestroyDecoder(st->dec);
    }
    free(st);
}

typedef struct {
    ISVCEncoder* enc;
    int32_t      width;
    int32_t      height;
    uint8_t*     pkt_buf;
    uint32_t     pkt_cap;
} PhxH264Enc;

void* phx_h264enc_open(
    int32_t width,
    int32_t height,
    int32_t fps_num,
    int32_t fps_den,
    int32_t bitrate_bps,
    int32_t keyint,
    int32_t threads
) {
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) return NULL;
    PhxH264Enc* st = (PhxH264Enc*)calloc(1, sizeof(PhxH264Enc));
    if (!st) return NULL;
    st->width = width;
    st->height = height;

    if (WelsCreateSVCEncoder(&st->enc) != 0 || !st->enc) {
        free(st);
        return NULL;
    }
    int log_lvl = WELS_LOG_QUIET;
    (*st->enc)->SetOption(st->enc, ENCODER_OPTION_TRACE_LEVEL, &log_lvl);

    SEncParamExt param;
    memset(&param, 0, sizeof(param));
    (*st->enc)->GetDefaultParams(st->enc, &param);

    float fps = (fps_num > 0 && fps_den > 0) ? ((float)fps_num / (float)fps_den) : 30.0f;
    int br = bitrate_bps > 0 ? bitrate_bps : 2000000;
    param.iUsageType = CAMERA_VIDEO_REAL_TIME;
    param.iPicWidth = width;
    param.iPicHeight = height;
    param.fMaxFrameRate = fps;
    param.iTargetBitrate = br;
    param.iMaxBitrate = UNSPECIFIED_BIT_RATE;
    param.iRCMode = RC_BITRATE_MODE;
    param.uiIntraPeriod = (unsigned int)(keyint > 0 ? keyint : 60);
    param.iSpatialLayerNum = 1;
    param.iTemporalLayerNum = 1;
    param.bEnableFrameSkip = false;
    param.iMultipleThreadIdc = (unsigned short)(threads > 0 ? (threads > 8 ? 8 : threads) : 0);
    param.sSpatialLayers[0].iVideoWidth = width;
    param.sSpatialLayers[0].iVideoHeight = height;
    param.sSpatialLayers[0].fFrameRate = fps;
    param.sSpatialLayers[0].iSpatialBitrate = br;
    param.sSpatialLayers[0].iMaxSpatialBitrate = UNSPECIFIED_BIT_RATE;
    param.sSpatialLayers[0].sSliceArgument.uiSliceMode = SM_SINGLE_SLICE;

    if ((*st->enc)->InitializeExt(st->enc, &param) != 0) {
        WelsDestroySVCEncoder(st->enc);
        free(st);
        return NULL;
    }
    return st;
}

int32_t phx_h264enc_encode(
    void* ctx,
    const uint8_t* y_ptr, int32_t y_stride,
    const uint8_t* u_ptr, int32_t u_stride,
    const uint8_t* v_ptr, int32_t v_stride,
    int64_t pts,
    PhxEncodedPacket* out_pkt
) {
    if (!ctx || !y_ptr || !u_ptr || !v_ptr || !out_pkt) return PHX_CODEC_ERR;
    PhxH264Enc* st = (PhxH264Enc*)ctx;

    SSourcePicture pic;
    memset(&pic, 0, sizeof(pic));
    pic.iColorFormat = videoFormatI420;
    pic.iPicWidth = st->width;
    pic.iPicHeight = st->height;
    pic.iStride[0] = y_stride;
    pic.iStride[1] = u_stride;
    pic.iStride[2] = v_stride;
    pic.pData[0] = (unsigned char*)y_ptr;
    pic.pData[1] = (unsigned char*)u_ptr;
    pic.pData[2] = (unsigned char*)v_ptr;
    pic.uiTimeStamp = (long long)pts;

    SFrameBSInfo bs;
    memset(&bs, 0, sizeof(bs));
    int rv = (*st->enc)->EncodeFrame(st->enc, &pic, &bs);
    if (rv != cmResultSuccess) return PHX_CODEC_ERR;
    if (bs.eFrameType == videoFrameTypeSkip || bs.iFrameSizeInBytes <= 0) {
        return PHX_CODEC_AGAIN;
    }

    uint32_t total = 0;
    for (int i = 0; i < bs.iLayerNum; ++i) {
        const SLayerBSInfo* layer = &bs.sLayerInfo[i];
        for (int n = 0; n < layer->iNalCount; ++n) {
            total += (uint32_t)layer->pNalLengthInByte[n];
        }
    }
    if (total > st->pkt_cap) {
        uint8_t* fresh = (uint8_t*)realloc(st->pkt_buf, (size_t)total);
        if (!fresh) return PHX_CODEC_ERR;
        st->pkt_buf = fresh;
        st->pkt_cap = total;
    }
    uint32_t off = 0;
    for (int i = 0; i < bs.iLayerNum; ++i) {
        const SLayerBSInfo* layer = &bs.sLayerInfo[i];
        uint32_t lbytes = 0;
        for (int n = 0; n < layer->iNalCount; ++n) {
            lbytes += (uint32_t)layer->pNalLengthInByte[n];
        }
        memcpy(st->pkt_buf + off, layer->pBsBuf, lbytes);
        off += lbytes;
    }
    out_pkt->data = st->pkt_buf;
    out_pkt->size = total;
    out_pkt->pts = pts;
    out_pkt->dts = pts;
    out_pkt->is_keyframe = (bs.eFrameType == videoFrameTypeIDR) ? 1u : 0u;
    return PHX_CODEC_OK;
}

void phx_h264enc_close(void* ctx) {
    if (!ctx) return;
    PhxH264Enc* st = (PhxH264Enc*)ctx;
    if (st->enc) {
        (*st->enc)->Uninitialize(st->enc);
        WelsDestroySVCEncoder(st->enc);
    }
    free(st->pkt_buf);
    free(st);
}

#else
void*   phx_h264dec_open(int32_t t) { (void)t; return NULL; }
int32_t phx_h264dec_decode(void* c,const uint8_t* d,uint32_t s,int64_t p,PhxDecodedVideoFrame* o) { (void)c;(void)d;(void)s;(void)p;(void)o; return PHX_CODEC_UNAVAIL; }
int32_t phx_h264dec_flush(void* c, PhxDecodedVideoFrame* o) { (void)c;(void)o; return PHX_CODEC_UNAVAIL; }
void    phx_h264dec_close(void* c) { (void)c; }
void*   phx_h264enc_open(int32_t w,int32_t h,int32_t fn,int32_t fd,int32_t b,int32_t k,int32_t t) { (void)w;(void)h;(void)fn;(void)fd;(void)b;(void)k;(void)t; return NULL; }
int32_t phx_h264enc_encode(void* c,const uint8_t* y,int32_t ys,const uint8_t* u,int32_t us,const uint8_t* v,int32_t vs,int64_t p,PhxEncodedPacket* o) { (void)c;(void)y;(void)ys;(void)u;(void)us;(void)v;(void)vs;(void)p;(void)o; return PHX_CODEC_UNAVAIL; }
void    phx_h264enc_close(void* c) { (void)c; }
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
