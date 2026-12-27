#define _POSIX_C_SOURCE 200809L

#include "phx_codecs.h"

#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifdef PHX_HAVE_DAV1D
#include <dav1d/dav1d.h>
#endif

#ifdef PHX_HAVE_SVTAV1
#include <EbSvtAv1Enc.h>
#endif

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
