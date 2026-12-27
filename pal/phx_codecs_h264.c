#define _POSIX_C_SOURCE 200809L

#include "phx_codecs.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#ifdef PHX_HAVE_OPENH264
#include <wels/codec_api.h>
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
