/* Android AAudio low-latency backend (dlopen libaaudio.so). Private to phx_audio_backends.c. */
#ifndef PHX_AUDIO_AAUDIO_H
#define PHX_AUDIO_AAUDIO_H

#include "phx_audio_io.h"
#include "phx_pal.h"

#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#define PHX_AAUDIO_DIR_OUTPUT        0
#define PHX_AAUDIO_SHARING_EXCLUSIVE 0
#define PHX_AAUDIO_SHARING_SHARED    1
#define PHX_AAUDIO_FMT_PCM_FLOAT     2
#define PHX_AAUDIO_PERF_LOW_LATENCY  12
#define PHX_AAUDIO_CB_CONTINUE       0
#define PHX_AAUDIO_CB_STOP           1

#define PHX_LOAD_AA_SYM(dst, lib, sym) do { void* _s = dlsym((lib), (sym)); memcpy(&(dst), &_s, sizeof(dst)); } while (0)

static int phx_load_aaudio(PhxAAudioApi* api) {
    memset(api, 0, sizeof(*api));
    api->lib = dlopen("libaaudio.so", RTLD_LAZY | RTLD_LOCAL);
    if (!api->lib) return 0;
    PHX_LOAD_AA_SYM(api->AAudio_createStreamBuilder,                 api->lib, "AAudio_createStreamBuilder");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_delete,                 api->lib, "AAudioStreamBuilder_delete");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setDirection,           api->lib, "AAudioStreamBuilder_setDirection");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setSharingMode,         api->lib, "AAudioStreamBuilder_setSharingMode");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setFormat,              api->lib, "AAudioStreamBuilder_setFormat");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setChannelCount,        api->lib, "AAudioStreamBuilder_setChannelCount");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setSampleRate,          api->lib, "AAudioStreamBuilder_setSampleRate");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setPerformanceMode,     api->lib, "AAudioStreamBuilder_setPerformanceMode");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setFramesPerDataCallback, api->lib, "AAudioStreamBuilder_setFramesPerDataCallback");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setDataCallback,        api->lib, "AAudioStreamBuilder_setDataCallback");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_setErrorCallback,       api->lib, "AAudioStreamBuilder_setErrorCallback");
    PHX_LOAD_AA_SYM(api->AAudioStreamBuilder_openStream,             api->lib, "AAudioStreamBuilder_openStream");
    PHX_LOAD_AA_SYM(api->AAudioStream_getSampleRate,                 api->lib, "AAudioStream_getSampleRate");
    PHX_LOAD_AA_SYM(api->AAudioStream_getChannelCount,               api->lib, "AAudioStream_getChannelCount");
    PHX_LOAD_AA_SYM(api->AAudioStream_getFramesPerBurst,             api->lib, "AAudioStream_getFramesPerBurst");
    PHX_LOAD_AA_SYM(api->AAudioStream_requestStart,                  api->lib, "AAudioStream_requestStart");
    PHX_LOAD_AA_SYM(api->AAudioStream_requestStop,                   api->lib, "AAudioStream_requestStop");
    PHX_LOAD_AA_SYM(api->AAudioStream_close,                         api->lib, "AAudioStream_close");
    if (!api->AAudio_createStreamBuilder || !api->AAudioStreamBuilder_delete ||
        !api->AAudioStreamBuilder_setDataCallback || !api->AAudioStreamBuilder_setErrorCallback ||
        !api->AAudioStreamBuilder_openStream ||
        !api->AAudioStream_requestStart || !api->AAudioStream_requestStop || !api->AAudioStream_close) {
        dlclose(api->lib);
        memset(api, 0, sizeof(*api));
        return 0;
    }
    return 1;
}

static int32_t phx_aaudio_data_cb(void* stream, void* user_data, void* audio_data, int32_t num_frames) {
    (void)stream;
    PhxAudioStream* s = (PhxAudioStream*)user_data;
    if (!s || !audio_data || num_frames <= 0) return PHX_AAUDIO_CB_CONTINUE;
    if (atomic_load_explicit(&s->stop_req, memory_order_acquire)) {
        memset(audio_data, 0, (size_t)num_frames * s->channels * sizeof(float));
        return PHX_AAUDIO_CB_STOP;
    }

    uint32_t prev_fp = 0u;
    uint32_t ftz = phx_audio_enable_ftz_daz(&prev_fp);
    atomic_store_explicit(&s->ftz_daz_active, ftz, memory_order_relaxed);

    uint64_t t0 = phx_time_ns();
    if (s->cb) s->cb(NULL, (float*)audio_data, (uint32_t)num_frames, s->user_ctx);
    else memset(audio_data, 0, (size_t)num_frames * s->channels * sizeof(float));
    uint64_t dt = phx_time_ns() - t0;
    phx_audio_restore_ftz_daz(prev_fp, ftz);
    phx_audio_record_cb_timing(s, dt, (uint32_t)num_frames);
    return PHX_AAUDIO_CB_CONTINUE;
}

/* AAudio reports unplugged and rerouted devices here. The stream cannot be used again after any error. */
static void phx_aaudio_error_cb(void* stream, void* user_data, int32_t error) {
    (void)stream;
    (void)error;
    phx_audio_device_lost((PhxAudioStream*)user_data);
}

static int phx_aaudio_open_stream(PhxAudioStream* s) {
    void* builder = NULL;
    if (s->aaudio.AAudio_createStreamBuilder(&builder) != 0 || !builder) return 0;
    if (s->aaudio.AAudioStreamBuilder_setDirection)
        s->aaudio.AAudioStreamBuilder_setDirection(builder, PHX_AAUDIO_DIR_OUTPUT);
    if (s->aaudio.AAudioStreamBuilder_setSharingMode)
        s->aaudio.AAudioStreamBuilder_setSharingMode(builder,
            (s->flags & PHX_AUDIO_FLAG_EXCLUSIVE) ? PHX_AAUDIO_SHARING_EXCLUSIVE : PHX_AAUDIO_SHARING_SHARED);
    if (s->aaudio.AAudioStreamBuilder_setFormat)
        s->aaudio.AAudioStreamBuilder_setFormat(builder, PHX_AAUDIO_FMT_PCM_FLOAT);
    if (s->aaudio.AAudioStreamBuilder_setChannelCount)
        s->aaudio.AAudioStreamBuilder_setChannelCount(builder, (int32_t)s->channels);
    if (s->aaudio.AAudioStreamBuilder_setSampleRate)
        s->aaudio.AAudioStreamBuilder_setSampleRate(builder, (int32_t)s->sample_rate);
    if (s->aaudio.AAudioStreamBuilder_setPerformanceMode)
        s->aaudio.AAudioStreamBuilder_setPerformanceMode(builder, PHX_AAUDIO_PERF_LOW_LATENCY);
    if (s->aaudio.AAudioStreamBuilder_setFramesPerDataCallback)
        s->aaudio.AAudioStreamBuilder_setFramesPerDataCallback(builder, (int32_t)s->quantum_frames);
    s->aaudio.AAudioStreamBuilder_setDataCallback(builder, phx_aaudio_data_cb, s);
    s->aaudio.AAudioStreamBuilder_setErrorCallback(builder, phx_aaudio_error_cb, s);

    int32_t rc = s->aaudio.AAudioStreamBuilder_openStream(builder, &s->aaudio_stream);
    (void)s->aaudio.AAudioStreamBuilder_delete(builder);
    if (rc != 0 || !s->aaudio_stream) {
        s->aaudio_stream = NULL;
        return 0;
    }
    if (s->aaudio.AAudioStream_getFramesPerBurst) {
        int32_t burst = s->aaudio.AAudioStream_getFramesPerBurst(s->aaudio_stream);
        if (burst > 0) atomic_store_explicit(&s->latency_frames, (uint32_t)burst * 2u, memory_order_relaxed);
    }
    return 1;
}

int phx_audio_open_aaudio(PhxAudioStream* s, const PhxAudioConfig* cfg) {
    (void)cfg;
    if (!phx_load_aaudio(&s->aaudio)) return 0;
    if (!phx_aaudio_open_stream(s)) {
        dlclose(s->aaudio.lib);
        memset(&s->aaudio, 0, sizeof(s->aaudio));
        return 0;
    }

    if (s->aaudio.AAudioStream_getSampleRate) {
        int32_t actual_sr = s->aaudio.AAudioStream_getSampleRate(s->aaudio_stream);
        if (actual_sr > 0) s->sample_rate = (uint32_t)actual_sr;
    }
    if (s->aaudio.AAudioStream_getChannelCount) {
        int32_t actual_ch = s->aaudio.AAudioStream_getChannelCount(s->aaudio_stream);
        if (actual_ch > 0 && actual_ch <= 8) s->channels = (uint32_t)actual_ch;
    }
    s->backend_id = PHX_AUDIO_BACKEND_AAUDIO;
    phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), "AAudio-RT");
    phx_audio_str_copy(s->device_name, sizeof(s->device_name), "Android AAudio Low-Latency Output");
    return 1;
}

/* The builder asks for the same rate and channel count, which AAudio grants exactly or fails to open. */
int phx_audio_reopen_aaudio(PhxAudioStream* s) {
    if (s->aaudio_stream) {
        (void)s->aaudio.AAudioStream_requestStop(s->aaudio_stream);
        (void)s->aaudio.AAudioStream_close(s->aaudio_stream);
        s->aaudio_stream = NULL;
    }
    return phx_aaudio_open_stream(s);
}

int phx_audio_start_aaudio(PhxAudioStream* s) {
    if (!s->aaudio_stream || !s->aaudio.AAudioStream_requestStart) return 0;
    return s->aaudio.AAudioStream_requestStart(s->aaudio_stream) == 0;
}

void phx_audio_stop_aaudio(PhxAudioStream* s) {
    if (s->aaudio_stream && s->aaudio.AAudioStream_requestStop) {
        (void)s->aaudio.AAudioStream_requestStop(s->aaudio_stream);
    }
}

void phx_audio_close_aaudio(PhxAudioStream* s) {
    if (s->aaudio_stream && s->aaudio.AAudioStream_close) {
        (void)s->aaudio.AAudioStream_close(s->aaudio_stream);
        s->aaudio_stream = NULL;
    }
    if (s->aaudio.lib) {
        dlclose(s->aaudio.lib);
        memset(&s->aaudio, 0, sizeof(s->aaudio));
    }
}

#endif /* PHX_AUDIO_AAUDIO_H */
