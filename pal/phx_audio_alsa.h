/* Linux ALSA backend (MMAP + SCHED_FIFO). Private to phx_audio_backends.c. */
#ifndef PHX_AUDIO_ALSA_H
#define PHX_AUDIO_ALSA_H

#include "phx_audio_io.h"
#include "phx_pal.h"

#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#define PHX_ALSA_STATE_PREPARED 2   /* SND_PCM_STATE_PREPARED */
#define PHX_ALSA_MAX_FAILURES   8u  /* Recovered errors in a row before the PCM counts as lost */

static int phx_load_alsa(PhxAlsaApi* api) {
    memset(api, 0, sizeof(*api));
    api->lib = dlopen("libasound.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (!api->lib) api->lib = dlopen("libasound.so", RTLD_LAZY | RTLD_LOCAL);
    if (!api->lib) return 0;

    *(void**)(&api->snd_pcm_open)                          = dlsym(api->lib, "snd_pcm_open");
    *(void**)(&api->snd_pcm_close)                         = dlsym(api->lib, "snd_pcm_close");
    *(void**)(&api->snd_pcm_hw_params_malloc)              = dlsym(api->lib, "snd_pcm_hw_params_malloc");
    *(void**)(&api->snd_pcm_hw_params_free)                = dlsym(api->lib, "snd_pcm_hw_params_free");
    *(void**)(&api->snd_pcm_hw_params_any)                 = dlsym(api->lib, "snd_pcm_hw_params_any");
    *(void**)(&api->snd_pcm_hw_params_set_access)          = dlsym(api->lib, "snd_pcm_hw_params_set_access");
    *(void**)(&api->snd_pcm_hw_params_set_format)          = dlsym(api->lib, "snd_pcm_hw_params_set_format");
    *(void**)(&api->snd_pcm_hw_params_set_channels)        = dlsym(api->lib, "snd_pcm_hw_params_set_channels");
    *(void**)(&api->snd_pcm_hw_params_set_rate_near)       = dlsym(api->lib, "snd_pcm_hw_params_set_rate_near");
    *(void**)(&api->snd_pcm_hw_params_set_period_size_near)= dlsym(api->lib, "snd_pcm_hw_params_set_period_size_near");
    *(void**)(&api->snd_pcm_hw_params_set_buffer_size_near)= dlsym(api->lib, "snd_pcm_hw_params_set_buffer_size_near");
    *(void**)(&api->snd_pcm_hw_params)                     = dlsym(api->lib, "snd_pcm_hw_params");
    *(void**)(&api->snd_pcm_prepare)                       = dlsym(api->lib, "snd_pcm_prepare");
    *(void**)(&api->snd_pcm_start)                         = dlsym(api->lib, "snd_pcm_start");
    *(void**)(&api->snd_pcm_state)                         = dlsym(api->lib, "snd_pcm_state");
    *(void**)(&api->snd_pcm_drop)                          = dlsym(api->lib, "snd_pcm_drop");
    *(void**)(&api->snd_pcm_recover)                       = dlsym(api->lib, "snd_pcm_recover");
    *(void**)(&api->snd_pcm_wait)                          = dlsym(api->lib, "snd_pcm_wait");
    *(void**)(&api->snd_pcm_avail_update)                  = dlsym(api->lib, "snd_pcm_avail_update");
    *(void**)(&api->snd_pcm_mmap_begin)                    = dlsym(api->lib, "snd_pcm_mmap_begin");
    *(void**)(&api->snd_pcm_mmap_commit)                   = dlsym(api->lib, "snd_pcm_mmap_commit");
    *(void**)(&api->snd_pcm_writei)                        = dlsym(api->lib, "snd_pcm_writei");
    *(void**)(&api->snd_device_name_hint)                  = dlsym(api->lib, "snd_device_name_hint");
    *(void**)(&api->snd_device_name_get_hint)              = dlsym(api->lib, "snd_device_name_get_hint");
    *(void**)(&api->snd_device_name_free_hint)             = dlsym(api->lib, "snd_device_name_free_hint");
    *(void**)(&api->snd_lib_error_set_local)               = dlsym(api->lib, "snd_lib_error_set_local");
    if (!api->snd_pcm_open || !api->snd_pcm_close || !api->snd_pcm_hw_params || !api->snd_pcm_state) {
        dlclose(api->lib);
        memset(api, 0, sizeof(*api));
        return 0;
    }
    return 1;
}

/* Renders and queues one period. Returns the frames queued on a running PCM, 0 if there was nothing to do
 * or the PCM has not started yet, or a negative ALSA error. */
static phx_snd_pcm_sframes_t phx_alsa_render_mmap(PhxAudioStream* s) {
    int wrc = s->alsa.snd_pcm_wait(s->alsa_pcm, 20);
    if (wrc < 0) return wrc;
    phx_snd_pcm_sframes_t avail = s->alsa.snd_pcm_avail_update(s->alsa_pcm);
    if (avail < 0) return avail;
    phx_snd_pcm_uframes_t todo = (phx_snd_pcm_uframes_t)s->quantum_frames;
    if ((phx_snd_pcm_uframes_t)avail < todo) todo = (phx_snd_pcm_uframes_t)avail;
    if (todo == 0u) return 0;
    const PhxSndPcmChannelArea* areas = NULL;
    phx_snd_pcm_uframes_t offset = 0u;
    phx_snd_pcm_uframes_t frames = todo;
    int brc = s->alsa.snd_pcm_mmap_begin(s->alsa_pcm, &areas, &offset, &frames);
    if (brc < 0) return brc;
    if (!areas || frames == 0u) return 0;
    float* dst = (float*)((uint8_t*)areas[0].addr + (offset * (areas[0].step / 8u)));
    uint64_t t0 = phx_time_ns();
    if (s->cb) s->cb(NULL, dst, (uint32_t)frames, s->user_ctx);
    else memset(dst, 0, (size_t)frames * s->channels * sizeof(float));
    uint64_t dt = phx_time_ns() - t0;
    phx_snd_pcm_sframes_t cmt = s->alsa.snd_pcm_mmap_commit(s->alsa_pcm, offset, frames);
    if (cmt < 0) return cmt;
    phx_audio_record_cb_timing(s, dt, (uint32_t)cmt);
    /* Unlike writei, a commit never starts the PCM. Start it once the buffer is full. */
    if (s->alsa.snd_pcm_state(s->alsa_pcm) == PHX_ALSA_STATE_PREPARED) {
        if (cmt < avail) return 0;
        int src = s->alsa.snd_pcm_start(s->alsa_pcm);
        if (src < 0) return src;
    }
    return cmt;
}

static phx_snd_pcm_sframes_t phx_alsa_render_rw(PhxAudioStream* s) {
    uint64_t t0 = phx_time_ns();
    if (s->cb) s->cb(NULL, s->alsa_stage_buf, s->quantum_frames, s->user_ctx);
    else memset(s->alsa_stage_buf, 0, (size_t)s->quantum_frames * s->channels * sizeof(float));
    uint64_t dt = phx_time_ns() - t0;
    phx_snd_pcm_sframes_t wr = s->alsa.snd_pcm_writei(s->alsa_pcm, s->alsa_stage_buf, s->quantum_frames);
    if (wr >= 0) phx_audio_record_cb_timing(s, dt, (uint32_t)wr);
    return wr;
}

static void* phx_alsa_worker(void* raw) {
    PhxAudioStream* s = (PhxAudioStream*)raw;
    /* Request SCHED_FIFO real-time scheduling; degrade silently if unprivileged. */
    struct sched_param sp;
    memset(&sp, 0, sizeof(sp));
    sp.sched_priority = 60;
    (void)pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);

    uint32_t prev_fp = 0u;
    uint32_t ftz = phx_audio_enable_ftz_daz(&prev_fp);
    atomic_store_explicit(&s->ftz_daz_active, ftz, memory_order_relaxed);

    const int use_mmap = s->alsa_use_mmap && s->alsa.snd_pcm_mmap_begin && s->alsa.snd_pcm_mmap_commit;
    uint32_t failures = 0u;
    while (!atomic_load_explicit(&s->stop_req, memory_order_acquire) &&
           !atomic_load_explicit(&s->device_lost, memory_order_acquire)) {
        phx_snd_pcm_sframes_t n = use_mmap ? phx_alsa_render_mmap(s) : phx_alsa_render_rw(s);
        if (n > 0) failures = 0u;
        if (n >= 0) continue;
        atomic_fetch_add_explicit(&s->xruns, 1u, memory_order_relaxed);
        /* recover returns the error of a removed device unchanged. The limit catches a PCM that recovers
         * every time and still never plays, which would otherwise spin here under SCHED_FIFO. */
        if (s->alsa.snd_pcm_recover(s->alsa_pcm, (int)n, 1) < 0 || ++failures == PHX_ALSA_MAX_FAILURES) {
            phx_audio_device_lost(s);
        }
    }
    return NULL;
}

/* Opens s->alsa_pcm. rate and period hold the wanted values and return the granted ones. */
static int phx_alsa_open_pcm(PhxAudioStream* s, const char* dev, unsigned int* rate, phx_snd_pcm_uframes_t* period) {
    void* pcm = NULL;
    if (s->alsa.snd_pcm_open(&pcm, dev, 0, 0) < 0) return 0;
    void* hw = NULL;
    int rc = s->alsa.snd_pcm_hw_params_malloc(&hw);
    if (rc >= 0) {
        s->alsa.snd_pcm_hw_params_any(pcm, hw);
        s->alsa_use_mmap = s->alsa.snd_pcm_hw_params_set_access(pcm, hw, 0 /* MMAP_INTERLEAVED */) == 0;
        if (!s->alsa_use_mmap) rc = s->alsa.snd_pcm_hw_params_set_access(pcm, hw, 3 /* RW_INTERLEAVED */);
        if (rc >= 0) rc = s->alsa.snd_pcm_hw_params_set_format(pcm, hw, 14 /* FLOAT_LE */);
        if (rc >= 0) rc = s->alsa.snd_pcm_hw_params_set_channels(pcm, hw, s->channels);
        if (rc >= 0) {
            int dir = 0;
            phx_snd_pcm_uframes_t buffer = *period * 2u;
            s->alsa.snd_pcm_hw_params_set_rate_near(pcm, hw, rate, &dir);
            s->alsa.snd_pcm_hw_params_set_period_size_near(pcm, hw, period, &dir);
            s->alsa.snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer);
            rc = s->alsa.snd_pcm_hw_params(pcm, hw);
            atomic_store_explicit(&s->latency_frames, (uint32_t)buffer, memory_order_relaxed);
        }
        s->alsa.snd_pcm_hw_params_free(hw);
    }
    if (rc < 0) {
        s->alsa.snd_pcm_close(pcm);
        return 0;
    }
    s->alsa_pcm = pcm;
    return 1;
}

int phx_audio_open_alsa(PhxAudioStream* s, const PhxAudioConfig* cfg) {
    if (!phx_load_alsa(&s->alsa)) return 0;
    const char* dev = (cfg->device_id && cfg->device_id[0]) ? cfg->device_id : "default";
    unsigned int rate = s->sample_rate;
    phx_snd_pcm_uframes_t period = (phx_snd_pcm_uframes_t)s->quantum_frames;
    if (!phx_alsa_open_pcm(s, dev, &rate, &period)) {
        dlclose(s->alsa.lib);
        memset(&s->alsa, 0, sizeof(s->alsa));
        return 0;
    }
    s->sample_rate = rate;
    s->quantum_frames = (uint32_t)period;
    s->alsa_stage_buf = (float*)phx_alloc_zeroed((uint64_t)s->quantum_frames * s->channels * sizeof(float), 64u);
    s->backend_id = PHX_AUDIO_BACKEND_ALSA;
    phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), s->alsa_use_mmap ? "ALSA-MMAP" : "ALSA-RW");
    phx_audio_str_copy(s->device_name, sizeof(s->device_name), dev);
    return 1;
}

/* A failed snd_pcm_open can log eight lines, and a missing device is retried ten times a second. */
static void phx_alsa_mute(const char* file, int line, const char* func, int err, const char* fmt, va_list arg) {
    (void)file;
    (void)line;
    (void)func;
    (void)err;
    (void)fmt;
    (void)arg;
}

int phx_audio_reopen_alsa(PhxAudioStream* s) {
    phx_audio_stop_alsa(s);
    if (s->alsa_pcm) s->alsa.snd_pcm_close(s->alsa_pcm);
    s->alsa_pcm = NULL;
    /* The handler is local to the calling thread. */
    if (s->alsa.snd_lib_error_set_local) (void)s->alsa.snd_lib_error_set_local(phx_alsa_mute);

    unsigned int rate = s->sample_rate;
    phx_snd_pcm_uframes_t period = (phx_snd_pcm_uframes_t)s->quantum_frames;
    if (!phx_alsa_open_pcm(s, s->device_name, &rate, &period)) return 0;
    if (rate == s->sample_rate) return 1;
    s->alsa.snd_pcm_close(s->alsa_pcm);
    s->alsa_pcm = NULL;
    return 0;
}

int phx_audio_start_alsa(PhxAudioStream* s) {
    /* phx_audio_stop drops the PCM, which has to be prepared again. The worker reports a failure. */
    (void)s->alsa.snd_pcm_prepare(s->alsa_pcm);
    if (pthread_create(&s->alsa_thread, NULL, phx_alsa_worker, s) != 0) return 0;
    s->alsa_thread_started = 1;
    return 1;
}

void phx_audio_stop_alsa(PhxAudioStream* s) {
    if (s->alsa_thread_started) {
        pthread_join(s->alsa_thread, NULL);
        s->alsa_thread_started = 0;
    }
    if (s->alsa_pcm && s->alsa.snd_pcm_drop) s->alsa.snd_pcm_drop(s->alsa_pcm);
}

void phx_audio_close_alsa(PhxAudioStream* s) {
    if (s->alsa_pcm && s->alsa.snd_pcm_close) s->alsa.snd_pcm_close(s->alsa_pcm);
    if (s->alsa_stage_buf) phx_free_aligned(s->alsa_stage_buf);
    if (s->alsa.lib) dlclose(s->alsa.lib);
}

#endif /* PHX_AUDIO_ALSA_H */
