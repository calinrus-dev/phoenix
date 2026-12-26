/* Phoenix Clean-Room Audio Backends: Linux ALSA, Win32 WASAPI, macOS CoreAudio, Android AAudio, Device Probe.
 * MIT OR Apache-2.0 — 100% runtime dynamic loading (`dlopen` / `LoadLibraryA`), zero hard links.
 */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "phx_audio_io.h"
#include "phx_pal.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#endif

/* ==================== Linux ALSA Backend (MMAP + SCHED_FIFO) ==================== */

#if defined(__linux__) && !defined(__ANDROID__)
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
#endif

/* ==================== macOS CoreAudio (AudioUnit DefaultOutput via dlopen) ==================== */

#if defined(__APPLE__)
#define PHX_CA_TYPE_OUTPUT           0x61756F75u /* 'auou' */
#define PHX_CA_SUBTYPE_DEF_OUTPUT    0x64656620u /* 'def ' */
#define PHX_CA_MANUFACTURER_APPLE    0x6170706Cu /* 'appl' */
#define PHX_CA_FORMAT_LINEAR_PCM     0x6C70636Du /* 'lpcm' */
#define PHX_CA_FMT_FLOAT_PACKED      9u          /* kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked */
#define PHX_CA_PROP_STREAM_FORMAT    8u          /* kAudioUnitProperty_StreamFormat */
#define PHX_CA_PROP_RENDER_CALLBACK  23u         /* kAudioUnitProperty_SetRenderCallback */
#define PHX_CA_PROP_IS_RUNNING       2001u       /* kAudioOutputUnitProperty_IsRunning */
#define PHX_CA_SCOPE_GLOBAL          0u          /* kAudioUnitScope_Global */
#define PHX_CA_SCOPE_INPUT           1u          /* kAudioUnitScope_Input */

typedef struct {
    uint32_t componentType;
    uint32_t componentSubType;
    uint32_t componentManufacturer;
    uint32_t componentFlags;
    uint32_t componentFlagsMask;
} PhxCaComponentDesc;

typedef struct {
    double   mSampleRate;
    uint32_t mFormatID;
    uint32_t mFormatFlags;
    uint32_t mBytesPerPacket;
    uint32_t mFramesPerPacket;
    uint32_t mBytesPerFrame;
    uint32_t mChannelsPerFrame;
    uint32_t mBitsPerChannel;
    uint32_t mReserved;
} PhxCaStreamDesc;

typedef struct {
    uint32_t mNumberChannels;
    uint32_t mDataByteSize;
    void*    mData;
} PhxCaAudioBuffer;

typedef struct {
    uint32_t         mNumberBuffers;
    PhxCaAudioBuffer mBuffers[1];
} PhxCaAudioBufferList;

typedef int32_t (*PhxCaRenderProc)(
    void*       in_ref_con,
    uint32_t*   io_action_flags,
    const void* in_time_stamp,
    uint32_t    in_bus_number,
    uint32_t    in_number_frames,
    void*       io_data
);

typedef struct {
    PhxCaRenderProc inputProc;
    void*           inputProcRefCon;
} PhxCaRenderCbStruct;

_Static_assert(sizeof(PhxCaComponentDesc) == 20, "AudioComponentDescription ABI mismatch");
_Static_assert(sizeof(PhxCaStreamDesc) == 40, "AudioStreamBasicDescription ABI mismatch");
_Static_assert(sizeof(PhxCaAudioBuffer) == 16, "AudioBuffer ABI mismatch");
_Static_assert(sizeof(PhxCaAudioBufferList) == 24, "AudioBufferList ABI mismatch");
_Static_assert(offsetof(PhxCaAudioBufferList, mBuffers) == 8, "AudioBufferList.mBuffers offset mismatch");
_Static_assert(sizeof(PhxCaRenderCbStruct) == 16, "AURenderCallbackStruct ABI mismatch");

#define PHX_LOAD_CA_SYM(dst, lib, sym) do { void* _s = dlsym((lib), (sym)); memcpy(&(dst), &_s, sizeof(dst)); } while (0)

static int phx_load_coreaudio(PhxCoreAudioApi* api) {
    memset(api, 0, sizeof(*api));
    api->lib = dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_LAZY | RTLD_LOCAL);
    if (!api->lib) return 0;
    PHX_LOAD_CA_SYM(api->AudioComponentFindNext,        api->lib, "AudioComponentFindNext");
    PHX_LOAD_CA_SYM(api->AudioComponentInstanceNew,     api->lib, "AudioComponentInstanceNew");
    PHX_LOAD_CA_SYM(api->AudioComponentInstanceDispose, api->lib, "AudioComponentInstanceDispose");
    PHX_LOAD_CA_SYM(api->AudioUnitSetProperty,          api->lib, "AudioUnitSetProperty");
    PHX_LOAD_CA_SYM(api->AudioUnitGetProperty,          api->lib, "AudioUnitGetProperty");
    PHX_LOAD_CA_SYM(api->AudioUnitAddPropertyListener,  api->lib, "AudioUnitAddPropertyListener");
    PHX_LOAD_CA_SYM(api->AudioUnitInitialize,           api->lib, "AudioUnitInitialize");
    PHX_LOAD_CA_SYM(api->AudioUnitUninitialize,         api->lib, "AudioUnitUninitialize");
    PHX_LOAD_CA_SYM(api->AudioOutputUnitStart,          api->lib, "AudioOutputUnitStart");
    PHX_LOAD_CA_SYM(api->AudioOutputUnitStop,           api->lib, "AudioOutputUnitStop");
    if (!api->AudioComponentFindNext || !api->AudioComponentInstanceNew ||
        !api->AudioComponentInstanceDispose || !api->AudioUnitSetProperty ||
        !api->AudioUnitGetProperty || !api->AudioUnitAddPropertyListener ||
        !api->AudioUnitInitialize || !api->AudioUnitUninitialize ||
        !api->AudioOutputUnitStart || !api->AudioOutputUnitStop) {
        dlclose(api->lib);
        memset(api, 0, sizeof(*api));
        return 0;
    }
    return 1;
}

static int32_t phx_coreaudio_render_cb(
    void*       in_ref_con,
    uint32_t*   io_action_flags,
    const void* in_time_stamp,
    uint32_t    in_bus_number,
    uint32_t    in_number_frames,
    void*       io_data
) {
    (void)io_action_flags;
    (void)in_time_stamp;
    (void)in_bus_number;
    PhxAudioStream* s = (PhxAudioStream*)in_ref_con;
    PhxCaAudioBufferList* abl = (PhxCaAudioBufferList*)io_data;
    if (!s || !abl || abl->mNumberBuffers == 0u || !abl->mBuffers[0].mData) return 0;

    uint32_t prev_fp = 0u;
    uint32_t ftz = phx_audio_enable_ftz_daz(&prev_fp);
    atomic_store_explicit(&s->ftz_daz_active, ftz, memory_order_relaxed);

    const uint32_t stride = s->channels * (uint32_t)sizeof(float);
    uint32_t max_frames = stride > 0u ? (abl->mBuffers[0].mDataByteSize / stride) : 0u;
    uint32_t frames = in_number_frames <= max_frames ? in_number_frames : max_frames;
    float* dst = (float*)abl->mBuffers[0].mData;

    uint64_t t0 = phx_time_ns();
    if (s->cb && frames > 0u && !atomic_load_explicit(&s->stop_req, memory_order_acquire)) {
        s->cb(NULL, dst, frames, s->user_ctx);
    } else if (frames > 0u) {
        memset(dst, 0, (size_t)frames * stride);
    }
    uint64_t dt = phx_time_ns() - t0;
    phx_audio_restore_ftz_daz(prev_fp, ftz);
    if (frames > 0u) phx_audio_record_cb_timing(s, dt, frames);
    return 0;
}

static int phx_ca_is_running(PhxAudioStream* s, void* unit) {
    uint32_t running = 0u;
    uint32_t size = (uint32_t)sizeof(running);
    return s->ca.AudioUnitGetProperty(unit, PHX_CA_PROP_IS_RUNNING, PHX_CA_SCOPE_GLOBAL, 0u, &running, &size) == 0 && running;
}

static void phx_coreaudio_running_cb(void* in_ref_con, void* in_unit, uint32_t in_id, uint32_t in_scope, uint32_t in_elem) {
    (void)in_id;
    (void)in_scope;
    (void)in_elem;
    PhxAudioStream* s = (PhxAudioStream*)in_ref_con;
    if (!phx_ca_is_running(s, in_unit)) phx_audio_device_lost(s);
}

static void phx_ca_close_unit(PhxAudioStream* s) {
    if (!s->ca_unit) return;
    if (s->ca_initialized) (void)s->ca.AudioUnitUninitialize(s->ca_unit);
    s->ca_initialized = 0;
    (void)s->ca.AudioComponentInstanceDispose(s->ca_unit);
    s->ca_unit = NULL;
}

static int phx_ca_open_unit(PhxAudioStream* s) {
    PhxCaComponentDesc desc = {
        PHX_CA_TYPE_OUTPUT, PHX_CA_SUBTYPE_DEF_OUTPUT, PHX_CA_MANUFACTURER_APPLE, 0u, 0u
    };
    void* comp = s->ca.AudioComponentFindNext(NULL, &desc);
    if (!comp || s->ca.AudioComponentInstanceNew(comp, &s->ca_unit) != 0 || !s->ca_unit) {
        s->ca_unit = NULL;
        return 0;
    }

    const uint32_t bpf = s->channels * (uint32_t)sizeof(float);
    PhxCaStreamDesc asbd;
    memset(&asbd, 0, sizeof(asbd));
    asbd.mSampleRate       = (double)s->sample_rate;
    asbd.mFormatID         = PHX_CA_FORMAT_LINEAR_PCM;
    asbd.mFormatFlags      = PHX_CA_FMT_FLOAT_PACKED;
    asbd.mBytesPerPacket   = bpf;
    asbd.mFramesPerPacket  = 1u;
    asbd.mBytesPerFrame    = bpf;
    asbd.mChannelsPerFrame = s->channels;
    asbd.mBitsPerChannel   = 32u;

    PhxCaRenderCbStruct cb_s = { phx_coreaudio_render_cb, s };
    if (s->ca.AudioUnitSetProperty(s->ca_unit, PHX_CA_PROP_STREAM_FORMAT, PHX_CA_SCOPE_INPUT, 0u, &asbd, (uint32_t)sizeof(asbd)) != 0 ||
        s->ca.AudioUnitSetProperty(s->ca_unit, PHX_CA_PROP_RENDER_CALLBACK, PHX_CA_SCOPE_INPUT, 0u, &cb_s, (uint32_t)sizeof(cb_s)) != 0 ||
        s->ca.AudioUnitInitialize(s->ca_unit) != 0) {
        phx_ca_close_unit(s);
        return 0;
    }
    s->ca_initialized = 1;
    (void)s->ca.AudioUnitAddPropertyListener(s->ca_unit, PHX_CA_PROP_IS_RUNNING, phx_coreaudio_running_cb, s);
    return 1;
}

int phx_audio_open_coreaudio(PhxAudioStream* s, const PhxAudioConfig* cfg) {
    (void)cfg;
    if (!phx_load_coreaudio(&s->ca)) return 0;
    if (!phx_ca_open_unit(s)) {
        dlclose(s->ca.lib);
        memset(&s->ca, 0, sizeof(s->ca));
        return 0;
    }

    atomic_store_explicit(&s->latency_frames, s->quantum_frames, memory_order_relaxed);
    s->backend_id = PHX_AUDIO_BACKEND_COREAUDIO;
    phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), "CoreAudio-AU");
    phx_audio_str_copy(s->device_name, sizeof(s->device_name), "macOS CoreAudio DefaultOutput");
    return 1;
}

int phx_audio_reopen_coreaudio(PhxAudioStream* s) {
    /* The default output unit follows a new default device by itself. Replace it only if it stayed stopped. */
    if (s->ca_unit && phx_ca_is_running(s, s->ca_unit)) return 1;
    phx_ca_close_unit(s);
    return phx_ca_open_unit(s);
}

int phx_audio_start_coreaudio(PhxAudioStream* s) {
    if (!s->ca_unit || !s->ca.AudioOutputUnitStart) return 0;
    return s->ca.AudioOutputUnitStart(s->ca_unit) == 0;
}

void phx_audio_stop_coreaudio(PhxAudioStream* s) {
    if (s->ca_unit && s->ca.AudioOutputUnitStop) (void)s->ca.AudioOutputUnitStop(s->ca_unit);
}

void phx_audio_close_coreaudio(PhxAudioStream* s) {
    phx_ca_close_unit(s);
    if (s->ca.lib) {
        dlclose(s->ca.lib);
        memset(&s->ca, 0, sizeof(s->ca));
    }
}
#endif

/* ==================== Android AAudio Low-Latency Backend (dlopen libaaudio.so) ==================== */

#if defined(__ANDROID__)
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
#endif

/* ==================== Windows WASAPI Low-Latency Backend (`#ifdef _WIN32`) ==================== */

#if defined(_WIN32)
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <objbase.h>

static const GUID PHX_CLSID_MMDeviceEnumerator = {
    0xbcde0395u, 0xe52fu, 0x467cu, { 0x8eu, 0x3du, 0xc4u, 0x57u, 0x92u, 0x91u, 0x69u, 0x2eu }
};
static const GUID PHX_IID_IMMDeviceEnumerator = {
    0xa95664d2u, 0x9614u, 0x4f35u, { 0xa7u, 0x46u, 0xdeu, 0x8du, 0xb6u, 0x36u, 0x17u, 0xe6u }
};
static const GUID PHX_IID_IAudioClient3 = {
    0x7ed4ee07u, 0x8e67u, 0x4cd4u, { 0x8cu, 0x1au, 0x2bu, 0x7au, 0x59u, 0x87u, 0xadu, 0x42u }
};
static const GUID PHX_IID_IAudioRenderClient = {
    0xf294acfcU, 0x3146u, 0x4483u, { 0xa7u, 0xbfu, 0xadu, 0xdcu, 0xa7u, 0xc2u, 0x60u, 0xe2u }
};

/* Speaker masks for 1 to 8 channels: mono, stereo, 3.0, quad, 5.0, 5.1, 6.1 and 7.1. */
static const DWORD PHX_WASAPI_SPEAKERS[8] = { 0x4u, 0x3u, 0x7u, 0x33u, 0x37u, 0x3Fu, 0x13Fu, 0x63Fu };

typedef HANDLE (WINAPI *PhxAvSetMmThreadCharsA)(LPCSTR, LPDWORD);
typedef BOOL   (WINAPI *PhxAvRevertMmThreadChars)(HANDLE);

/* Never uninitialized: the endpoint interfaces can outlive the thread that created them. */
static void phx_wasapi_co_init(PhxAudioStream* s) {
    HRESULT (WINAPI *co_init)(LPVOID, DWORD) = NULL;
    FARPROC p_init = GetProcAddress((HMODULE)s->wasapi_ole, "CoInitializeEx");
    memcpy(&co_init, &p_init, sizeof(co_init));
    if (co_init) (void)co_init(NULL, COINIT_MULTITHREADED);
}

static void phx_wasapi_release(PhxAudioStream* s) {
    if (s->wasapi_render) ((IAudioRenderClient*)s->wasapi_render)->lpVtbl->Release((IAudioRenderClient*)s->wasapi_render);
    if (s->wasapi_client) ((IAudioClient3*)s->wasapi_client)->lpVtbl->Release((IAudioClient3*)s->wasapi_client);
    s->wasapi_render = NULL;
    s->wasapi_client = NULL;
}

/* Opens the current default endpoint. If it mixes at another rate or channel count, the audio engine
 * converts from the stream format, so the callback always gets the format from phx_audio_open. */
static int phx_wasapi_acquire(PhxAudioStream* s) {
    HRESULT (WINAPI *co_create)(REFCLSID, LPUNKNOWN, DWORD, REFIID, LPVOID*) = NULL;
    void (WINAPI *co_free)(LPVOID) = NULL;
    {
        FARPROC p_create = GetProcAddress((HMODULE)s->wasapi_ole, "CoCreateInstance");
        FARPROC p_free   = GetProcAddress((HMODULE)s->wasapi_ole, "CoTaskMemFree");
        memcpy(&co_create, &p_create, sizeof(co_create));
        memcpy(&co_free, &p_free, sizeof(co_free));
    }
    if (!co_create || !co_free) return 0;

    IMMDeviceEnumerator* en = NULL;
    IMMDevice* dev = NULL;
    IAudioClient3* client = NULL;
    IAudioRenderClient* render = NULL;
    if (FAILED(co_create(&PHX_CLSID_MMDeviceEnumerator, NULL, CLSCTX_ALL, &PHX_IID_IMMDeviceEnumerator, (void**)&en))) return 0;
    if (FAILED(en->lpVtbl->GetDefaultAudioEndpoint(en, eRender, eConsole, &dev))) { en->lpVtbl->Release(en); return 0; }
    HRESULT hr = dev->lpVtbl->Activate(dev, &PHX_IID_IAudioClient3, CLSCTX_ALL, NULL, (void**)&client);
    dev->lpVtbl->Release(dev);
    en->lpVtbl->Release(en);
    if (FAILED(hr) || !client) return 0;

    WAVEFORMATEX* mix = NULL;
    if (FAILED(client->lpVtbl->GetMixFormat(client, &mix)) || !mix) { client->lpVtbl->Release(client); return 0; }
    UINT32 def_p = 0, fund_p = 0, min_p = 0, max_p = 0;
    if (mix->nSamplesPerSec != s->sample_rate || mix->nChannels != s->channels) {
        mix->nSamplesPerSec = s->sample_rate;
        mix->nChannels = (WORD)s->channels;
        mix->nBlockAlign = (WORD)(s->channels * sizeof(float));
        mix->nAvgBytesPerSec = s->sample_rate * mix->nBlockAlign;
        ((WAVEFORMATEXTENSIBLE*)mix)->dwChannelMask = PHX_WASAPI_SPEAKERS[s->channels - 1u];
        hr = client->lpVtbl->Initialize(client, AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
            0, 0, mix, NULL);
    } else if (SUCCEEDED(client->lpVtbl->GetSharedModeEnginePeriod(client, mix, &def_p, &fund_p, &min_p, &max_p))) {
        UINT32 period = (s->quantum_frames >= min_p && s->quantum_frames <= max_p) ? s->quantum_frames : min_p;
        hr = client->lpVtbl->InitializeSharedAudioStream(client, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, period, mix, NULL);
    } else {
        hr = client->lpVtbl->Initialize(client, (s->flags & PHX_AUDIO_FLAG_EXCLUSIVE) ? AUDCLNT_SHAREMODE_EXCLUSIVE : AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK, 0, 0, mix, NULL);
    }
    co_free(mix);
    UINT32 buf_frames = 0;
    if (SUCCEEDED(hr)) hr = client->lpVtbl->SetEventHandle(client, (HANDLE)s->wasapi_event);
    if (SUCCEEDED(hr)) hr = client->lpVtbl->GetBufferSize(client, &buf_frames);
    if (SUCCEEDED(hr)) hr = client->lpVtbl->GetService(client, &PHX_IID_IAudioRenderClient, (void**)&render);
    if (FAILED(hr)) {
        client->lpVtbl->Release(client);
        return 0;
    }
    s->wasapi_client = client;
    s->wasapi_render = render;
    s->wasapi_buf_frames = buf_frames;
    atomic_store_explicit(&s->latency_frames, buf_frames, memory_order_relaxed);
    return 1;
}

/* Waits and then makes one attempt. The caller retries until the stream stops. */
static void phx_wasapi_recover(PhxAudioStream* s) {
    HANDLE ev = (HANDLE)s->wasapi_event;
    if (s->wasapi_client) (void)((IAudioClient3*)s->wasapi_client)->lpVtbl->Stop((IAudioClient3*)s->wasapi_client);
    phx_wasapi_release(s);
    ResetEvent(ev); /* The released client may have left it signaled */
    WaitForSingleObject(ev, PHX_AUDIO_RETRY_MS); /* phx_audio_stop_wasapi signals it to cut the wait short */
    if (atomic_load_explicit(&s->stop_req, memory_order_acquire) || !phx_wasapi_acquire(s)) return;
    IAudioClient3* client = (IAudioClient3*)s->wasapi_client;
    if (FAILED(client->lpVtbl->Start(client))) return;
    atomic_fetch_add_explicit(&s->reconnect_count, 1u, memory_order_relaxed);
    atomic_store_explicit(&s->device_lost, 0u, memory_order_release);
}

static DWORD WINAPI phx_wasapi_worker(LPVOID raw) {
    PhxAudioStream* s = (PhxAudioStream*)raw;
    HANDLE mmcss = NULL;
    DWORD task_idx = 0;
    PhxAvSetMmThreadCharsA set_mm = NULL;
    PhxAvRevertMmThreadChars rev_mm = NULL;
    if (s->wasapi_avrt) {
        FARPROC p_set = GetProcAddress((HMODULE)s->wasapi_avrt, "AvSetMmThreadCharacteristicsA");
        FARPROC p_rev = GetProcAddress((HMODULE)s->wasapi_avrt, "AvRevertMmThreadCharacteristics");
        memcpy(&set_mm, &p_set, sizeof(set_mm));
        memcpy(&rev_mm, &p_rev, sizeof(rev_mm));
    }
    if (set_mm) mmcss = set_mm("Pro Audio", &task_idx);

    uint32_t prev_fp = 0u;
    uint32_t ftz = phx_audio_enable_ftz_daz(&prev_fp);
    atomic_store_explicit(&s->ftz_daz_active, ftz, memory_order_relaxed);

    HANDLE ev = (HANDLE)s->wasapi_event;
    phx_wasapi_co_init(s);

    while (!atomic_load_explicit(&s->stop_req, memory_order_acquire)) {
        if (atomic_load_explicit(&s->device_lost, memory_order_acquire)) {
            phx_wasapi_recover(s);
            continue;
        }
        IAudioClient3* client = (IAudioClient3*)s->wasapi_client;
        IAudioRenderClient* render = (IAudioRenderClient*)s->wasapi_render;
        const DWORD wait = WaitForSingleObject(ev, 50);
        UINT32 padding = 0;
        /* A removed endpoint may never signal the event again, so ask after a timeout too. On a started
         * client this call only fails when the endpoint or the audio service is gone. */
        if (FAILED(client->lpVtbl->GetCurrentPadding(client, &padding))) {
            phx_audio_device_lost(s);
            continue;
        }
        if (wait != WAIT_OBJECT_0) continue;
        UINT32 avail = (padding < s->wasapi_buf_frames) ? (s->wasapi_buf_frames - padding) : 0;
        if (avail == 0) continue;
        BYTE* dst = NULL;
        if (SUCCEEDED(render->lpVtbl->GetBuffer(render, avail, &dst)) && dst) {
            uint64_t t0 = phx_time_ns();
            if (s->cb) s->cb(NULL, (float*)dst, avail, s->user_ctx);
            else memset(dst, 0, (size_t)avail * s->channels * sizeof(float));
            uint64_t dt = phx_time_ns() - t0;
            render->lpVtbl->ReleaseBuffer(render, avail, 0);
            phx_audio_record_cb_timing(s, dt, avail);
        }
    }
    if (mmcss && rev_mm) rev_mm(mmcss);
    return 0;
}

int phx_audio_open_wasapi(PhxAudioStream* s, const PhxAudioConfig* cfg) {
    (void)cfg;
    s->wasapi_ole = LoadLibraryA("ole32.dll");
    s->wasapi_avrt = LoadLibraryA("avrt.dll");
    if (!s->wasapi_ole) return 0;
    phx_wasapi_co_init(s);
    s->wasapi_event = CreateEventA(NULL, FALSE, FALSE, NULL);
    if (!s->wasapi_event || !phx_wasapi_acquire(s)) {
        phx_audio_close_wasapi(s);
        return 0;
    }
    s->backend_id = PHX_AUDIO_BACKEND_WASAPI;
    phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), "WASAPI-IAudioClient3");
    phx_audio_str_copy(s->device_name, sizeof(s->device_name), "Windows Default Audio Endpoint");
    return 1;
}

int phx_audio_start_wasapi(PhxAudioStream* s) {
    IAudioClient3* client = (IAudioClient3*)s->wasapi_client;
    /* The worker replaces an endpoint that went away while the stream was stopped. */
    if (!client || FAILED(client->lpVtbl->Start(client))) phx_audio_device_lost(s);
    s->wasapi_thread = CreateThread(NULL, 0, phx_wasapi_worker, s, 0, NULL);
    return s->wasapi_thread != NULL;
}

void phx_audio_stop_wasapi(PhxAudioStream* s) {
    if (s->wasapi_thread) {
        SetEvent((HANDLE)s->wasapi_event);
        /* No timeout: the worker uses the stream until it returns, even from a slow endpoint call. */
        WaitForSingleObject((HANDLE)s->wasapi_thread, INFINITE);
        CloseHandle((HANDLE)s->wasapi_thread);
        s->wasapi_thread = NULL;
    }
    if (s->wasapi_client) ((IAudioClient3*)s->wasapi_client)->lpVtbl->Stop((IAudioClient3*)s->wasapi_client);
}

void phx_audio_close_wasapi(PhxAudioStream* s) {
    phx_wasapi_release(s);
    if (s->wasapi_event) CloseHandle((HANDLE)s->wasapi_event);
    if (s->wasapi_avrt) FreeLibrary((HMODULE)s->wasapi_avrt);
    if (s->wasapi_ole) FreeLibrary((HMODULE)s->wasapi_ole);
}
#endif

/* ==================== Audio Device Discovery (`phoenix devices`) ==================== */

int32_t phx_audio_probe_devices(PhxAudioDeviceList* out_list) {
    if (!out_list) return PHX_AUDIO_ERR_INVALID;
    memset(out_list, 0, sizeof(*out_list));

#if defined(_WIN32)
    HMODULE ole = LoadLibraryA("ole32.dll");
    if (ole) {
        out_list->wasapi_available = 1u;
        PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
        d->backend_id = PHX_AUDIO_BACKEND_WASAPI;
        d->is_default = 1u;
        d->supports_playback = 1u;
        d->supports_capture = 1u;
        d->default_sample_rate = 48000u;
        d->max_channels = 8u;
        phx_audio_str_copy(d->id, sizeof(d->id), "wasapi:default");
        phx_audio_str_copy(d->name, sizeof(d->name), "WASAPI Low-Latency Default (IAudioClient3)");
        FreeLibrary(ole);
    }
#elif defined(__APPLE__)
    PhxCoreAudioApi ca;
    if (phx_load_coreaudio(&ca)) {
        PhxCaComponentDesc desc = {
            PHX_CA_TYPE_OUTPUT, PHX_CA_SUBTYPE_DEF_OUTPUT, PHX_CA_MANUFACTURER_APPLE, 0u, 0u
        };
        if (ca.AudioComponentFindNext(NULL, &desc) != NULL && out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
            PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
            d->backend_id = PHX_AUDIO_BACKEND_COREAUDIO;
            d->is_default = 1u;
            d->supports_playback = 1u;
            d->supports_capture = 0u;
            d->default_sample_rate = 48000u;
            d->max_channels = 8u;
            phx_audio_str_copy(d->id, sizeof(d->id), "coreaudio:default");
            phx_audio_str_copy(d->name, sizeof(d->name), "macOS CoreAudio DefaultOutput (AudioUnit dlopen)");
        }
        dlclose(ca.lib);
    }
#elif defined(__ANDROID__)
    PhxAAudioApi aa;
    if (phx_load_aaudio(&aa)) {
        if (out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
            PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
            d->backend_id = PHX_AUDIO_BACKEND_AAUDIO;
            d->is_default = 1u;
            d->supports_playback = 1u;
            d->supports_capture = 0u;
            d->default_sample_rate = 48000u;
            d->max_channels = 8u;
            phx_audio_str_copy(d->id, sizeof(d->id), "aaudio:default");
            phx_audio_str_copy(d->name, sizeof(d->name), "Android AAudio Low-Latency Output (dlopen)");
        }
        dlclose(aa.lib);
    }
#else
    PhxPwApi pw;
    if (phx_audio_load_pipewire(&pw)) {
        out_list->pipewire_available = 1u;
        const char* ver = pw.pw_get_library_version ? pw.pw_get_library_version() : "0.3";
        phx_audio_str_copy(out_list->pipewire_version, sizeof(out_list->pipewire_version), ver ? ver : "0.3");
        if (out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
            PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
            d->backend_id = PHX_AUDIO_BACKEND_PIPEWIRE;
            d->is_default = 1u;
            d->supports_playback = 1u;
            d->supports_capture = 1u;
            d->default_sample_rate = 48000u;
            d->max_channels = 8u;
            phx_audio_str_copy(d->id, sizeof(d->id), "pipewire:default");
            phx_audio_str_copy(d->name, sizeof(d->name), "PipeWire RT Audio Graph (Default)");
        }
        dlclose(pw.lib);
    }

    PhxAlsaApi alsa;
    if (phx_load_alsa(&alsa)) {
        out_list->alsa_available = 1u;
        if (alsa.snd_device_name_hint && alsa.snd_device_name_get_hint && alsa.snd_device_name_free_hint) {
            void** hints = NULL;
            if (alsa.snd_device_name_hint(-1, "pcm", &hints) == 0 && hints) {
                for (void** p = hints; *p && out_list->device_count < PHX_AUDIO_MAX_DEVICES - 1u; ++p) {
                    char* name = alsa.snd_device_name_get_hint(*p, "NAME");
                    char* desc = alsa.snd_device_name_get_hint(*p, "DESC");
                    if (name && strcmp(name, "null") != 0 &&
                        (strcmp(name, "default") == 0 || strncmp(name, "hw:", 3) == 0 ||
                         strncmp(name, "plughw:", 7) == 0 || strcmp(name, "pipewire") == 0)) {
                        PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
                        d->backend_id = PHX_AUDIO_BACKEND_ALSA;
                        d->is_default = (strcmp(name, "default") == 0 && !out_list->pipewire_available) ? 1u : 0u;
                        d->supports_playback = 1u;
                        d->supports_capture = 1u;
                        d->default_sample_rate = 48000u;
                        d->max_channels = 8u;
                        phx_audio_str_copy(d->id, sizeof(d->id), name);
                        if (desc) {
                            char* nl = strchr(desc, '\n');
                            if (nl) *nl = '\0';
                            phx_audio_str_copy(d->name, sizeof(d->name), desc);
                        } else {
                            phx_audio_str_copy(d->name, sizeof(d->name), name);
                        }
                    }
                    free(name);
                    free(desc);
                }
                alsa.snd_device_name_free_hint(hints);
            }
        }
        dlclose(alsa.lib);
    }
#endif

    if (out_list->device_count < PHX_AUDIO_MAX_DEVICES) {
        PhxAudioDeviceInfo* d = &out_list->devices[out_list->device_count++];
        d->backend_id = PHX_AUDIO_BACKEND_NULL;
        d->is_default = (out_list->device_count == 1u) ? 1u : 0u;
        d->supports_playback = 1u;
        d->supports_capture = 1u;
        d->default_sample_rate = 48000u;
        d->max_channels = 8u;
        phx_audio_str_copy(d->id, sizeof(d->id), "null:offline");
        phx_audio_str_copy(d->name, sizeof(d->name), "Phoenix Null/Offline Deterministic Audio Backend");
    }
    return PHX_AUDIO_OK;
}
