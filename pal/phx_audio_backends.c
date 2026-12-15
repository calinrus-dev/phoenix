/* Phoenix Clean-Room Audio Backends: Linux ALSA (MMAP + SCHED_FIFO), Win32 WASAPI (IAudioClient3), Device Probe.
 * MIT OR Apache-2.0 — 100% runtime dynamic loading (`dlopen` / `LoadLibraryA`), zero hard links.
 */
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

#if !defined(_WIN32)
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
    if (!api->snd_pcm_open || !api->snd_pcm_close || !api->snd_pcm_hw_params) {
        dlclose(api->lib);
        memset(api, 0, sizeof(*api));
        return 0;
    }
    return 1;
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

    while (!atomic_load_explicit(&s->stop_req, memory_order_acquire)) {
        if (s->alsa_use_mmap && s->alsa.snd_pcm_mmap_begin && s->alsa.snd_pcm_mmap_commit) {
            int wrc = s->alsa.snd_pcm_wait(s->alsa_pcm, 20);
            if (wrc < 0) {
                atomic_fetch_add_explicit(&s->xruns, 1u, memory_order_relaxed);
                (void)s->alsa.snd_pcm_recover(s->alsa_pcm, wrc, 1);
                continue;
            }
            phx_snd_pcm_sframes_t avail = s->alsa.snd_pcm_avail_update(s->alsa_pcm);
            if (avail < 0) {
                atomic_fetch_add_explicit(&s->xruns, 1u, memory_order_relaxed);
                (void)s->alsa.snd_pcm_recover(s->alsa_pcm, (int)avail, 1);
                continue;
            }
            phx_snd_pcm_uframes_t todo = (phx_snd_pcm_uframes_t)s->quantum_frames;
            if ((phx_snd_pcm_uframes_t)avail < todo) todo = (phx_snd_pcm_uframes_t)avail;
            if (todo == 0u) continue;
            const PhxSndPcmChannelArea* areas = NULL;
            phx_snd_pcm_uframes_t offset = 0u;
            phx_snd_pcm_uframes_t frames = todo;
            if (s->alsa.snd_pcm_mmap_begin(s->alsa_pcm, &areas, &offset, &frames) < 0 || !areas || frames == 0u) {
                continue;
            }
            float* dst = (float*)((uint8_t*)areas[0].addr + (offset * (areas[0].step / 8u)));
            uint64_t t0 = phx_time_ns();
            if (s->cb) s->cb(NULL, dst, (uint32_t)frames, s->user_ctx);
            else memset(dst, 0, (size_t)frames * s->channels * sizeof(float));
            uint64_t dt = phx_time_ns() - t0;
            phx_snd_pcm_sframes_t cmt = s->alsa.snd_pcm_mmap_commit(s->alsa_pcm, offset, frames);
            if (cmt < 0) {
                atomic_fetch_add_explicit(&s->xruns, 1u, memory_order_relaxed);
                (void)s->alsa.snd_pcm_recover(s->alsa_pcm, (int)cmt, 1);
            } else {
                phx_audio_record_cb_timing(s, dt, (uint32_t)cmt);
            }
        } else {
            uint64_t t0 = phx_time_ns();
            if (s->cb) s->cb(NULL, s->alsa_stage_buf, s->quantum_frames, s->user_ctx);
            else memset(s->alsa_stage_buf, 0, (size_t)s->quantum_frames * s->channels * sizeof(float));
            uint64_t dt = phx_time_ns() - t0;
            phx_snd_pcm_sframes_t wr = s->alsa.snd_pcm_writei(s->alsa_pcm, s->alsa_stage_buf, s->quantum_frames);
            if (wr < 0) {
                atomic_fetch_add_explicit(&s->xruns, 1u, memory_order_relaxed);
                (void)s->alsa.snd_pcm_recover(s->alsa_pcm, (int)wr, 1);
            } else {
                phx_audio_record_cb_timing(s, dt, (uint32_t)wr);
            }
        }
    }
    return NULL;
}

int phx_audio_open_alsa(PhxAudioStream* s, const PhxAudioConfig* cfg) {
    if (!phx_load_alsa(&s->alsa)) return 0;
    const char* dev = (cfg->device_id && cfg->device_id[0]) ? cfg->device_id : "default";
    if (s->alsa.snd_pcm_open(&s->alsa_pcm, dev, 0, 0) < 0) {
        dlclose(s->alsa.lib);
        memset(&s->alsa, 0, sizeof(s->alsa));
        return 0;
    }
    void* hw = NULL;
    if (s->alsa.snd_pcm_hw_params_malloc(&hw) < 0 || !hw) {
        s->alsa.snd_pcm_close(s->alsa_pcm);
        dlclose(s->alsa.lib);
        memset(&s->alsa, 0, sizeof(s->alsa));
        return 0;
    }
    s->alsa.snd_pcm_hw_params_any(s->alsa_pcm, hw);
    if (s->alsa.snd_pcm_hw_params_set_access(s->alsa_pcm, hw, 0 /* MMAP_INTERLEAVED */) == 0) {
        s->alsa_use_mmap = 1;
    } else if (s->alsa.snd_pcm_hw_params_set_access(s->alsa_pcm, hw, 3 /* RW_INTERLEAVED */) == 0) {
        s->alsa_use_mmap = 0;
    } else {
        s->alsa.snd_pcm_hw_params_free(hw);
        s->alsa.snd_pcm_close(s->alsa_pcm);
        dlclose(s->alsa.lib);
        memset(&s->alsa, 0, sizeof(s->alsa));
        return 0;
    }
    if (s->alsa.snd_pcm_hw_params_set_format(s->alsa_pcm, hw, 14 /* FLOAT_LE */) < 0 ||
        s->alsa.snd_pcm_hw_params_set_channels(s->alsa_pcm, hw, s->channels) < 0) {
        s->alsa.snd_pcm_hw_params_free(hw);
        s->alsa.snd_pcm_close(s->alsa_pcm);
        dlclose(s->alsa.lib);
        memset(&s->alsa, 0, sizeof(s->alsa));
        return 0;
    }
    unsigned int rate = s->sample_rate;
    int dir = 0;
    s->alsa.snd_pcm_hw_params_set_rate_near(s->alsa_pcm, hw, &rate, &dir);
    phx_snd_pcm_uframes_t period = (phx_snd_pcm_uframes_t)s->quantum_frames;
    phx_snd_pcm_uframes_t buffer = period * 2u;
    s->alsa.snd_pcm_hw_params_set_period_size_near(s->alsa_pcm, hw, &period, &dir);
    s->alsa.snd_pcm_hw_params_set_buffer_size_near(s->alsa_pcm, hw, &buffer);
    int rc = s->alsa.snd_pcm_hw_params(s->alsa_pcm, hw);
    s->alsa.snd_pcm_hw_params_free(hw);
    if (rc < 0) {
        s->alsa.snd_pcm_close(s->alsa_pcm);
        dlclose(s->alsa.lib);
        memset(&s->alsa, 0, sizeof(s->alsa));
        return 0;
    }
    s->alsa.snd_pcm_prepare(s->alsa_pcm);
    s->sample_rate = rate;
    s->quantum_frames = (uint32_t)period;
    s->latency_frames = (uint32_t)buffer;
    s->alsa_stage_buf = (float*)phx_alloc_zeroed((uint64_t)s->quantum_frames * s->channels * sizeof(float), 64u);
    s->backend_id = PHX_AUDIO_BACKEND_ALSA;
    phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), s->alsa_use_mmap ? "ALSA-MMAP" : "ALSA-RW");
    phx_audio_str_copy(s->device_name, sizeof(s->device_name), dev);
    return 1;
}

int phx_audio_start_alsa(PhxAudioStream* s) {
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
    0x7ed4ee07u, 0x8e67u, 0x4cd4u, { 0x8cu, 0x1au, 0x2bu, 0x7au, 0x59u, 0x85u, 0xafu, 0x42u }
};
static const GUID PHX_IID_IAudioRenderClient = {
    0xf294acfcU, 0x3146u, 0x4483u, { 0xa7u, 0xbfu, 0xadu, 0xdcu, 0xa7u, 0xc2u, 0x60u, 0xe2u }
};

typedef HANDLE (WINAPI *PhxAvSetMmThreadCharsA)(LPCSTR, LPDWORD);
typedef BOOL   (WINAPI *PhxAvRevertMmThreadChars)(HANDLE);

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

    IAudioClient3* client = (IAudioClient3*)s->wasapi_client;
    IAudioRenderClient* render = (IAudioRenderClient*)s->wasapi_render;
    HANDLE ev = (HANDLE)s->wasapi_event;

    while (!atomic_load_explicit(&s->stop_req, memory_order_acquire)) {
        if (WaitForSingleObject(ev, 50) != WAIT_OBJECT_0) continue;
        UINT32 padding = 0;
        if (FAILED(client->lpVtbl->GetCurrentPadding(client, &padding))) continue;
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
    HRESULT (WINAPI *co_init)(LPVOID, DWORD) = NULL;
    HRESULT (WINAPI *co_create)(REFCLSID, LPUNKNOWN, DWORD, REFIID, LPVOID*) = NULL;
    {
        FARPROC p_init   = GetProcAddress((HMODULE)s->wasapi_ole, "CoInitializeEx");
        FARPROC p_create = GetProcAddress((HMODULE)s->wasapi_ole, "CoCreateInstance");
        memcpy(&co_init, &p_init, sizeof(co_init));
        memcpy(&co_create, &p_create, sizeof(co_create));
    }
    if (!co_init || !co_create) return 0;
    (void)co_init(NULL, COINIT_MULTITHREADED);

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
    if (SUCCEEDED(client->lpVtbl->GetSharedModeEnginePeriod(client, mix, &def_p, &fund_p, &min_p, &max_p))) {
        UINT32 period = (s->quantum_frames >= min_p && s->quantum_frames <= max_p) ? s->quantum_frames : min_p;
        hr = client->lpVtbl->InitializeSharedAudioStream(client, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, period, mix, NULL);
    } else {
        hr = client->lpVtbl->Initialize(client, (s->flags & PHX_AUDIO_FLAG_EXCLUSIVE) ? AUDCLNT_SHAREMODE_EXCLUSIVE : AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK, 0, 0, mix, NULL);
    }
    s->sample_rate = mix->nSamplesPerSec;
    s->channels = mix->nChannels;
    if (FAILED(hr)) { client->lpVtbl->Release(client); return 0; }

    HANDLE ev = CreateEventA(NULL, FALSE, FALSE, NULL);
    client->lpVtbl->SetEventHandle(client, ev);
    client->lpVtbl->GetBufferSize(client, &s->wasapi_buf_frames);
    if (FAILED(client->lpVtbl->GetService(client, &PHX_IID_IAudioRenderClient, (void**)&render))) {
        CloseHandle(ev); client->lpVtbl->Release(client); return 0;
    }
    s->wasapi_client = client;
    s->wasapi_render = render;
    s->wasapi_event = ev;
    s->latency_frames = s->wasapi_buf_frames;
    s->backend_id = PHX_AUDIO_BACKEND_WASAPI;
    phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), "WASAPI-IAudioClient3");
    phx_audio_str_copy(s->device_name, sizeof(s->device_name), "Windows Default Audio Endpoint");
    return 1;
}

int phx_audio_start_wasapi(PhxAudioStream* s) {
    IAudioClient3* client = (IAudioClient3*)s->wasapi_client;
    if (!client || FAILED(client->lpVtbl->Start(client))) return 0;
    s->wasapi_thread = CreateThread(NULL, 0, phx_wasapi_worker, s, 0, NULL);
    return s->wasapi_thread != NULL;
}

void phx_audio_stop_wasapi(PhxAudioStream* s) {
    if (s->wasapi_thread) {
        WaitForSingleObject((HANDLE)s->wasapi_thread, 2000);
        CloseHandle((HANDLE)s->wasapi_thread);
        s->wasapi_thread = NULL;
    }
    if (s->wasapi_client) ((IAudioClient3*)s->wasapi_client)->lpVtbl->Stop((IAudioClient3*)s->wasapi_client);
}

void phx_audio_close_wasapi(PhxAudioStream* s) {
    if (s->wasapi_render) ((IAudioRenderClient*)s->wasapi_render)->lpVtbl->Release((IAudioRenderClient*)s->wasapi_render);
    if (s->wasapi_client) ((IAudioClient3*)s->wasapi_client)->lpVtbl->Release((IAudioClient3*)s->wasapi_client);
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
