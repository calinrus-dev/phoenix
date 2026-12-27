/* Windows WASAPI low-latency backend (IAudioClient3 + MMCSS). Private to phx_audio_backends.c. */
#ifndef PHX_AUDIO_WASAPI_H
#define PHX_AUDIO_WASAPI_H

#include "phx_audio_io.h"
#include "phx_pal.h"

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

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

#endif /* PHX_AUDIO_WASAPI_H */
