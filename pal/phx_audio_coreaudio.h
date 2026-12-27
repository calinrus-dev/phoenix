/* macOS CoreAudio backend (AudioUnit DefaultOutput via dlopen). Private to phx_audio_backends.c. */
#ifndef PHX_AUDIO_COREAUDIO_H
#define PHX_AUDIO_COREAUDIO_H

#include "phx_audio_io.h"
#include "phx_pal.h"

#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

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

#endif /* PHX_AUDIO_COREAUDIO_H */
