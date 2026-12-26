/* Internal PAL Audio I/O header — re-exports the freestanding C11 ABI in `phx_audio_abi.h`
 * and shares private backend hooks between `phx_audio_io.c` and `phx_audio_backends.c`. */
#ifndef PHX_AUDIO_IO_H
#define PHX_AUDIO_IO_H

#include "phx_audio_abi.h"

#include <stdarg.h>
#include <stdatomic.h>

#if !defined(_WIN32)
#include <pthread.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

uint32_t phx_audio_enable_ftz_daz(uint32_t* out_prev_state);
void     phx_audio_restore_ftz_daz(uint32_t prev_state, uint32_t was_supported);

/* Private helpers shared across PAL audio translation units */
void phx_audio_str_copy(char* dst, size_t cap, const char* src);
void phx_audio_record_cb_timing(PhxAudioStream* s, uint64_t dt_ns, uint32_t frames);

#define PHX_AUDIO_RETRY_MS 100u /* Pause before each attempt to reopen a lost device */

/* Reports that the output device is gone. Backends may call it from any thread. */
void phx_audio_device_lost(PhxAudioStream* s);

/* Minimal ABI-exact PipeWire 0.3 & ALSA dlopen function tables (Linux desktop) */
#if defined(__linux__) && !defined(__ANDROID__)
typedef struct {
    uint32_t offset;
    uint32_t size;
    int32_t  stride;
    int32_t  flags;
} PhxSpaChunk;

typedef struct {
    uint32_t     type;
    uint32_t     flags;
    int64_t      fd;
    uint32_t     mapoffset;
    uint32_t     maxsize;
    void*        data;
    PhxSpaChunk* chunk;
} PhxSpaData;

typedef struct {
    uint32_t    n_metas;
    uint32_t    n_datas;
    void*       metas;
    PhxSpaData* datas;
} PhxSpaBuffer;

typedef struct {
    PhxSpaBuffer* buffer;
    void*         user_data;
    uint64_t      size;
    uint64_t      requested;
    uint64_t      time;
} PhxPwBuffer;

typedef struct {
    uint32_t version;
    void (*destroy)(void* data);
    void (*state_changed)(void* data, int old_s, int new_s, const char* err);
    void (*control_info)(void* data, uint32_t id, const void* control);
    void (*io_changed)(void* data, uint32_t id, void* area, uint32_t size);
    void (*param_changed)(void* data, uint32_t id, const void* param);
    void (*add_buffer)(void* data, PhxPwBuffer* buffer);
    void (*remove_buffer)(void* data, PhxPwBuffer* buffer);
    void (*process)(void* data);
    void (*drained)(void* data);
    void (*command)(void* data, const void* command);
    void (*trigger_done)(void* data);
} PhxPwStreamEvents;

typedef struct {
    void* lib;
    void (*pw_init)(int* argc, char*** argv);
    const char* (*pw_get_library_version)(void);
    void* (*pw_thread_loop_new)(const char* name, const void* props);
    void  (*pw_thread_loop_destroy)(void* loop);
    void* (*pw_thread_loop_get_loop)(void* loop);
    int   (*pw_thread_loop_start)(void* loop);
    void  (*pw_thread_loop_stop)(void* loop);
    void  (*pw_thread_loop_lock)(void* loop);
    void  (*pw_thread_loop_unlock)(void* loop);
    void* (*pw_properties_new)(const char* key, ...);
    void* (*pw_stream_new_simple)(void* loop, const char* name, void* props, const PhxPwStreamEvents* ev, void* data);
    int   (*pw_stream_connect)(void* stream, uint32_t dir, uint32_t target_id, uint32_t flags, const void** params, uint32_t n_params);
    int   (*pw_stream_disconnect)(void* stream);
    void  (*pw_stream_destroy)(void* stream);
    PhxPwBuffer* (*pw_stream_dequeue_buffer)(void* stream);
    int   (*pw_stream_queue_buffer)(void* stream, PhxPwBuffer* buf);
} PhxPwApi;

typedef unsigned long phx_snd_pcm_uframes_t;
typedef long          phx_snd_pcm_sframes_t;

typedef struct {
    void*        addr;
    unsigned int first;
    unsigned int step;
} PhxSndPcmChannelArea;

typedef void (*PhxAlsaErrorFn)(const char* file, int line, const char* func, int err, const char* fmt, va_list arg);

typedef struct {
    void* lib;
    int (*snd_pcm_open)(void** pcm, const char* name, int stream, int mode);
    int (*snd_pcm_close)(void* pcm);
    int (*snd_pcm_hw_params_malloc)(void** ptr);
    void (*snd_pcm_hw_params_free)(void* obj);
    int (*snd_pcm_hw_params_any)(void* pcm, void* params);
    int (*snd_pcm_hw_params_set_access)(void* pcm, void* params, int access);
    int (*snd_pcm_hw_params_set_format)(void* pcm, void* params, int format);
    int (*snd_pcm_hw_params_set_channels)(void* pcm, void* params, unsigned int val);
    int (*snd_pcm_hw_params_set_rate_near)(void* pcm, void* params, unsigned int* val, int* dir);
    int (*snd_pcm_hw_params_set_period_size_near)(void* pcm, void* params, phx_snd_pcm_uframes_t* val, int* dir);
    int (*snd_pcm_hw_params_set_buffer_size_near)(void* pcm, void* params, phx_snd_pcm_uframes_t* val);
    int (*snd_pcm_hw_params)(void* pcm, void* params);
    int (*snd_pcm_prepare)(void* pcm);
    int (*snd_pcm_start)(void* pcm);
    int (*snd_pcm_state)(void* pcm);
    int (*snd_pcm_drop)(void* pcm);
    int (*snd_pcm_recover)(void* pcm, int err, int silent);
    int (*snd_pcm_wait)(void* pcm, int timeout_ms);
    phx_snd_pcm_sframes_t (*snd_pcm_avail_update)(void* pcm);
    int (*snd_pcm_mmap_begin)(void* pcm, const PhxSndPcmChannelArea** areas, phx_snd_pcm_uframes_t* offset, phx_snd_pcm_uframes_t* frames);
    phx_snd_pcm_sframes_t (*snd_pcm_mmap_commit)(void* pcm, phx_snd_pcm_uframes_t offset, phx_snd_pcm_uframes_t frames);
    phx_snd_pcm_sframes_t (*snd_pcm_writei)(void* pcm, const void* buf, phx_snd_pcm_uframes_t size);
    int (*snd_device_name_hint)(int card, const char* iface, void*** hints);
    char* (*snd_device_name_get_hint)(const void* hint, const char* id);
    int (*snd_device_name_free_hint)(void** hints);
    PhxAlsaErrorFn (*snd_lib_error_set_local)(PhxAlsaErrorFn func);
} PhxAlsaApi;
#elif defined(__APPLE__)
typedef void (*PhxCaPropertyProc)(void* in_ref_con, void* in_unit, uint32_t in_id, uint32_t in_scope, uint32_t in_elem);
typedef struct {
    void* lib;
    void*   (*AudioComponentFindNext)(void* in_comp, const void* in_desc);
    int32_t (*AudioComponentInstanceNew)(void* in_comp, void** out_inst);
    int32_t (*AudioComponentInstanceDispose)(void* in_inst);
    int32_t (*AudioUnitSetProperty)(void* in_unit, uint32_t in_id, uint32_t in_scope, uint32_t in_elem, const void* in_data, uint32_t in_size);
    int32_t (*AudioUnitGetProperty)(void* in_unit, uint32_t in_id, uint32_t in_scope, uint32_t in_elem, void* out_data, uint32_t* io_size);
    int32_t (*AudioUnitAddPropertyListener)(void* in_unit, uint32_t in_id, PhxCaPropertyProc in_proc, void* in_ref_con);
    int32_t (*AudioUnitInitialize)(void* in_unit);
    int32_t (*AudioUnitUninitialize)(void* in_unit);
    int32_t (*AudioOutputUnitStart)(void* in_unit);
    int32_t (*AudioOutputUnitStop)(void* in_unit);
} PhxCoreAudioApi;
#elif defined(__ANDROID__)
typedef int32_t (*PhxAAudioDataCb)(void* stream, void* user_data, void* audio_data, int32_t num_frames);
typedef void    (*PhxAAudioErrorCb)(void* stream, void* user_data, int32_t error);
typedef struct {
    void* lib;
    int32_t (*AAudio_createStreamBuilder)(void** out_builder);
    int32_t (*AAudioStreamBuilder_delete)(void* builder);
    void    (*AAudioStreamBuilder_setDirection)(void* builder, int32_t dir);
    void    (*AAudioStreamBuilder_setSharingMode)(void* builder, int32_t mode);
    void    (*AAudioStreamBuilder_setFormat)(void* builder, int32_t fmt);
    void    (*AAudioStreamBuilder_setChannelCount)(void* builder, int32_t ch);
    void    (*AAudioStreamBuilder_setSampleRate)(void* builder, int32_t rate);
    void    (*AAudioStreamBuilder_setPerformanceMode)(void* builder, int32_t mode);
    void    (*AAudioStreamBuilder_setFramesPerDataCallback)(void* builder, int32_t frames);
    void    (*AAudioStreamBuilder_setDataCallback)(void* builder, PhxAAudioDataCb cb, void* user_data);
    void    (*AAudioStreamBuilder_setErrorCallback)(void* builder, PhxAAudioErrorCb cb, void* user_data);
    int32_t (*AAudioStreamBuilder_openStream)(void* builder, void** out_stream);
    int32_t (*AAudioStream_getSampleRate)(void* stream);
    int32_t (*AAudioStream_getChannelCount)(void* stream);
    int32_t (*AAudioStream_getFramesPerBurst)(void* stream);
    int32_t (*AAudioStream_requestStart)(void* stream);
    int32_t (*AAudioStream_requestStop)(void* stream);
    int32_t (*AAudioStream_close)(void* stream);
} PhxAAudioApi;
#endif

struct PhxAudioStream {
    uint32_t         backend_id;
    uint32_t         sample_rate;
    uint32_t         channels;
    uint32_t         quantum_frames;
    _Atomic uint32_t latency_frames;  /* A reopened device can have another buffer size */
    uint32_t         flags;
    PhxAudioCallback cb;
    void*            user_ctx;

    _Atomic uint64_t callbacks_total;
    _Atomic uint64_t frames_total;
    _Atomic uint64_t xruns;
    _Atomic uint32_t cpu_load_x100;
    _Atomic uint32_t is_running;
    _Atomic uint32_t ftz_daz_active;
    _Atomic uint32_t midi_port_active;
    _Atomic uint32_t stop_req;
    _Atomic uint32_t device_lost;
    _Atomic uint32_t reconnect_count;

    char             backend_name[32];
    char             device_name[PHX_AUDIO_NAME_MAX];

#if !defined(_WIN32)
    pthread_mutex_t   recovery_lock;
    pthread_cond_t    recovery_cond;
    pthread_t         recovery_thread;
    int               recovery_started;
#endif

#if defined(__linux__) && !defined(__ANDROID__)
    char              app_name[PHX_AUDIO_NAME_MAX];
    PhxPwApi          pw;
    void*             pw_loop;
    void*             pw_out_stream;
    void*             pw_in_stream;
    void*             pw_midi_stream;
    PhxPwStreamEvents pw_out_events;
    PhxPwStreamEvents pw_in_events;
    PhxPwStreamEvents pw_midi_events;
    float*            duplex_in_buf;
    uint32_t          duplex_cap_frames;

    PhxAlsaApi        alsa;
    void*             alsa_pcm;
    int               alsa_use_mmap;
    int               alsa_thread_started;
    pthread_t         alsa_thread;
    float*            alsa_stage_buf;
#elif defined(__APPLE__)
    PhxCoreAudioApi   ca;
    void*             ca_unit;
    int               ca_initialized;
#elif defined(__ANDROID__)
    PhxAAudioApi      aaudio;
    void*             aaudio_stream;
#else
    void*             wasapi_ole;
    void*             wasapi_avrt;
    void*             wasapi_client;
    void*             wasapi_render;
    void*             wasapi_event;
    void*             wasapi_thread;
    uint32_t          wasapi_buf_frames;
#endif
};

#if defined(__linux__) && !defined(__ANDROID__)
int  phx_audio_load_pipewire(PhxPwApi* api);
int  phx_audio_open_alsa(PhxAudioStream* s, const PhxAudioConfig* cfg);
int  phx_audio_reopen_alsa(PhxAudioStream* s);
int  phx_audio_start_alsa(PhxAudioStream* s);
void phx_audio_stop_alsa(PhxAudioStream* s);
void phx_audio_close_alsa(PhxAudioStream* s);
#elif defined(__APPLE__)
int  phx_audio_open_coreaudio(PhxAudioStream* s, const PhxAudioConfig* cfg);
int  phx_audio_reopen_coreaudio(PhxAudioStream* s);
int  phx_audio_start_coreaudio(PhxAudioStream* s);
void phx_audio_stop_coreaudio(PhxAudioStream* s);
void phx_audio_close_coreaudio(PhxAudioStream* s);
#elif defined(__ANDROID__)
int  phx_audio_open_aaudio(PhxAudioStream* s, const PhxAudioConfig* cfg);
int  phx_audio_reopen_aaudio(PhxAudioStream* s);
int  phx_audio_start_aaudio(PhxAudioStream* s);
void phx_audio_stop_aaudio(PhxAudioStream* s);
void phx_audio_close_aaudio(PhxAudioStream* s);
#else
int  phx_audio_open_wasapi(PhxAudioStream* s, const PhxAudioConfig* cfg);
int  phx_audio_start_wasapi(PhxAudioStream* s);
void phx_audio_stop_wasapi(PhxAudioStream* s);
void phx_audio_close_wasapi(PhxAudioStream* s);
#endif

#ifdef __cplusplus
}
#endif

#endif /* PHX_AUDIO_IO_H */
