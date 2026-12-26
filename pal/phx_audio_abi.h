/* Phoenix Clean-Room Real-Time Audio C11 ABI (MIT OR Apache-2.0)
 *
 * Strictly freestanding <stdint.h> / <stddef.h> public contract:
 *   - Every exported function takes <= 4 scalar/pointer arguments (Linux SysV, Win64 /NOENTRY, Android arm64)
 *   - Zero hard links to libpipewire, libasound, miniaudio, FMOD, Wwise, or JUCE
 *   - 64-byte cache-line separated lock-free SPSC ring binary-compatible with Mojo `phx_audio.ring`
 */
#ifndef PHX_AUDIO_ABI_H
#define PHX_AUDIO_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define PHX_AUDIO_OK             0
#define PHX_AUDIO_ERR_INVALID   -1
#define PHX_AUDIO_ERR_UNAVAIL   -2
#define PHX_AUDIO_ERR_INIT      -3
#define PHX_AUDIO_ERR_OOM       -4
#define PHX_AUDIO_ERR_IO        -5
#define PHX_AUDIO_ERR_STATE     -6

/* Backend selector */
#define PHX_AUDIO_BACKEND_AUTO      0u
#define PHX_AUDIO_BACKEND_NULL      1u
#define PHX_AUDIO_BACKEND_PIPEWIRE  2u
#define PHX_AUDIO_BACKEND_ALSA      3u
#define PHX_AUDIO_BACKEND_WASAPI    4u
#define PHX_AUDIO_BACKEND_COREAUDIO 5u
#define PHX_AUDIO_BACKEND_AAUDIO    6u

/* Stream mode flags */
#define PHX_AUDIO_FLAG_PLAYBACK   (1u << 0)
#define PHX_AUDIO_FLAG_CAPTURE    (1u << 1)
#define PHX_AUDIO_FLAG_DUPLEX     (PHX_AUDIO_FLAG_PLAYBACK | PHX_AUDIO_FLAG_CAPTURE)
#define PHX_AUDIO_FLAG_MIDI_PORT  (1u << 2)
#define PHX_AUDIO_FLAG_EXCLUSIVE  (1u << 3)

#define PHX_AUDIO_MAX_DEVICES     16u
#define PHX_AUDIO_NAME_MAX        96u
#define PHX_AUDIO_SPSC_HDR_BYTES 128u

typedef struct PhxAudioStream PhxAudioStream;
typedef struct PhxAudioStreamer PhxAudioStreamer;

/* Real-time hardware audio callback (invoked with FTZ+DAZ enabled, zero allocs permitted).
 * `in_interleaved` may be NULL in playback-only mode. `out_interleaved` is `frames * channels` float32. */
typedef void (*PhxAudioCallback)(
    const float* in_interleaved,
    float*       out_interleaved,
    uint32_t     num_frames,
    void*        user_ctx
);

/* Stream open descriptor (passed by pointer to keep ABI <= 4 args). */
typedef struct {
    uint32_t backend_pref;    /* PHX_AUDIO_BACKEND_* (0 = auto: PipeWire -> ALSA / WASAPI / CoreAudio / AAudio -> null) */
    uint32_t sample_rate;     /* e.g. 48000 (default 48000 if 0) */
    uint32_t channels;        /* 1..8 (default 2 if 0) */
    uint32_t quantum_frames;  /* 64..1024 (default 128 if 0) */
    uint32_t flags;           /* PHX_AUDIO_FLAG_* (default PLAYBACK if 0) */
    uint32_t reserved;
    const char* app_name;     /* Optional client/stream label (NULL -> "Phoenix Audio") */
    const char* device_id;    /* Optional target device id (NULL -> system default) */
} PhxAudioConfig;

/* Atomic real-time telemetry snapshot. */
typedef struct {
    uint64_t callbacks_total;
    uint64_t frames_total;
    uint64_t xruns;
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t latency_frames;
    uint32_t backend_id;      /* Active PHX_AUDIO_BACKEND_* */
    uint32_t cpu_load_x100;   /* Callback CPU load in 0.01% units (e.g. 1250 = 12.50%) */
    uint32_t is_running;
    uint32_t ftz_daz_active;  /* 1 if hardware FTZ+DAZ denormal flush active on RT thread */
    uint32_t midi_port_active;
    char     backend_name[32];
    char     device_name[PHX_AUDIO_NAME_MAX];
} PhxAudioStats;

typedef struct {
    uint32_t backend_id;
    uint32_t is_default;
    uint32_t supports_playback;
    uint32_t supports_capture;
    uint32_t default_sample_rate;
    uint32_t max_channels;
    char     id[PHX_AUDIO_NAME_MAX];
    char     name[PHX_AUDIO_NAME_MAX];
} PhxAudioDeviceInfo;

typedef struct {
    uint32_t pipewire_available;
    uint32_t alsa_available;
    uint32_t wasapi_available;
    uint32_t device_count;
    char     pipewire_version[48];
    PhxAudioDeviceInfo devices[PHX_AUDIO_MAX_DEVICES];
} PhxAudioDeviceList;

/* Wait-free SPSC ring view over caller-supplied 64B-aligned memory (`128 + cap * slot_bytes`).
 * Exact binary layout matches Mojo `phx_audio.ring` (`write_idx` @ +0, `read_idx` @ +64, data @ +128). */
typedef struct {
    uint8_t* base_64b;
    uint32_t capacity;        /* Power of two */
    uint32_t mask;            /* capacity - 1 */
    uint32_t slot_bytes;      /* Bytes per element/frame */
    uint32_t reserved;
} PhxAudioSpscView;

/* Lock-free background streaming audio file reader -> SPSC PCM ring. */
typedef struct {
    const char*       path;
    PhxAudioSpscView* target_pcm_ring;
    uint32_t          loop_playback;
    uint32_t          reserved;
} PhxAudioStreamerConfig;

typedef struct {
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t is_eof;
    uint32_t is_error;
    uint64_t frames_pushed;
} PhxAudioStreamerInfo;

/* ==================== Hardware Audio I/O (all <= 4 args) ==================== */

int32_t phx_audio_probe_devices(PhxAudioDeviceList* out_list);

int32_t phx_audio_open(
    const PhxAudioConfig* cfg,
    PhxAudioCallback      cb,
    void*                 user_ctx,
    PhxAudioStream**      out_stream
);

int32_t phx_audio_start(PhxAudioStream* stream);
int32_t phx_audio_stop(PhxAudioStream* stream);
void    phx_audio_close(PhxAudioStream* stream);

int32_t phx_audio_get_stats(const PhxAudioStream* stream, PhxAudioStats* out_stats);

/* Deterministic offline/CI render pump for PHX_AUDIO_BACKEND_NULL (runs callback with FTZ+DAZ + stats). */
int32_t phx_audio_null_render(
    PhxAudioStream* stream,
    const float*    in_interleaved,
    float*          out_interleaved,
    uint32_t        num_frames
);

/* ==================== Lost Output Device (all <= 4 args) ==================== */

/* A started stream whose output device disappears stops calling back and tries every 100 ms to open the
 * same device id again, or the current default output if it was opened without one. The sample rate and
 * channel count from phx_audio_open never change. The PipeWire session manager moves streams between
 * sinks, so on that backend only a lost server connection counts. */

/* 1 while the stream waits for a device. is_running in PhxAudioStats stays 1 meanwhile. */
uint32_t phx_audio_stream_is_lost(const PhxAudioStream* stream);

/* Devices opened again since phx_audio_open. */
uint32_t phx_audio_stream_reconnect_count(const PhxAudioStream* stream);

/* Handles the device of a started stream as lost, for example to follow a new default output.
 * Call it from the thread that starts and stops the stream. */
int32_t  phx_audio_stream_reopen(PhxAudioStream* stream);

/* ==================== Lock-Free 64B SPSC Ring (all <= 4 args) ==================== */

int32_t  phx_audio_spsc_init(
    void*             mem_64b,
    uint32_t          capacity_pow2,
    uint32_t          slot_bytes,
    PhxAudioSpscView* out_view
);

uint32_t phx_audio_spsc_push(PhxAudioSpscView* ring, const void* items, uint32_t count);
uint32_t phx_audio_spsc_pop(PhxAudioSpscView* ring, void* out_items, uint32_t max_count);
uint32_t phx_audio_spsc_avail(const PhxAudioSpscView* ring);

/* ==================== Async Lock-Free Streaming Reader (all <= 4 args) ==================== */

int32_t phx_audio_streamer_open(
    const PhxAudioStreamerConfig* cfg,
    PhxAudioStreamer**            out_streamer
);

void    phx_audio_streamer_close(PhxAudioStreamer* streamer);

int32_t phx_audio_streamer_info(
    const PhxAudioStreamer* streamer,
    PhxAudioStreamerInfo*   out_info
);

#ifdef __cplusplus
}
#endif

#endif /* PHX_AUDIO_ABI_H */
