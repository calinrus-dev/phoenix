/* Phoenix Clean-Room Real-Time Audio PAL Core: FTZ/DAZ, Lock-Free SPSC Ring, PipeWire & Lifecycle.
 * MIT OR Apache-2.0 — zero hard links, runtime `dlopen` only.
 */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "phx_audio_io.h"
#include "phx_pal.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#include <xmmintrin.h>
#endif
#if !defined(_WIN32)
#include <dlfcn.h>
#include <time.h>
#endif

/* ==================== Hardware FTZ + DAZ Denormal Flush ==================== */

uint32_t phx_audio_enable_ftz_daz(uint32_t* out_prev_state) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    uint32_t mxcsr = (uint32_t)_mm_getcsr();
    if (out_prev_state) {
        *out_prev_state = mxcsr;
    }
    _mm_setcsr(mxcsr | 0x8040u); /* bit 15 = FTZ, bit 6 = DAZ */
    return 1u;
#elif defined(__x86_64__) || defined(__i386__)
    uint32_t mxcsr = 0u;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr));
    if (out_prev_state) {
        *out_prev_state = mxcsr;
    }
    uint32_t next = mxcsr | 0x8040u; /* bit 15 = FTZ, bit 6 = DAZ */
    __asm__ __volatile__("ldmxcsr %0" : : "m"(next));
    return 1u;
#elif defined(__aarch64__)
    uint64_t fpcr = 0u;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    if (out_prev_state) {
        *out_prev_state = (uint32_t)fpcr;
    }
    uint64_t next = fpcr | (1ull << 24); /* FPCR.FZ */
    __asm__ __volatile__("msr fpcr, %0" : : "r"(next));
    return 1u;
#else
    if (out_prev_state) {
        *out_prev_state = 0u;
    }
    return 0u;
#endif
}

void phx_audio_restore_ftz_daz(uint32_t prev_state, uint32_t was_supported) {
    if (!was_supported) {
        return;
    }
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_setcsr(prev_state);
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("ldmxcsr %0" : : "m"(prev_state));
#elif defined(__aarch64__)
    uint64_t fpcr = (uint64_t)prev_state;
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
#else
    (void)prev_state;
#endif
}

void phx_audio_str_copy(char* dst, size_t cap, const char* src) {
    if (!dst || cap == 0u) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

void phx_audio_record_cb_timing(PhxAudioStream* s, uint64_t dt_ns, uint32_t frames) {
    atomic_fetch_add_explicit(&s->callbacks_total, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->frames_total, (uint64_t)frames, memory_order_relaxed);
    uint64_t sr = (uint64_t)(s->sample_rate ? s->sample_rate : 48000u);
    uint64_t budget_ns = ((uint64_t)frames * 1000000000ull) / sr;
    if (budget_ns > 0u) {
        uint64_t load_x100 = (dt_ns * 10000ull) / budget_ns;
        if (load_x100 > 100000u) {
            load_x100 = 100000u;
        }
        atomic_store_explicit(&s->cpu_load_x100, (uint32_t)load_x100, memory_order_relaxed);
        if (dt_ns > budget_ns) {
            atomic_fetch_add_explicit(&s->xruns, 1u, memory_order_relaxed);
        }
    }
}

/* ==================== Wait-Free 64B Cache-Line SPSC Ring ==================== */

typedef struct {
    _Atomic uint32_t write_idx;
    uint8_t          pad0[64 - sizeof(_Atomic uint32_t)];
    _Atomic uint32_t read_idx;
    uint8_t          pad1[64 - sizeof(_Atomic uint32_t)];
} PhxSpscHeader;

static inline int phx_is_pow2(uint32_t v) {
    return v > 0u && (v & (v - 1u)) == 0u;
}

int32_t phx_audio_spsc_init(
    void*             mem_64b,
    uint32_t          capacity_pow2,
    uint32_t          slot_bytes,
    PhxAudioSpscView* out_view
) {
    if (!mem_64b || !out_view || !phx_is_pow2(capacity_pow2) || slot_bytes == 0u) {
        return PHX_AUDIO_ERR_INVALID;
    }
    if (((uintptr_t)mem_64b & 63u) != 0u) {
        return PHX_AUDIO_ERR_INVALID;
    }
    PhxSpscHeader* hdr = (PhxSpscHeader*)mem_64b;
    atomic_init(&hdr->write_idx, 0u);
    atomic_init(&hdr->read_idx, 0u);
    out_view->base_64b   = (uint8_t*)mem_64b;
    out_view->capacity   = capacity_pow2;
    out_view->mask       = capacity_pow2 - 1u;
    out_view->slot_bytes = slot_bytes;
    out_view->reserved   = 0u;
    return PHX_AUDIO_OK;
}

uint32_t phx_audio_spsc_avail(const PhxAudioSpscView* ring) {
    if (!ring || !ring->base_64b) {
        return 0u;
    }
    const PhxSpscHeader* hdr = (const PhxSpscHeader*)ring->base_64b;
    uint32_t w = atomic_load_explicit(&hdr->write_idx, memory_order_acquire);
    uint32_t r = atomic_load_explicit(&hdr->read_idx, memory_order_acquire);
    return w - r;
}

uint32_t phx_audio_spsc_push(PhxAudioSpscView* ring, const void* items, uint32_t count) {
    if (!ring || !ring->base_64b || !items || count == 0u) {
        return 0u;
    }
    PhxSpscHeader* hdr = (PhxSpscHeader*)ring->base_64b;
    uint32_t w = atomic_load_explicit(&hdr->write_idx, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&hdr->read_idx, memory_order_acquire);
    uint32_t avail_free = ring->capacity - (w - r);
    uint32_t to_write = count < avail_free ? count : avail_free;
    if (to_write == 0u) {
        return 0u;
    }
    uint8_t* data = ring->base_64b + PHX_AUDIO_SPSC_HDR_BYTES;
    const uint8_t* src = (const uint8_t*)items;
    uint32_t sb = ring->slot_bytes;
    uint32_t pos = w & ring->mask;
    uint32_t first = ring->capacity - pos;
    if (first > to_write) {
        first = to_write;
    }
    memcpy(data + (size_t)pos * sb, src, (size_t)first * sb);
    if (to_write > first) {
        memcpy(data, src + (size_t)first * sb, (size_t)(to_write - first) * sb);
    }
    atomic_store_explicit(&hdr->write_idx, w + to_write, memory_order_release);
    return to_write;
}

uint32_t phx_audio_spsc_pop(PhxAudioSpscView* ring, void* out_items, uint32_t max_count) {
    if (!ring || !ring->base_64b || !out_items || max_count == 0u) {
        return 0u;
    }
    PhxSpscHeader* hdr = (PhxSpscHeader*)ring->base_64b;
    uint32_t r = atomic_load_explicit(&hdr->read_idx, memory_order_relaxed);
    uint32_t w = atomic_load_explicit(&hdr->write_idx, memory_order_acquire);
    uint32_t avail = w - r;
    uint32_t to_read = max_count < avail ? max_count : avail;
    if (to_read == 0u) {
        return 0u;
    }
    const uint8_t* data = ring->base_64b + PHX_AUDIO_SPSC_HDR_BYTES;
    uint8_t* dst = (uint8_t*)out_items;
    uint32_t sb = ring->slot_bytes;
    uint32_t pos = r & ring->mask;
    uint32_t first = ring->capacity - pos;
    if (first > to_read) {
        first = to_read;
    }
    memcpy(dst, data + (size_t)pos * sb, (size_t)first * sb);
    if (to_read > first) {
        memcpy(dst + (size_t)first * sb, data, (size_t)(to_read - first) * sb);
    }
    atomic_store_explicit(&hdr->read_idx, r + to_read, memory_order_release);
    return to_read;
}

/* ==================== Linux PipeWire 0.3 dlopen Backend ==================== */

#if defined(__linux__) && !defined(__ANDROID__)

#define PHX_SPA_TYPE_ID             3u
#define PHX_SPA_TYPE_INT            4u
#define PHX_SPA_TYPE_OBJECT         15u
#define PHX_SPA_TYPE_OBJECT_FORMAT  262147u
#define PHX_SPA_PARAM_ENUM_FORMAT   3u
#define PHX_SPA_MEDIA_AUDIO         1u
#define PHX_SPA_SUBTYPE_RAW         1u
#define PHX_SPA_MEDIA_APP           6u
#define PHX_SPA_SUBTYPE_CONTROL     393217u
#define PHX_SPA_FMT_MEDIA_TYPE      1u
#define PHX_SPA_FMT_MEDIA_SUBTYPE   2u
#define PHX_SPA_FMT_AUDIO_FORMAT    65537u
#define PHX_SPA_FMT_AUDIO_RATE      65539u
#define PHX_SPA_FMT_AUDIO_CHANNELS  65540u
#define PHX_SPA_AUDIO_F32_LE        283u
#define PHX_SPA_DIR_INPUT           0u
#define PHX_SPA_DIR_OUTPUT          1u
#define PHX_PW_ID_ANY               0xFFFFFFFFu
#define PHX_PW_FLAG_AUTOCONNECT     (1u << 0)
#define PHX_PW_FLAG_MAP_BUFFERS     (1u << 2)
#define PHX_PW_FLAG_RT_PROCESS      (1u << 4)
#define PHX_PW_VERSION_STREAM_EV    2u
#define PHX_PW_STATE_UNCONNECTED    0

int phx_audio_load_pipewire(PhxPwApi* api) {
    memset(api, 0, sizeof(*api));
    api->lib = dlopen("libpipewire-0.3.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!api->lib) {
        api->lib = dlopen("libpipewire-0.3.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!api->lib) {
        return 0;
    }
    *(void**)(&api->pw_init)                  = dlsym(api->lib, "pw_init");
    *(void**)(&api->pw_get_library_version)   = dlsym(api->lib, "pw_get_library_version");
    *(void**)(&api->pw_thread_loop_new)       = dlsym(api->lib, "pw_thread_loop_new");
    *(void**)(&api->pw_thread_loop_destroy)   = dlsym(api->lib, "pw_thread_loop_destroy");
    *(void**)(&api->pw_thread_loop_get_loop)  = dlsym(api->lib, "pw_thread_loop_get_loop");
    *(void**)(&api->pw_thread_loop_start)     = dlsym(api->lib, "pw_thread_loop_start");
    *(void**)(&api->pw_thread_loop_stop)      = dlsym(api->lib, "pw_thread_loop_stop");
    *(void**)(&api->pw_thread_loop_lock)      = dlsym(api->lib, "pw_thread_loop_lock");
    *(void**)(&api->pw_thread_loop_unlock)    = dlsym(api->lib, "pw_thread_loop_unlock");
    *(void**)(&api->pw_properties_new)        = dlsym(api->lib, "pw_properties_new");
    *(void**)(&api->pw_stream_new_simple)     = dlsym(api->lib, "pw_stream_new_simple");
    *(void**)(&api->pw_stream_connect)        = dlsym(api->lib, "pw_stream_connect");
    *(void**)(&api->pw_stream_disconnect)     = dlsym(api->lib, "pw_stream_disconnect");
    *(void**)(&api->pw_stream_destroy)        = dlsym(api->lib, "pw_stream_destroy");
    *(void**)(&api->pw_stream_dequeue_buffer) = dlsym(api->lib, "pw_stream_dequeue_buffer");
    *(void**)(&api->pw_stream_queue_buffer)   = dlsym(api->lib, "pw_stream_queue_buffer");
    if (!api->pw_init || !api->pw_thread_loop_new || !api->pw_stream_new_simple ||
        !api->pw_stream_connect || !api->pw_stream_dequeue_buffer || !api->pw_stream_queue_buffer) {
        dlclose(api->lib);
        memset(api, 0, sizeof(*api));
        return 0;
    }
    return 1;
}

static void phx_build_spa_audio_pod(uint32_t out_words[36], uint32_t rate, uint32_t channels) {
    uint32_t i = 0u;
    out_words[i++] = 128u;
    out_words[i++] = PHX_SPA_TYPE_OBJECT;
    out_words[i++] = PHX_SPA_TYPE_OBJECT_FORMAT;
    out_words[i++] = PHX_SPA_PARAM_ENUM_FORMAT;
    out_words[i++] = PHX_SPA_FMT_MEDIA_TYPE;     out_words[i++] = 0u;
    out_words[i++] = 4u; out_words[i++] = PHX_SPA_TYPE_ID;  out_words[i++] = PHX_SPA_MEDIA_AUDIO; out_words[i++] = 0u;
    out_words[i++] = PHX_SPA_FMT_MEDIA_SUBTYPE;  out_words[i++] = 0u;
    out_words[i++] = 4u; out_words[i++] = PHX_SPA_TYPE_ID;  out_words[i++] = PHX_SPA_SUBTYPE_RAW; out_words[i++] = 0u;
    out_words[i++] = PHX_SPA_FMT_AUDIO_FORMAT;   out_words[i++] = 0u;
    out_words[i++] = 4u; out_words[i++] = PHX_SPA_TYPE_ID;  out_words[i++] = PHX_SPA_AUDIO_F32_LE; out_words[i++] = 0u;
    out_words[i++] = PHX_SPA_FMT_AUDIO_RATE;     out_words[i++] = 0u;
    out_words[i++] = 4u; out_words[i++] = PHX_SPA_TYPE_INT; out_words[i++] = rate; out_words[i++] = 0u;
    out_words[i++] = PHX_SPA_FMT_AUDIO_CHANNELS; out_words[i++] = 0u;
    out_words[i++] = 4u; out_words[i++] = PHX_SPA_TYPE_INT; out_words[i++] = channels; out_words[i++] = 0u;
}

static void phx_build_spa_midi_pod(uint32_t out_words[18]) {
    uint32_t i = 0u;
    out_words[i++] = 56u;
    out_words[i++] = PHX_SPA_TYPE_OBJECT;
    out_words[i++] = PHX_SPA_TYPE_OBJECT_FORMAT;
    out_words[i++] = PHX_SPA_PARAM_ENUM_FORMAT;
    out_words[i++] = PHX_SPA_FMT_MEDIA_TYPE;    out_words[i++] = 0u;
    out_words[i++] = 4u; out_words[i++] = PHX_SPA_TYPE_ID; out_words[i++] = PHX_SPA_MEDIA_APP; out_words[i++] = 0u;
    out_words[i++] = PHX_SPA_FMT_MEDIA_SUBTYPE; out_words[i++] = 0u;
    out_words[i++] = 4u; out_words[i++] = PHX_SPA_TYPE_ID; out_words[i++] = PHX_SPA_SUBTYPE_CONTROL; out_words[i++] = 0u;
}

static void phx_pw_on_capture(void* raw) {
    PhxAudioStream* s = (PhxAudioStream*)raw;
    PhxPwBuffer* b = s->pw.pw_stream_dequeue_buffer(s->pw_in_stream);
    if (!b) return;
    if (b->buffer && b->buffer->n_datas > 0u && b->buffer->datas[0].data &&
        b->buffer->datas[0].chunk && s->duplex_in_buf) {
        uint32_t bytes = b->buffer->datas[0].chunk->size;
        uint32_t max_b = s->duplex_cap_frames * s->channels * (uint32_t)sizeof(float);
        if (bytes > max_b) bytes = max_b;
        memcpy(s->duplex_in_buf, (const uint8_t*)b->buffer->datas[0].data + b->buffer->datas[0].chunk->offset, bytes);
    }
    s->pw.pw_stream_queue_buffer(s->pw_in_stream, b);
}

static void phx_pw_on_midi(void* raw) {
    PhxAudioStream* s = (PhxAudioStream*)raw;
    PhxPwBuffer* b = s->pw.pw_stream_dequeue_buffer(s->pw_midi_stream);
    if (b) s->pw.pw_stream_queue_buffer(s->pw_midi_stream, b);
}

static void phx_pw_on_process(void* raw) {
    PhxAudioStream* s = (PhxAudioStream*)raw;
    uint32_t prev_fp = 0u;
    uint32_t ftz = phx_audio_enable_ftz_daz(&prev_fp);
    atomic_store_explicit(&s->ftz_daz_active, ftz, memory_order_relaxed);

    PhxPwBuffer* b = s->pw.pw_stream_dequeue_buffer(s->pw_out_stream);
    if (!b) {
        atomic_fetch_add_explicit(&s->xruns, 1u, memory_order_relaxed);
        return;
    }
    PhxSpaBuffer* buf = b->buffer;
    if (!buf || buf->n_datas == 0u || !buf->datas[0].data) {
        s->pw.pw_stream_queue_buffer(s->pw_out_stream, b);
        return;
    }
    float* dst = (float*)buf->datas[0].data;
    uint32_t stride = s->channels * (uint32_t)sizeof(float);
    uint32_t max_frames = buf->datas[0].maxsize / stride;
    uint32_t n_frames = (b->requested > 0u && b->requested <= max_frames)
        ? (uint32_t)b->requested
        : (s->quantum_frames <= max_frames ? s->quantum_frames : max_frames);

    uint64_t t0 = phx_time_ns();
    if (s->cb && n_frames > 0u) {
        const float* in_ptr = ((s->flags & PHX_AUDIO_FLAG_CAPTURE) && s->duplex_in_buf) ? s->duplex_in_buf : NULL;
        s->cb(in_ptr, dst, n_frames, s->user_ctx);
    } else if (n_frames > 0u) {
        memset(dst, 0, (size_t)n_frames * stride);
    }
    uint64_t dt = phx_time_ns() - t0;

    if (buf->datas[0].chunk) {
        buf->datas[0].chunk->offset = 0u;
        buf->datas[0].chunk->stride = (int32_t)stride;
        buf->datas[0].chunk->size   = n_frames * stride;
    }
    s->pw.pw_stream_queue_buffer(s->pw_out_stream, b);
    phx_audio_record_cb_timing(s, dt, n_frames);
}

/* A stream without a sink is only paused, and the session manager resumes it on the next one. It becomes
 * unconnected when the server goes away, and nothing reconnects it then. */
static void phx_pw_on_state(void* raw, int old_state, int state, const char* err) {
    (void)old_state;
    (void)err;
    if (state <= PHX_PW_STATE_UNCONNECTED) phx_audio_device_lost((PhxAudioStream*)raw);
}

static void phx_pw_disconnect(PhxAudioStream* s) {
    if (s->pw_loop) {
        s->pw.pw_thread_loop_lock(s->pw_loop);
        if (s->pw_midi_stream) s->pw.pw_stream_destroy(s->pw_midi_stream);
        if (s->pw_in_stream) s->pw.pw_stream_destroy(s->pw_in_stream);
        if (s->pw_out_stream) s->pw.pw_stream_destroy(s->pw_out_stream);
        s->pw.pw_thread_loop_unlock(s->pw_loop);
        s->pw.pw_thread_loop_destroy(s->pw_loop);
    }
    if (s->duplex_in_buf) phx_free_aligned(s->duplex_in_buf);
    s->pw_loop = NULL;
    s->pw_out_stream = NULL;
    s->pw_in_stream = NULL;
    s->pw_midi_stream = NULL;
    s->duplex_in_buf = NULL;
    atomic_store_explicit(&s->midi_port_active, 0u, memory_order_relaxed);
}

static int phx_pw_connect(PhxAudioStream* s) {
    const char* app = s->app_name;
    s->pw_loop = s->pw.pw_thread_loop_new(app, NULL);
    if (!s->pw_loop) return 0;

    char lat_str[32];
    snprintf(lat_str, sizeof(lat_str), "%u/%u", s->quantum_frames, s->sample_rate);
    void* props = s->pw.pw_properties_new(
        "media.type", "Audio", "media.category", "Playback",
        "media.role", "Production", "node.latency", lat_str, NULL
    );

    memset(&s->pw_out_events, 0, sizeof(s->pw_out_events));
    s->pw_out_events.version = PHX_PW_VERSION_STREAM_EV;
    s->pw_out_events.state_changed = phx_pw_on_state;
    s->pw_out_events.process = phx_pw_on_process;

    s->pw.pw_thread_loop_lock(s->pw_loop);
    void* loop = s->pw.pw_thread_loop_get_loop(s->pw_loop);
    s->pw_out_stream = s->pw.pw_stream_new_simple(loop, app, props, &s->pw_out_events, s);
    if (!s->pw_out_stream) {
        s->pw.pw_thread_loop_unlock(s->pw_loop);
        phx_pw_disconnect(s);
        return 0;
    }

    uint32_t pod_words[36];
    phx_build_spa_audio_pod(pod_words, s->sample_rate, s->channels);
    const void* params[1] = { (const void*)pod_words };
    uint32_t pw_flags = PHX_PW_FLAG_AUTOCONNECT | PHX_PW_FLAG_MAP_BUFFERS | PHX_PW_FLAG_RT_PROCESS;
    if (s->pw.pw_stream_connect(s->pw_out_stream, PHX_SPA_DIR_OUTPUT, PHX_PW_ID_ANY, pw_flags, params, 1u) < 0) {
        s->pw.pw_thread_loop_unlock(s->pw_loop);
        phx_pw_disconnect(s);
        return 0;
    }

    if (s->flags & PHX_AUDIO_FLAG_CAPTURE) {
        s->duplex_cap_frames = s->quantum_frames * 4u;
        s->duplex_in_buf = (float*)phx_alloc_zeroed((uint64_t)s->duplex_cap_frames * s->channels * sizeof(float), 64u);
        void* cprops = s->pw.pw_properties_new("media.type", "Audio", "media.category", "Capture", "node.latency", lat_str, NULL);
        memset(&s->pw_in_events, 0, sizeof(s->pw_in_events));
        s->pw_in_events.version = PHX_PW_VERSION_STREAM_EV;
        s->pw_in_events.process = phx_pw_on_capture;
        s->pw_in_stream = s->pw.pw_stream_new_simple(loop, "Phoenix Capture", cprops, &s->pw_in_events, s);
        if (s->pw_in_stream) {
            (void)s->pw.pw_stream_connect(s->pw_in_stream, PHX_SPA_DIR_INPUT, PHX_PW_ID_ANY, pw_flags, params, 1u);
        }
    }

    if (s->flags & PHX_AUDIO_FLAG_MIDI_PORT) {
        void* mprops = s->pw.pw_properties_new("media.type", "Midi", "media.category", "Capture", "media.role", "Production", NULL);
        memset(&s->pw_midi_events, 0, sizeof(s->pw_midi_events));
        s->pw_midi_events.version = PHX_PW_VERSION_STREAM_EV;
        s->pw_midi_events.process = phx_pw_on_midi;
        s->pw_midi_stream = s->pw.pw_stream_new_simple(loop, "Phoenix MIDI", mprops, &s->pw_midi_events, s);
        if (s->pw_midi_stream) {
            uint32_t mpod[18];
            phx_build_spa_midi_pod(mpod);
            const void* mparams[1] = { (const void*)mpod };
            if (s->pw.pw_stream_connect(s->pw_midi_stream, PHX_SPA_DIR_INPUT, PHX_PW_ID_ANY, pw_flags, mparams, 1u) == 0) {
                atomic_store_explicit(&s->midi_port_active, 1u, memory_order_relaxed);
            }
        }
    }
    s->pw.pw_thread_loop_unlock(s->pw_loop);
    return 1;
}

static int phx_reopen_pipewire(PhxAudioStream* s) {
    if (s->pw_loop) s->pw.pw_thread_loop_stop(s->pw_loop);
    phx_pw_disconnect(s);
    return phx_pw_connect(s);
}

static int phx_open_pipewire(PhxAudioStream* s, const PhxAudioConfig* cfg) {
    if (!phx_audio_load_pipewire(&s->pw)) return 0;
    s->pw.pw_init(NULL, NULL);
    phx_audio_str_copy(s->app_name, sizeof(s->app_name), (cfg->app_name && cfg->app_name[0]) ? cfg->app_name : "Phoenix Audio");
    if (!phx_pw_connect(s)) {
        dlclose(s->pw.lib);
        memset(&s->pw, 0, sizeof(s->pw));
        return 0;
    }

    s->backend_id = PHX_AUDIO_BACKEND_PIPEWIRE;
    atomic_store_explicit(&s->latency_frames, s->quantum_frames, memory_order_relaxed);
    phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), "PipeWire");
    phx_audio_str_copy(s->device_name, sizeof(s->device_name), (cfg->device_id && cfg->device_id[0]) ? cfg->device_id : "PipeWire Default");
    return 1;
}
#endif

/* ==================== Lost Output Device Recovery ==================== */

static int phx_audio_start_backend(PhxAudioStream* s) {
#if !defined(_WIN32)
    /* The recovery thread starts a lost device once it is open again. */
    if (atomic_load_explicit(&s->device_lost, memory_order_acquire)) return 1;
#endif
#if defined(_WIN32)
    if (s->backend_id == PHX_AUDIO_BACKEND_WASAPI) return phx_audio_start_wasapi(s);
#elif defined(__APPLE__)
    if (s->backend_id == PHX_AUDIO_BACKEND_COREAUDIO) return phx_audio_start_coreaudio(s);
#elif defined(__ANDROID__)
    if (s->backend_id == PHX_AUDIO_BACKEND_AAUDIO) return phx_audio_start_aaudio(s);
#else
    if (s->backend_id == PHX_AUDIO_BACKEND_PIPEWIRE) return s->pw.pw_thread_loop_start(s->pw_loop) >= 0;
    if (s->backend_id == PHX_AUDIO_BACKEND_ALSA) return phx_audio_start_alsa(s);
#endif
    return 1;
}

#if !defined(_WIN32)
/* Replaces the lost device without starting the new one. */
static int phx_audio_reopen_backend(PhxAudioStream* s) {
#if defined(__APPLE__)
    return phx_audio_reopen_coreaudio(s);
#elif defined(__ANDROID__)
    return phx_audio_reopen_aaudio(s);
#else
    return s->backend_id == PHX_AUDIO_BACKEND_PIPEWIRE ? phx_reopen_pipewire(s) : phx_audio_reopen_alsa(s);
#endif
}

static void phx_audio_wake_recovery(PhxAudioStream* s) {
    pthread_mutex_lock(&s->recovery_lock);
    pthread_cond_signal(&s->recovery_cond);
    pthread_mutex_unlock(&s->recovery_lock);
}

/* Returns 0 as soon as the stream is stopping. */
static int phx_audio_retry_wait(const PhxAudioStream* s) {
    for (uint32_t ms = 0u; ms < PHX_AUDIO_RETRY_MS; ms += 10u) {
        if (atomic_load_explicit(&s->stop_req, memory_order_acquire)) return 0;
        struct timespec ts = { 0, 10000000L };
        (void)nanosleep(&ts, NULL);
    }
    return !atomic_load_explicit(&s->stop_req, memory_order_acquire);
}

/* Reopens lost devices away from the thread that noticed. PipeWire, CoreAudio and AAudio streams cannot be
 * closed from their own callbacks, and threads that an ALSA plugin creates in snd_pcm_open would inherit
 * SCHED_FIFO from the audio thread. */
static void* phx_audio_recovery_main(void* raw) {
    PhxAudioStream* s = (PhxAudioStream*)raw;
    for (;;) {
        pthread_mutex_lock(&s->recovery_lock);
        while (!atomic_load_explicit(&s->device_lost, memory_order_acquire) &&
               !atomic_load_explicit(&s->stop_req, memory_order_acquire)) {
            pthread_cond_wait(&s->recovery_cond, &s->recovery_lock);
        }
        pthread_mutex_unlock(&s->recovery_lock);
        if (!phx_audio_retry_wait(s)) return NULL;
        if (!phx_audio_reopen_backend(s)) continue;
        /* Clear the flag before starting. The new device can already be lost when start returns. */
        atomic_store_explicit(&s->device_lost, 0u, memory_order_release);
        if (phx_audio_start_backend(s)) {
            atomic_fetch_add_explicit(&s->reconnect_count, 1u, memory_order_relaxed);
        } else {
            atomic_store_explicit(&s->device_lost, 1u, memory_order_release);
        }
    }
}
#endif

void phx_audio_device_lost(PhxAudioStream* s) {
    /* Closing a device on purpose raises the same events. */
    if (atomic_load_explicit(&s->stop_req, memory_order_acquire)) return;
    atomic_store_explicit(&s->device_lost, 1u, memory_order_release);
#if !defined(_WIN32)
    phx_audio_wake_recovery(s);
#endif
}

uint32_t phx_audio_stream_is_lost(const PhxAudioStream* s) {
    return s ? atomic_load_explicit(&s->device_lost, memory_order_acquire) : 0u;
}

uint32_t phx_audio_stream_reconnect_count(const PhxAudioStream* s) {
    return s ? atomic_load_explicit(&s->reconnect_count, memory_order_relaxed) : 0u;
}

int32_t phx_audio_stream_reopen(PhxAudioStream* s) {
    if (!s) return PHX_AUDIO_ERR_INVALID;
    if (s->backend_id == PHX_AUDIO_BACKEND_NULL || !atomic_load_explicit(&s->is_running, memory_order_acquire)) {
        return PHX_AUDIO_ERR_STATE;
    }
    phx_audio_device_lost(s);
    return PHX_AUDIO_OK;
}

/* ==================== Stream Open / Start / Stop / Close / Stats / Null ==================== */

int32_t phx_audio_open(
    const PhxAudioConfig* cfg,
    PhxAudioCallback      cb,
    void*                 user_ctx,
    PhxAudioStream**      out_stream
) {
    if (!cfg || !out_stream) return PHX_AUDIO_ERR_INVALID;
    *out_stream = NULL;
    uint32_t sr = cfg->sample_rate ? cfg->sample_rate : 48000u;
    uint32_t ch = cfg->channels ? cfg->channels : 2u;
    uint32_t q  = cfg->quantum_frames ? cfg->quantum_frames : 128u;
    if (sr < 8000u || sr > 384000u || ch < 1u || ch > 8u || q < 16u || q > 4096u) {
        return PHX_AUDIO_ERR_INVALID;
    }

    PhxAudioStream* s = (PhxAudioStream*)calloc(1u, sizeof(PhxAudioStream));
    if (!s) return PHX_AUDIO_ERR_OOM;
    s->sample_rate = sr;
    s->channels = ch;
    s->quantum_frames = q;
    s->flags = cfg->flags ? cfg->flags : PHX_AUDIO_FLAG_PLAYBACK;
    s->cb = cb;
    s->user_ctx = user_ctx;
    atomic_init(&s->latency_frames, q);
    atomic_init(&s->callbacks_total, 0u);
    atomic_init(&s->frames_total, 0u);
    atomic_init(&s->xruns, 0u);
    atomic_init(&s->cpu_load_x100, 0u);
    atomic_init(&s->is_running, 0u);
    atomic_init(&s->ftz_daz_active, 0u);
    atomic_init(&s->midi_port_active, 0u);
    atomic_init(&s->stop_req, 1u); /* Cleared by phx_audio_start */
    atomic_init(&s->device_lost, 0u);
    atomic_init(&s->reconnect_count, 0u);

    uint32_t pref = cfg->backend_pref;
    int opened = 0;

#if defined(_WIN32)
    if (!opened && (pref == PHX_AUDIO_BACKEND_AUTO || pref == PHX_AUDIO_BACKEND_WASAPI)) {
        opened = phx_audio_open_wasapi(s, cfg);
    }
#elif defined(__APPLE__)
    if (!opened && (pref == PHX_AUDIO_BACKEND_AUTO || pref == PHX_AUDIO_BACKEND_COREAUDIO)) {
        opened = phx_audio_open_coreaudio(s, cfg);
    }
#elif defined(__ANDROID__)
    if (!opened && (pref == PHX_AUDIO_BACKEND_AUTO || pref == PHX_AUDIO_BACKEND_AAUDIO)) {
        opened = phx_audio_open_aaudio(s, cfg);
    }
#else
    if (!opened && (pref == PHX_AUDIO_BACKEND_AUTO || pref == PHX_AUDIO_BACKEND_PIPEWIRE)) {
        opened = phx_open_pipewire(s, cfg);
    }
    if (!opened && (pref == PHX_AUDIO_BACKEND_AUTO || pref == PHX_AUDIO_BACKEND_ALSA)) {
        opened = phx_audio_open_alsa(s, cfg);
    }
#endif

    if (!opened && (pref == PHX_AUDIO_BACKEND_AUTO || pref == PHX_AUDIO_BACKEND_NULL)) {
        s->backend_id = PHX_AUDIO_BACKEND_NULL;
        atomic_store_explicit(&s->latency_frames, s->quantum_frames, memory_order_relaxed);
        phx_audio_str_copy(s->backend_name, sizeof(s->backend_name), "Null-Offline");
        phx_audio_str_copy(s->device_name, sizeof(s->device_name), "Deterministic Null Backend");
        opened = 1;
    }

    if (!opened) {
        free(s);
        return PHX_AUDIO_ERR_UNAVAIL;
    }
#if !defined(_WIN32)
    pthread_mutex_init(&s->recovery_lock, NULL);
    pthread_cond_init(&s->recovery_cond, NULL);
#endif
    *out_stream = s;
    return PHX_AUDIO_OK;
}

int32_t phx_audio_start(PhxAudioStream* s) {
    if (!s) return PHX_AUDIO_ERR_INVALID;
    if (atomic_load_explicit(&s->is_running, memory_order_acquire)) return PHX_AUDIO_OK;
    atomic_store_explicit(&s->stop_req, 0u, memory_order_release);
    if (!phx_audio_start_backend(s)) return PHX_AUDIO_ERR_INIT;
    atomic_store_explicit(&s->is_running, 1u, memory_order_release);

#if !defined(_WIN32)
    if (s->backend_id != PHX_AUDIO_BACKEND_NULL) {
        s->recovery_started = pthread_create(&s->recovery_thread, NULL, phx_audio_recovery_main, s) == 0;
        if (!s->recovery_started) {
            (void)phx_audio_stop(s);
            return PHX_AUDIO_ERR_INIT;
        }
    }
#endif
    return PHX_AUDIO_OK;
}

int32_t phx_audio_stop(PhxAudioStream* s) {
    if (!s) return PHX_AUDIO_ERR_INVALID;
    if (!atomic_load_explicit(&s->is_running, memory_order_acquire)) return PHX_AUDIO_OK;
    atomic_store_explicit(&s->stop_req, 1u, memory_order_release);

#if !defined(_WIN32)
    if (s->recovery_started) {
        phx_audio_wake_recovery(s);
        pthread_join(s->recovery_thread, NULL);
        s->recovery_started = 0;
    }
#endif
#if defined(_WIN32)
    if (s->backend_id == PHX_AUDIO_BACKEND_WASAPI) phx_audio_stop_wasapi(s);
#elif defined(__APPLE__)
    if (s->backend_id == PHX_AUDIO_BACKEND_COREAUDIO) phx_audio_stop_coreaudio(s);
#elif defined(__ANDROID__)
    if (s->backend_id == PHX_AUDIO_BACKEND_AAUDIO) phx_audio_stop_aaudio(s);
#else
    if (s->backend_id == PHX_AUDIO_BACKEND_PIPEWIRE && s->pw_loop) {
        s->pw.pw_thread_loop_stop(s->pw_loop);
    } else if (s->backend_id == PHX_AUDIO_BACKEND_ALSA) {
        phx_audio_stop_alsa(s);
    }
#endif
    atomic_store_explicit(&s->is_running, 0u, memory_order_release);
    return PHX_AUDIO_OK;
}

void phx_audio_close(PhxAudioStream* s) {
    if (!s) return;
    (void)phx_audio_stop(s);
#if defined(_WIN32)
    if (s->backend_id == PHX_AUDIO_BACKEND_WASAPI) phx_audio_close_wasapi(s);
#elif defined(__APPLE__)
    if (s->backend_id == PHX_AUDIO_BACKEND_COREAUDIO) phx_audio_close_coreaudio(s);
#elif defined(__ANDROID__)
    if (s->backend_id == PHX_AUDIO_BACKEND_AAUDIO) phx_audio_close_aaudio(s);
#else
    if (s->backend_id == PHX_AUDIO_BACKEND_PIPEWIRE) {
        phx_pw_disconnect(s);
        if (s->pw.lib) dlclose(s->pw.lib);
    } else if (s->backend_id == PHX_AUDIO_BACKEND_ALSA) {
        phx_audio_close_alsa(s);
    }
#endif
#if !defined(_WIN32)
    pthread_cond_destroy(&s->recovery_cond);
    pthread_mutex_destroy(&s->recovery_lock);
#endif
    free(s);
}

int32_t phx_audio_get_stats(const PhxAudioStream* s, PhxAudioStats* out_stats) {
    if (!s || !out_stats) return PHX_AUDIO_ERR_INVALID;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->callbacks_total  = atomic_load_explicit(&s->callbacks_total, memory_order_relaxed);
    out_stats->frames_total     = atomic_load_explicit(&s->frames_total, memory_order_relaxed);
    out_stats->xruns            = atomic_load_explicit(&s->xruns, memory_order_relaxed);
    out_stats->sample_rate      = s->sample_rate;
    out_stats->channels         = s->channels;
    out_stats->latency_frames   = atomic_load_explicit(&s->latency_frames, memory_order_relaxed);
    out_stats->backend_id       = s->backend_id;
    out_stats->cpu_load_x100    = atomic_load_explicit(&s->cpu_load_x100, memory_order_relaxed);
    out_stats->is_running       = atomic_load_explicit(&s->is_running, memory_order_acquire);
    out_stats->ftz_daz_active   = atomic_load_explicit(&s->ftz_daz_active, memory_order_relaxed);
    out_stats->midi_port_active = atomic_load_explicit(&s->midi_port_active, memory_order_relaxed);
    phx_audio_str_copy(out_stats->backend_name, sizeof(out_stats->backend_name), s->backend_name);
    phx_audio_str_copy(out_stats->device_name, sizeof(out_stats->device_name), s->device_name);
    return PHX_AUDIO_OK;
}

int32_t phx_audio_null_render(
    PhxAudioStream* s,
    const float*    in_interleaved,
    float*          out_interleaved,
    uint32_t        num_frames
) {
    if (!s || !out_interleaved || num_frames == 0u) return PHX_AUDIO_ERR_INVALID;
    if (s->backend_id != PHX_AUDIO_BACKEND_NULL) return PHX_AUDIO_ERR_STATE;
    uint32_t prev_fp = 0u;
    uint32_t ftz = phx_audio_enable_ftz_daz(&prev_fp);
    atomic_store_explicit(&s->ftz_daz_active, ftz, memory_order_relaxed);

    uint64_t t0 = phx_time_ns();
    if (s->cb) {
        s->cb(in_interleaved, out_interleaved, num_frames, s->user_ctx);
    } else {
        memset(out_interleaved, 0, (size_t)num_frames * s->channels * sizeof(float));
    }
    uint64_t dt = phx_time_ns() - t0;
    phx_audio_restore_ftz_daz(prev_fp, ftz);
    phx_audio_record_cb_timing(s, dt, num_frames);
    return PHX_AUDIO_OK;
}
