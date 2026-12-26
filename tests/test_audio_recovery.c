/* Output device loss and recovery on the Linux backends. The PAL sources are compiled in with dlopen
 * replaced, so phx_audio_open loads the scripted ALSA and PipeWire libraries below. */
#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void* fake_dlopen(const char* name, int flags);
static void* fake_dlsym(void* lib, const char* name);
static int   fake_dlclose(void* lib);
#define dlopen  fake_dlopen
#define dlsym   fake_dlsym
#define dlclose fake_dlclose
#include "../pal/phx_audio_backends.c"
#include "../pal/phx_audio_io.c"

#define PERIOD 64u
#define BUFFER (2u * PERIOD)

static void sleep_ms(long ms) {
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

/* Polls for up to two seconds. */
#define WAIT_FOR(cond)                                                \
    do {                                                              \
        for (int ms = 0; !(cond) && ms < 2000; ++ms) sleep_ms(1);     \
        assert(cond);                                                 \
    } while (0)

static _Atomic uint32_t g_callbacks;

static void audio_cb(const float* in, float* out, uint32_t frames, void* ctx) {
    (void)in;
    (void)ctx;
    memset(out, 0, (size_t)frames * 2u * sizeof(float));
    atomic_fetch_add(&g_callbacks, 1u);
}

static void wait_for_playback(void) {
    uint32_t seen = atomic_load(&g_callbacks);
    WAIT_FOR(atomic_load(&g_callbacks) >= seen + 8u);
}

/* ==================== Scripted ALSA ==================== */

typedef enum { IO_NONE, IO_WAIT, IO_AVAIL, IO_BEGIN, IO_COMMIT, IO_START, IO_WRITEI } IoCall;

/* Set by the test. */
static _Atomic int      g_failing_call;  /* IoCall that returns g_io_rc */
static _Atomic int      g_io_rc;
static _Atomic int      g_failures;      /* Failures left, or -1 for no limit */
static _Atomic int      g_recovers_ok;
static _Atomic int      g_open_rc;
static _Atomic uint32_t g_granted_rate;
static _Atomic int      g_rw_only;

/* Read by the test. */
static _Atomic uint32_t g_calls, g_opens, g_closes, g_recovers, g_starts;

/* Not atomic: ThreadSanitizer proves that one thread at a time owns the device. */
static uintptr_t g_handle;
static int       g_prepared, g_running;
static uint32_t  g_queued;
static float     g_ring[BUFFER * 2u];

static void use_handle(void* pcm) {
    atomic_fetch_add(&g_calls, 1u);
    assert(g_handle != 0u && (uintptr_t)pcm == g_handle);
}

static int io_error(void* pcm, IoCall call) {
    use_handle(pcm);
    if (!g_prepared) return -EBADFD;
    if (atomic_load(&g_failing_call) != (int)call || atomic_load(&g_failures) == 0) return 0;
    if (atomic_load(&g_failures) > 0) atomic_fetch_sub(&g_failures, 1);
    return atomic_load(&g_io_rc);
}

static int fake_pcm_open(void** pcm, const char* name, int stream, int mode) {
    (void)stream;
    (void)mode;
    atomic_fetch_add(&g_calls, 1u);
    assert(strcmp(name, "default") == 0 && g_handle == 0u);
    if (atomic_load(&g_open_rc) < 0) return atomic_load(&g_open_rc);
    g_handle = 0x1000u + atomic_fetch_add(&g_opens, 1u);
    *pcm = (void*)g_handle;
    return 0;
}
static int fake_pcm_close(void* pcm) {
    use_handle(pcm);
    g_handle = 0u;
    atomic_fetch_add(&g_closes, 1u);
    return 0;
}
static int  fake_hw_malloc(void** hw) { *hw = g_ring; return 0; }
static void fake_hw_free(void* hw) { (void)hw; }
static int  fake_hw_any(void* pcm, void* hw) { (void)hw; use_handle(pcm); return 0; }
static int  fake_hw_int(void* pcm, void* hw, int value) { (void)hw; (void)value; use_handle(pcm); return 0; }
static int  fake_hw_uint(void* pcm, void* hw, unsigned int value) { (void)hw; (void)value; use_handle(pcm); return 0; }
static int  fake_hw_access(void* pcm, void* hw, int access) {
    (void)hw;
    use_handle(pcm);
    return access == 0 && atomic_load(&g_rw_only) ? -EINVAL : 0;
}
static int fake_hw_rate(void* pcm, void* hw, unsigned int* rate, int* dir) {
    (void)hw;
    (void)dir;
    use_handle(pcm);
    *rate = atomic_load(&g_granted_rate);
    return 0;
}
static int fake_hw_period(void* pcm, void* hw, phx_snd_pcm_uframes_t* frames, int* dir) {
    (void)hw;
    (void)dir;
    use_handle(pcm);
    *frames = PERIOD;
    return 0;
}
static int fake_hw_buffer(void* pcm, void* hw, phx_snd_pcm_uframes_t* frames) {
    (void)hw;
    use_handle(pcm);
    *frames = BUFFER;
    return 0;
}
static int fake_prepare(void* pcm) {
    use_handle(pcm);
    g_prepared = 1;
    g_running = 0;
    g_queued = 0u;
    return 0;
}
static int fake_hw_params(void* pcm, void* hw) { (void)hw; return fake_prepare(pcm); }
static int fake_drop(void* pcm) {
    use_handle(pcm);
    g_prepared = 0;
    return 0;
}
static int fake_state(void* pcm) { use_handle(pcm); return g_running ? 3 : 2; }
static int fake_start(void* pcm) {
    int err = io_error(pcm, IO_START);
    if (err < 0) return err;
    g_running = 1;
    atomic_fetch_add(&g_starts, 1u);
    return 0;
}
/* Like libasound, returns 0 or the error it could not clear. */
static int fake_recover(void* pcm, int err, int silent) {
    (void)silent;
    use_handle(pcm);
    atomic_fetch_add(&g_recovers, 1u);
    return err == -EPIPE && atomic_load(&g_recovers_ok) ? fake_prepare(pcm) : err;
}
static int fake_wait(void* pcm, int timeout_ms) {
    int err = io_error(pcm, IO_WAIT);
    if (err < 0) return err;
    if (!g_running && g_queued == BUFFER) {
        sleep_ms(timeout_ms);
        return 0;
    }
    if (g_running) {
        sleep_ms(1);
        g_queued -= PERIOD;
    }
    return 1;
}
static phx_snd_pcm_sframes_t fake_avail(void* pcm) {
    int err = io_error(pcm, IO_AVAIL);
    return err < 0 ? err : (phx_snd_pcm_sframes_t)(BUFFER - g_queued);
}
static int fake_mmap_begin(void* pcm, const PhxSndPcmChannelArea** areas, phx_snd_pcm_uframes_t* offset, phx_snd_pcm_uframes_t* frames) {
    static const PhxSndPcmChannelArea area = { g_ring, 0u, 64u };
    int err = io_error(pcm, IO_BEGIN);
    if (err < 0) return err;
    *areas = &area;
    *offset = 0u;
    assert(*frames <= BUFFER);
    return 0;
}
static phx_snd_pcm_sframes_t fake_mmap_commit(void* pcm, phx_snd_pcm_uframes_t offset, phx_snd_pcm_uframes_t frames) {
    (void)offset;
    int err = io_error(pcm, IO_COMMIT);
    if (err < 0) return err;
    g_queued += (uint32_t)frames;
    assert(g_queued <= BUFFER);
    return (phx_snd_pcm_sframes_t)frames;
}
static phx_snd_pcm_sframes_t fake_writei(void* pcm, const void* buf, phx_snd_pcm_uframes_t frames) {
    (void)buf;
    int err = io_error(pcm, IO_WRITEI);
    if (err < 0) return err;
    sleep_ms(1);
    return (phx_snd_pcm_sframes_t)frames;
}

/* ==================== Scripted PipeWire ==================== */

static _Atomic int              g_pw_available, g_pw_connect_rc;
static _Atomic int              g_pw_loops, g_pw_streams;  /* Live objects */
static const PhxPwStreamEvents* g_pw_events;
static void*                    g_pw_data;
static int                      g_pw_loop, g_pw_stream;

static void  fake_pw_init(int* argc, char*** argv) { (void)argc; (void)argv; }
static void* fake_pw_loop_new(const char* name, const void* props) {
    (void)props;
    assert(strcmp(name, "Recovery Test") == 0);
    atomic_fetch_add(&g_pw_loops, 1);
    return &g_pw_loop;
}
static void  fake_pw_loop_destroy(void* loop) { (void)loop; atomic_fetch_sub(&g_pw_loops, 1); }
static void* fake_pw_loop_get(void* loop) { return loop; }
static int   fake_pw_loop_start(void* loop) { (void)loop; return 0; }
static void  fake_pw_loop_op(void* loop) { (void)loop; }
static void* fake_pw_properties(const char* key, ...) { (void)key; return NULL; }
static void* fake_pw_stream_new(void* loop, const char* name, void* props, const PhxPwStreamEvents* events, void* data) {
    (void)loop;
    (void)name;
    (void)props;
    g_pw_events = events;
    g_pw_data = data;
    atomic_fetch_add(&g_pw_streams, 1);
    return &g_pw_stream;
}
static int fake_pw_connect(void* stream, uint32_t dir, uint32_t target, uint32_t flags, const void** params, uint32_t n_params) {
    (void)stream;
    (void)dir;
    (void)target;
    (void)flags;
    (void)params;
    (void)n_params;
    return atomic_load(&g_pw_connect_rc);
}
/* libpipewire also reports the unconnected state when the client destroys its stream. */
static void fake_pw_stream_destroy(void* stream) {
    (void)stream;
    g_pw_events->state_changed(g_pw_data, 2, 0, NULL);
    atomic_fetch_sub(&g_pw_streams, 1);
}
static PhxPwBuffer* fake_pw_dequeue(void* stream) { (void)stream; return NULL; }
static int          fake_pw_queue(void* stream, PhxPwBuffer* buf) { (void)stream; (void)buf; return 0; }

/* ==================== Scripted Loader ==================== */

typedef struct {
    const char* name;
    void (*fn)(void);
} Symbol;
#define SYM(name, fn) { name, (void (*)(void))fn }

static const Symbol g_symbols[] = {
    SYM("snd_pcm_open", fake_pcm_open),
    SYM("snd_pcm_close", fake_pcm_close),
    SYM("snd_pcm_hw_params_malloc", fake_hw_malloc),
    SYM("snd_pcm_hw_params_free", fake_hw_free),
    SYM("snd_pcm_hw_params_any", fake_hw_any),
    SYM("snd_pcm_hw_params_set_access", fake_hw_access),
    SYM("snd_pcm_hw_params_set_format", fake_hw_int),
    SYM("snd_pcm_hw_params_set_channels", fake_hw_uint),
    SYM("snd_pcm_hw_params_set_rate_near", fake_hw_rate),
    SYM("snd_pcm_hw_params_set_period_size_near", fake_hw_period),
    SYM("snd_pcm_hw_params_set_buffer_size_near", fake_hw_buffer),
    SYM("snd_pcm_hw_params", fake_hw_params),
    SYM("snd_pcm_prepare", fake_prepare),
    SYM("snd_pcm_start", fake_start),
    SYM("snd_pcm_state", fake_state),
    SYM("snd_pcm_drop", fake_drop),
    SYM("snd_pcm_recover", fake_recover),
    SYM("snd_pcm_wait", fake_wait),
    SYM("snd_pcm_avail_update", fake_avail),
    SYM("snd_pcm_mmap_begin", fake_mmap_begin),
    SYM("snd_pcm_mmap_commit", fake_mmap_commit),
    SYM("snd_pcm_writei", fake_writei),
    SYM("pw_init", fake_pw_init),
    SYM("pw_thread_loop_new", fake_pw_loop_new),
    SYM("pw_thread_loop_destroy", fake_pw_loop_destroy),
    SYM("pw_thread_loop_get_loop", fake_pw_loop_get),
    SYM("pw_thread_loop_start", fake_pw_loop_start),
    SYM("pw_thread_loop_stop", fake_pw_loop_op),
    SYM("pw_thread_loop_lock", fake_pw_loop_op),
    SYM("pw_thread_loop_unlock", fake_pw_loop_op),
    SYM("pw_properties_new", fake_pw_properties),
    SYM("pw_stream_new_simple", fake_pw_stream_new),
    SYM("pw_stream_connect", fake_pw_connect),
    SYM("pw_stream_destroy", fake_pw_stream_destroy),
    SYM("pw_stream_dequeue_buffer", fake_pw_dequeue),
    SYM("pw_stream_queue_buffer", fake_pw_queue),
};

static void* fake_dlopen(const char* name, int flags) {
    (void)flags;
    if (strncmp(name, "libpipewire", 11u) == 0 && !atomic_load(&g_pw_available)) return NULL;
    return (void*)g_symbols;
}
static void* fake_dlsym(void* lib, const char* name) {
    (void)lib;
    for (size_t i = 0u; i < sizeof(g_symbols) / sizeof(g_symbols[0]); ++i) {
        if (strcmp(g_symbols[i].name, name) == 0) return (void*)g_symbols[i].fn;
    }
    return NULL;
}
static int fake_dlclose(void* lib) { (void)lib; return 0; }

/* ==================== Tests ==================== */

static PhxAudioStream* open_stream(uint32_t backend, int rw_only) {
    atomic_store(&g_failing_call, IO_NONE);
    atomic_store(&g_failures, 0);
    atomic_store(&g_recovers_ok, 1);
    atomic_store(&g_open_rc, 0);
    atomic_store(&g_granted_rate, 48000u);
    atomic_store(&g_rw_only, rw_only);
    atomic_store(&g_opens, 0u);
    atomic_store(&g_closes, 0u);
    atomic_store(&g_recovers, 0u);
    atomic_store(&g_starts, 0u);
    PhxAudioConfig cfg = { .backend_pref = backend, .quantum_frames = PERIOD, .app_name = "Recovery Test" };
    PhxAudioStream* s = NULL;
    assert(phx_audio_open(&cfg, audio_cb, NULL, &s) == PHX_AUDIO_OK);
    assert(phx_audio_start(s) == PHX_AUDIO_OK);
    return s;
}

static void fail_io(IoCall call, int rc, int count) {
    atomic_store(&g_io_rc, rc);
    atomic_store(&g_failures, count);
    atomic_store(&g_failing_call, (int)call);
}

static void unplug(IoCall call) {
    atomic_store(&g_open_rc, -ENODEV);
    fail_io(call, -ENODEV, -1);
}

static void plug_in(void) {
    atomic_store(&g_failing_call, IO_NONE);
    atomic_store(&g_open_rc, 0);
}

static void test_xrun_keeps_device(IoCall call) {
    PhxAudioStream* s = open_stream(PHX_AUDIO_BACKEND_ALSA, call == IO_WRITEI);
    wait_for_playback();
    fail_io(call, -EPIPE, 3);
    WAIT_FOR(atomic_load(&g_recovers) == 3u);
    wait_for_playback();
    assert(phx_audio_stream_is_lost(s) == 0u && phx_audio_stream_reconnect_count(s) == 0u);
    assert(atomic_load(&g_opens) == 1u && atomic_load(&g_closes) == 0u);
    /* The recovered PCM is only prepared. writei starts it again, a commit does not. */
    assert(call == IO_WRITEI || atomic_load(&g_starts) >= 2u);
    phx_audio_close(s);
}

static void test_unplugged_device_returns(IoCall call) {
    PhxAudioStream* s = open_stream(PHX_AUDIO_BACKEND_ALSA, call == IO_WRITEI);
    /* A start only happens on a new or recovered PCM. */
    if (call == IO_START) fail_io(IO_WAIT, -EPIPE, 1);
    wait_for_playback();
    unplug(call);
    if (call == IO_START) assert(phx_audio_stop(s) == PHX_AUDIO_OK && phx_audio_start(s) == PHX_AUDIO_OK);
    WAIT_FOR(phx_audio_stream_is_lost(s));

    uint32_t calls = atomic_load(&g_calls);
    uint32_t callbacks = atomic_load(&g_callbacks);
    sleep_ms(150);
    assert(atomic_load(&g_calls) - calls <= 8u);
    assert(atomic_load(&g_callbacks) == callbacks);
    assert(atomic_load(&g_closes) == 1u && phx_audio_stream_is_lost(s) == 1u);

    plug_in();
    WAIT_FOR(phx_audio_stream_reconnect_count(s) == 1u);
    wait_for_playback();
    assert(phx_audio_stream_is_lost(s) == 0u && atomic_load(&g_opens) == 2u);
    phx_audio_close(s);
    assert(atomic_load(&g_closes) == 2u);
}

/* recover() reports success every time, but no period ever gets through. */
static void test_useless_recovery_is_a_loss(IoCall call) {
    PhxAudioStream* s = open_stream(PHX_AUDIO_BACKEND_ALSA, call == IO_WRITEI);
    wait_for_playback();
    fail_io(call, -EPIPE, -1);
    WAIT_FOR(phx_audio_stream_is_lost(s));
    assert(atomic_load(&g_recovers) <= 8u);
    plug_in();
    WAIT_FOR(phx_audio_stream_reconnect_count(s) >= 1u);
    wait_for_playback();
    phx_audio_close(s);
}

static void test_stop_and_restart(int rw_only) {
    PhxAudioStream* s = open_stream(PHX_AUDIO_BACKEND_ALSA, rw_only);
    wait_for_playback();
    assert(phx_audio_stop(s) == PHX_AUDIO_OK && phx_audio_start(s) == PHX_AUDIO_OK);
    wait_for_playback();
    assert(phx_audio_stream_is_lost(s) == 0u && atomic_load(&g_recovers) == 0u);

    unplug(rw_only ? IO_WRITEI : IO_COMMIT);
    WAIT_FOR(phx_audio_stream_is_lost(s));
    sleep_ms(150);
    uint64_t t0 = phx_time_ns();
    assert(phx_audio_stop(s) == PHX_AUDIO_OK);
    assert(phx_time_ns() - t0 < 500000000u);

    assert(phx_audio_start(s) == PHX_AUDIO_OK && phx_audio_stream_is_lost(s) == 1u);
    plug_in();
    WAIT_FOR(phx_audio_stream_reconnect_count(s) == 1u);
    wait_for_playback();
    unplug(rw_only ? IO_WRITEI : IO_COMMIT);
    WAIT_FOR(phx_audio_stream_is_lost(s));
    phx_audio_close(s);
    assert(atomic_load(&g_opens) == atomic_load(&g_closes));
}

static void test_reopen_keeps_format(void) {
    PhxAudioStream* s = open_stream(PHX_AUDIO_BACKEND_ALSA, 0);
    wait_for_playback();
    atomic_store(&g_granted_rate, 44100u);
    assert(phx_audio_stream_reopen(s) == PHX_AUDIO_OK);
    WAIT_FOR(atomic_load(&g_closes) >= 2u);
    assert(phx_audio_stream_is_lost(s) == 1u);
    atomic_store(&g_granted_rate, 48000u);
    WAIT_FOR(phx_audio_stream_reconnect_count(s) == 1u);
    wait_for_playback();
    PhxAudioStats stats;
    assert(phx_audio_get_stats(s, &stats) == PHX_AUDIO_OK && stats.sample_rate == 48000u);
    assert(phx_audio_stop(s) == PHX_AUDIO_OK && phx_audio_stream_reopen(s) == PHX_AUDIO_ERR_STATE);
    phx_audio_close(s);
}

static void test_pipewire_server_restart(void) {
    atomic_store(&g_pw_available, 1);
    PhxAudioStream* s = open_stream(PHX_AUDIO_BACKEND_PIPEWIRE, 0);
    g_pw_events->state_changed(g_pw_data, 3, 2, NULL); /* Paused without a sink */
    assert(phx_audio_stream_is_lost(s) == 0u);
    atomic_store(&g_pw_connect_rc, -EHOSTDOWN);
    g_pw_events->state_changed(g_pw_data, 2, 0, "connection error");
    sleep_ms(250);
    assert(phx_audio_stream_is_lost(s) == 1u && atomic_load(&g_pw_loops) == 0 && atomic_load(&g_pw_streams) == 0);
    atomic_store(&g_pw_connect_rc, 0);
    WAIT_FOR(phx_audio_stream_reconnect_count(s) == 1u);
    assert(phx_audio_stream_is_lost(s) == 0u);
    phx_audio_close(s);
    assert(atomic_load(&g_pw_loops) == 0 && atomic_load(&g_pw_streams) == 0);

    /* The PipeWire stream destroyed on the way to ALSA must not mark the ALSA stream as lost. */
    atomic_store(&g_pw_connect_rc, -EHOSTDOWN);
    s = open_stream(PHX_AUDIO_BACKEND_AUTO, 0);
    PhxAudioStats stats;
    assert(phx_audio_get_stats(s, &stats) == PHX_AUDIO_OK && stats.backend_id == PHX_AUDIO_BACKEND_ALSA);
    wait_for_playback();
    assert(phx_audio_stream_is_lost(s) == 0u && phx_audio_stream_reconnect_count(s) == 0u);
    phx_audio_close(s);
}

int main(void) {
    static const IoCall calls[] = { IO_WAIT, IO_AVAIL, IO_BEGIN, IO_COMMIT, IO_START, IO_WRITEI };
    for (size_t i = 0u; i < sizeof(calls) / sizeof(calls[0]); ++i) {
        if (calls[i] != IO_START) test_xrun_keeps_device(calls[i]);
        test_unplugged_device_returns(calls[i]);
    }
    test_useless_recovery_is_a_loss(IO_COMMIT);
    test_useless_recovery_is_a_loss(IO_WRITEI);
    test_stop_and_restart(0);
    test_stop_and_restart(1);
    test_reopen_keeps_format();
    test_pipewire_server_restart();
    printf("PASS audio recovery | ALSA MMAP and RW xruns, unplug at 6 call sites, bounded retries, restart, PipeWire reconnect\n");
    return 0;
}
