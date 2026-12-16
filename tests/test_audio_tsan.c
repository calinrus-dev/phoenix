/* ThreadSanitizer (TSan) stress test for Phoenix 64B Lock-Free SPSC Rings & Async Audio Streamer. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "../pal/phx_audio_io.h"
#include "../pal/phx_pal.h"

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t seq;
    uint32_t tag;
    float    v0;
    float    v1;
    uint64_t hash;
    uint64_t pad;
} TestCmd32;

typedef struct {
    PhxAudioSpscView ring;
    uint32_t         total_items;
    uint64_t         checksum;
} SpscThreadCtx;

static void* producer_fn(void* raw) {
    SpscThreadCtx* ctx = (SpscThreadCtx*)raw;
    uint32_t sent = 0u;
    uint64_t sum = 0u;
    TestCmd32 batch[16];
    while (sent < ctx->total_items) {
        uint32_t n = ctx->total_items - sent;
        if (n > 16u) n = 16u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t id = sent + i + 1u;
            batch[i].seq  = id;
            batch[i].tag  = id ^ 0xA5A55A5Au;
            batch[i].v0   = (float)id * 0.25f;
            batch[i].v1   = -(float)id * 0.125f;
            batch[i].hash = (uint64_t)id * 2654435761ull;
            batch[i].pad  = 0u;
        }
        uint32_t pushed = phx_audio_spsc_push(&ctx->ring, batch, n);
        for (uint32_t i = 0u; i < pushed; ++i) {
            sum += batch[i].hash;
        }
        sent += pushed;
    }
    ctx->checksum = sum;
    return NULL;
}

static void* consumer_fn(void* raw) {
    SpscThreadCtx* ctx = (SpscThreadCtx*)raw;
    uint32_t got = 0u;
    uint64_t sum = 0u;
    TestCmd32 batch[13];
    while (got < ctx->total_items) {
        uint32_t n = phx_audio_spsc_pop(&ctx->ring, batch, 13u);
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t expected_id = got + i + 1u;
            assert(batch[i].seq == expected_id);
            assert(batch[i].tag == (expected_id ^ 0xA5A55A5Au));
            assert(batch[i].hash == (uint64_t)expected_id * 2654435761ull);
            sum += batch[i].hash;
        }
        got += n;
    }
    ctx->checksum = sum;
    return NULL;
}

typedef struct {
    uint64_t calls;
} NullCbCtx;

static void test_null_cb(const float* in_pcm, float* out_pcm, uint32_t frames, void* raw) {
    (void)in_pcm;
    NullCbCtx* c = (NullCbCtx*)raw;
    c->calls += 1u;
    for (uint32_t i = 0u; i < frames * 2u; ++i) {
        out_pcm[i] = (i & 1u) ? -0.25f : 0.25f;
    }
}

int main(void) {
    /* 1. TSan SPSC Stress Test: 1,000,000 x 32-byte messages across producer + consumer threads */
    const uint32_t CAP = 1024u;
    size_t bytes = PHX_AUDIO_SPSC_HDR_BYTES + (size_t)CAP * sizeof(TestCmd32);
    void* mem = phx_alloc_zeroed((uint64_t)bytes, 64u);
    assert(mem != NULL);

    SpscThreadCtx pctx, cctx;
    memset(&pctx, 0, sizeof(pctx));
    memset(&cctx, 0, sizeof(cctx));
    assert(phx_audio_spsc_init(mem, CAP, (uint32_t)sizeof(TestCmd32), &pctx.ring) == PHX_AUDIO_OK);
    cctx.ring = pctx.ring;
    pctx.total_items = 1000000u;
    cctx.total_items = 1000000u;

    pthread_t tp, tc;
    assert(pthread_create(&tp, NULL, producer_fn, &pctx) == 0);
    assert(pthread_create(&tc, NULL, consumer_fn, &cctx) == 0);
    pthread_join(tp, NULL);
    pthread_join(tc, NULL);
    assert(pctx.checksum == cctx.checksum);
    assert(phx_audio_spsc_avail(&pctx.ring) == 0u);
    phx_free_aligned(mem);

    /* 2. Null Backend Deterministic Callback + FTZ/DAZ + Stats verification */
    PhxAudioConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backend_pref = PHX_AUDIO_BACKEND_NULL;
    cfg.sample_rate = 48000u;
    cfg.channels = 2u;
    cfg.quantum_frames = 128u;
    NullCbCtx nctx = { 0u };
    PhxAudioStream* st = NULL;
    assert(phx_audio_open(&cfg, test_null_cb, &nctx, &st) == PHX_AUDIO_OK);
    assert(phx_audio_start(st) == PHX_AUDIO_OK);
    float out[256];
    for (int i = 0; i < 16; ++i) {
        assert(phx_audio_null_render(st, NULL, out, 128u) == PHX_AUDIO_OK);
        assert(out[0] == 0.25f && out[1] == -0.25f);
    }
    PhxAudioStats stats;
    assert(phx_audio_get_stats(st, &stats) == PHX_AUDIO_OK);
    assert(stats.callbacks_total == 16u && stats.frames_total == 2048u);
    assert(stats.ftz_daz_active == 1u);
    phx_audio_close(st);

    /* 3. Cross-platform device probe (PipeWire/ALSA on Linux, CoreAudio on macOS, AAudio on Android, Null fallback) */
    PhxAudioDeviceList dlist;
    assert(phx_audio_probe_devices(&dlist) == PHX_AUDIO_OK);
    assert(dlist.device_count >= 1u);

    printf("PASS test_audio_tsan | 1M lock-free SPSC msgs (TSan clean) + null backend FTZ/DAZ + %u audio devices\n", dlist.device_count);
    return 0;
}
