#define _POSIX_C_SOURCE 200809L

#include "../pal/phx_audio_io.h"
#include "../pal/phx_pal.h"
#include "../pal/phx_vk_fdtd.h"

#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint32_t* counts;
    uint32_t  n;
    atomic_uint_fast64_t checksum;
} PoolTestCtx;

static void pool_inc_job(uint32_t start, uint32_t end, uint32_t worker_id, void* raw_ctx) {
    (void)worker_id;
    PoolTestCtx* ctx = (PoolTestCtx*)raw_ctx;
    uint64_t local_sum = 0u;
    for (uint32_t i = start; i < end; ++i) {
        ctx->counts[i] += 1u;
        local_sum += (uint64_t)(i + 1u);
    }
    atomic_fetch_add_explicit(&ctx->checksum, local_sum, memory_order_relaxed);
}

typedef struct {
    atomic_uint_fast32_t counts[64];
} RecursivePoolTestCtx;

static void pool_inc_atomic_job(uint32_t start, uint32_t end, uint32_t worker_id, void* raw_ctx) {
    (void)worker_id;
    RecursivePoolTestCtx* ctx = (RecursivePoolTestCtx*)raw_ctx;
    for (uint32_t i = start; i < end; ++i) {
        atomic_fetch_add_explicit(&ctx->counts[i], 1u, memory_order_relaxed);
    }
}

static void pool_recursive_job(uint32_t start, uint32_t end, uint32_t worker_id, void* raw_ctx) {
    (void)worker_id;
    RecursivePoolTestCtx* inner = (RecursivePoolTestCtx*)raw_ctx;
    /* Dispatch inside a worker must run inline without deadlocking. */
    phx_pool_dispatch(pool_inc_atomic_job, inner, end - start, 1u, 4u);
}

static void test_pool_and_recursion(void) {
    assert(phx_pool_init(0u) == PHX_PAL_OK);
    const uint32_t N = 4096u;
    uint32_t* counts = (uint32_t*)phx_alloc_zeroed((uint64_t)N * sizeof(uint32_t), 64u);
    assert(counts != NULL);
    assert(((uintptr_t)counts & 63u) == 0u);

    PoolTestCtx ctx = { .counts = counts, .n = N };
    atomic_init(&ctx.checksum, 0u);

    /* Multi-thread dynamic strip dispatch across 8 iterations. */
    for (uint32_t iter = 0u; iter < 8u; ++iter) {
        phx_pool_dispatch(pool_inc_job, &ctx, N, 16u, 0u);
    }
    uint64_t expected_one = ((uint64_t)N * (uint64_t)(N + 1u)) / 2u;
    assert(atomic_load(&ctx.checksum) == expected_one * 8u);
    for (uint32_t i = 0u; i < N; ++i) {
        assert(counts[i] == 8u);
    }

    /* Single-thread inline mode. */
    phx_pool_dispatch(pool_inc_job, &ctx, N, 32u, 1u);
    assert(counts[0] == 9u && counts[N - 1u] == 9u);

    /* Recursive dispatch safety check (multiple workers concurrently invoke inline nested dispatch). */
    RecursivePoolTestCtx inner_ctx;
    for (uint32_t i = 0u; i < 64u; ++i) {
        atomic_init(&inner_ctx.counts[i], 0u);
    }
    phx_pool_dispatch(pool_recursive_job, &inner_ctx, 16u, 4u, 4u);
    assert(atomic_load(&inner_ctx.counts[0]) == 4u && atomic_load(&inner_ctx.counts[3]) == 4u);

    phx_free_aligned(counts);
    phx_pool_shutdown();
}

static void test_cow_buffer_and_dlpack(void) {
    void* buf = phx_buf_alloc(4096u, 64u, 1u);
    assert(buf != NULL);
    assert(phx_buf_refcount(buf) == 1);
    assert(((uintptr_t)phx_buf_data(buf) & 63u) == 0u);
    assert(phx_buf_size(buf) == 4096u);

    phx_buf_data(buf)[128] = 42u;

    int64_t shape[2] = { 16, 32 };
    int64_t strides[2] = { 64, 1 };
    PhxDLManagedTensorVersioned* mt = phx_dlpack_export_plane(
        buf, 128u, PHX_KDL_CPU, 0, PHX_DLPACK_UINT, 8u, 2, shape, strides, 0u
    );
    assert(mt != NULL);
    assert(mt->version.major == 1u && mt->version.minor == 0u);
    assert(phx_buf_refcount(buf) == 2);
    assert(((uint8_t*)mt->dl_tensor.data)[mt->dl_tensor.byte_offset] == 42u);

    /* Release original handle; DLPack view keeps backing memory alive until deleter runs. */
    phx_buf_release(buf);
    assert(phx_buf_refcount(mt->manager_ctx) == 1);
    assert(((uint8_t*)mt->dl_tensor.data)[mt->dl_tensor.byte_offset] == 42u);

    phx_dlpack_consume_and_release(mt);
}

static void test_file_io_and_empty_guard(void) {
    char tmp_empty[] = "/tmp/phx_pal_empty_XXXXXX";
    int fd0 = mkstemp(tmp_empty);
    assert(fd0 >= 0);
    close(fd0);

    uint8_t* data = NULL;
    uint64_t sz = 999u;
    uint32_t is_mmap = 1u;
    assert(phx_file_read_open(tmp_empty, &data, &sz, &is_mmap) == PHX_PAL_OK);
    assert(data == NULL && sz == 0u && is_mmap == 0u);
    phx_file_read_close(data, sz, is_mmap);
    unlink(tmp_empty);

    char tmp_data[] = "/tmp/phx_pal_data_XXXXXX";
    int fd1 = mkstemp(tmp_data);
    assert(fd1 >= 0);
    close(fd1);

    void* writer = phx_writer_open(tmp_data);
    assert(writer != NULL);
    uint8_t chunk[256];
    for (uint32_t i = 0u; i < 256u; ++i) {
        chunk[i] = (uint8_t)(i ^ 0x5Au);
    }
    for (uint32_t k = 0u; k < 64u; ++k) {
        assert(phx_writer_write(writer, chunk, 256u) == PHX_PAL_OK);
    }
    assert(phx_writer_close(writer) == PHX_PAL_OK);

    assert(phx_file_read_open(tmp_data, &data, &sz, &is_mmap) == PHX_PAL_OK);
    assert(sz == 256u * 64u && is_mmap == 1u && data != NULL);
    assert(data[0] == 0x5Au && data[255] == (uint8_t)(255u ^ 0x5Au));
    phx_file_read_close(data, sz, is_mmap);
    unlink(tmp_data);
}

typedef struct {
    void*    queue;
    uint32_t count;
} QueueProdCtx;

static void queue_producer_fn(void* raw) {
    QueueProdCtx* ctx = (QueueProdCtx*)raw;
    for (uint32_t i = 1u; i <= ctx->count; ++i) {
        assert(phx_queue_push(ctx->queue, (void*)(uintptr_t)i) == PHX_PAL_OK);
    }
    phx_queue_close(ctx->queue);
}

static void test_async_stage_queue_and_thread(void) {
    void* q = phx_queue_create(4u);
    assert(q != NULL);
    QueueProdCtx pctx = { q, 200u };
    void* thr = phx_thread_spawn(queue_producer_fn, &pctx);
    assert(thr != NULL);

    uint64_t sum = 0u;
    uint32_t popped = 0u;
    void* item = NULL;
    while (phx_queue_pop(q, &item) == 1) {
        sum += (uint64_t)(uintptr_t)item;
        popped += 1u;
    }
    phx_thread_join(thr);
    phx_queue_destroy(q);
    assert(popped == 200u);
    assert(sum == (uint64_t)200u * 201u / 2u);
}

static void test_stream_reader_and_signal(void) {
    phx_signal_reset();
    assert(phx_signal_stop_requested() == 0);
    int fds[2];
    assert(pipe(fds) == 0);
    const char payload[13] = "PHOENIXPIPE!";
    assert(write(fds[1], payload, 5) == 5);
    assert(write(fds[1], payload + 5, 7) == 7);
    close(fds[1]);
    uint8_t buf[16];
    int64_t got = phx_stream_read_exact((int32_t)fds[0], buf, 12);
    assert(got == 12);
    assert(memcmp(buf, payload, 12) == 0);
    assert(phx_stream_read_exact((int32_t)fds[0], buf, 4) == 0); /* clean EOF */
    phx_stream_close_read((int32_t)fds[0]);
}

static void pal_audio_null_cb(const float* in_pcm, float* out_pcm, uint32_t frames, void* ctx) {
    (void)in_pcm;
    uint32_t* cnt = (uint32_t*)ctx;
    *cnt += frames;
    for (uint32_t i = 0u; i < frames * 2u; ++i) {
        out_pcm[i] = 0.5f;
    }
}

static void test_audio_pal_and_streamer(void) {
    PhxAudioDeviceList list;
    assert(phx_audio_probe_devices(&list) == PHX_AUDIO_OK);
    assert(list.device_count >= 1u);

    /* Null/offline deterministic stream */
    PhxAudioConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backend_pref = PHX_AUDIO_BACKEND_NULL;
    cfg.sample_rate = 48000u;
    cfg.channels = 2u;
    cfg.quantum_frames = 128u;
    uint32_t rendered = 0u;
    PhxAudioStream* st = NULL;
    assert(phx_audio_open(&cfg, pal_audio_null_cb, &rendered, &st) == PHX_AUDIO_OK);
    assert(phx_audio_start(st) == PHX_AUDIO_OK);
    float out[256];
    assert(phx_audio_null_render(st, NULL, out, 128u) == PHX_AUDIO_OK);
    assert(rendered == 128u && out[0] == 0.5f && out[255] == 0.5f);
    PhxAudioStats stats;
    assert(phx_audio_get_stats(st, &stats) == PHX_AUDIO_OK);
    assert(stats.callbacks_total == 1u && stats.frames_total == 128u && stats.ftz_daz_active == 1u);
    assert(phx_audio_stop(st) == PHX_AUDIO_OK);
    phx_audio_close(st);

    /* Async lock-free WAV file streamer -> 64B SPSC ring */
    char tmp_wav[] = "/tmp/phx_stream_wav_XXXXXX";
    int fd = mkstemp(tmp_wav);
    assert(fd >= 0);
    const uint32_t nf = 256u;
    const uint32_t data_bytes = nf * 2u * 4u;
    uint8_t hdr[44];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, "RIFF", 4u);
    uint32_t riff_sz = 36u + data_bytes;
    memcpy(hdr + 4, &riff_sz, 4u);
    memcpy(hdr + 8, "WAVEfmt ", 8u);
    uint32_t fmt_sz = 16u; uint16_t fmt_f32 = 3u; uint16_t ch = 2u; uint32_t sr = 48000u;
    uint32_t br = sr * 8u; uint16_t ba = 8u; uint16_t bps = 32u;
    memcpy(hdr + 16, &fmt_sz, 4u); memcpy(hdr + 20, &fmt_f32, 2u); memcpy(hdr + 22, &ch, 2u);
    memcpy(hdr + 24, &sr, 4u); memcpy(hdr + 28, &br, 4u); memcpy(hdr + 32, &ba, 2u); memcpy(hdr + 34, &bps, 2u);
    memcpy(hdr + 36, "data", 4u); memcpy(hdr + 40, &data_bytes, 4u);
    assert(write(fd, hdr, 44u) == 44);
    float pcm[512];
    for (uint32_t i = 0u; i < 512u; ++i) pcm[i] = (float)i * 0.001f;
    assert(write(fd, pcm, sizeof(pcm)) == (ssize_t)sizeof(pcm));
    close(fd);

    void* ring_mem = phx_alloc_zeroed(PHX_AUDIO_SPSC_HDR_BYTES + 1024u * 8u, 64u);
    assert(ring_mem != NULL);
    PhxAudioSpscView ring;
    assert(phx_audio_spsc_init(ring_mem, 1024u, 8u, &ring) == PHX_AUDIO_OK);
    PhxAudioStreamerConfig scfg = { tmp_wav, &ring, 0u, 0u };
    PhxAudioStreamer* streamer = NULL;
    assert(phx_audio_streamer_open(&scfg, &streamer) == PHX_AUDIO_OK);

    float popped[512];
    uint32_t got = 0u;
    for (int tries = 0; tries < 500 && got < nf; ++tries) {
        got += phx_audio_spsc_pop(&ring, popped + got * 2u, nf - got);
        if (got < nf) {
            struct timespec ts = { 0, 1000000L };
            nanosleep(&ts, NULL);
        }
    }
    assert(got == nf);
    assert(popped[0] == 0.0f && popped[511] > 0.51f);
    PhxAudioStreamerInfo sinfo;
    assert(phx_audio_streamer_info(streamer, &sinfo) == PHX_AUDIO_OK);
    assert(sinfo.sample_rate == 48000u && sinfo.channels == 2u && sinfo.is_error == 0u);
    phx_audio_streamer_close(streamer);
    phx_free_aligned(ring_mem);
    unlink(tmp_wav);

    /* Vulkan Compute SPIR-V 2D/3D FDTD CFL validation gate (live GPU 2D/3D bake tested in test_cli.py) */
    PhxFdtdBakeDesc bad2 = { 24u, 24u, 1u, 48000u, 64u, 4u, 8u, 12u, 0u, 16u, 12u, 0u, 0.001f, 343.0f, 1u, 0u };
    PhxFdtdBakeDesc bad3 = { 24u, 24u, 16u, 48000u, 64u, 4u, 8u, 12u, 8u, 16u, 12u, 8u, 0.011f, 343.0f, 1u, 0u };
    float ir64[64];
    assert(phx_vk_fdtd_bake(&bad2, NULL, NULL, ir64) == -2); /* 2D CFL violation rejected */
    assert(phx_vk_fdtd_bake(&bad3, NULL, NULL, ir64) == -2); /* 3D CFL violation rejected */
}

int main(void) {
    test_pool_and_recursion();
    test_cow_buffer_and_dlpack();
    test_file_io_and_empty_guard();
    test_async_stage_queue_and_thread();
    test_stream_reader_and_signal();
    test_audio_pal_and_streamer();
    printf("PASS pal_test | pool, async stage queue, CoW buffer, DLPack v1.0, mmap/stream/buffered writer, audio PAL+SPSC+streamer\n");
    return 0;
}
