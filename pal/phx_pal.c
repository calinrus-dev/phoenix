#define _POSIX_C_SOURCE 200809L

#include "phx_pal.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define PHX_MAX_POOL_THREADS 64u
#define PHX_WRITE_CHUNK_BYTES (4u * 1024u * 1024u)

/* ---------- Aligned Allocation ---------- */

static uint64_t phx_sanitize_align(uint64_t alignment) {
    uint64_t a = alignment < 64u ? 64u : alignment;
    /* Round up to next power of two if needed. */
    if ((a & (a - 1u)) != 0u) {
        uint64_t p = 64u;
        while (p < a && p < (1ULL << 20)) {
            p <<= 1u;
        }
        a = p;
    }
    return a;
}

void* phx_alloc_aligned(uint64_t byte_size, uint64_t alignment) {
    uint64_t size = byte_size == 0u ? 1u : byte_size;
    uint64_t align = phx_sanitize_align(alignment);
    void* ptr = NULL;
    if (posix_memalign(&ptr, (size_t)align, (size_t)size) != 0) {
        return NULL;
    }
    return ptr;
}

void* phx_alloc_zeroed(uint64_t byte_size, uint64_t alignment) {
    uint64_t size = byte_size == 0u ? 1u : byte_size;
    void* ptr = phx_alloc_aligned(size, alignment);
    if (ptr != NULL) {
        memset(ptr, 0, (size_t)size);
    }
    return ptr;
}

void phx_free_aligned(void* ptr) {
    free(ptr);
}

/* ---------- Clock & System Telemetry ---------- */

uint64_t phx_time_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint32_t phx_cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) {
        return 1u;
    }
    if (n > (long)PHX_MAX_POOL_THREADS) {
        return PHX_MAX_POOL_THREADS;
    }
    return (uint32_t)n;
}

uint64_t phx_peak_rss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0u;
    }
    return ru.ru_maxrss > 0 ? (uint64_t)ru.ru_maxrss : 0u;
}

void phx_write_stderr(const uint8_t* data, uint64_t len) {
    if (data == NULL || len == 0u) {
        return;
    }
    uint64_t off = 0u;
    while (off < len) {
        ssize_t w = write(STDERR_FILENO, data + off, (size_t)(len - off));
        if (w > 0) {
            off += (uint64_t)w;
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
}

void phx_exit(int32_t code) {
    phx_pool_shutdown();
    exit((int)code);
}

/* ---------- Persistent Hybrid-Core Atomic Strip Pool ---------- */

typedef struct {
    pthread_mutex_t  mu;
    pthread_cond_t   work_cv;
    pthread_cond_t   done_cv;
    pthread_mutex_t  dispatch_mu;

    pthread_t        workers[PHX_MAX_POOL_THREADS];
    uint32_t         worker_ids[PHX_MAX_POOL_THREADS];
    uint32_t         num_bg_workers;
    uint32_t         initialized;
    uint32_t         shutting_down;

    /* Active batch state protected by generation + atomics. */
    uint64_t         generation;
    PhxStripJobFn    job_fn;
    void*            job_ctx;
    uint32_t         item_count;
    uint32_t         grain_size;
    uint32_t         active_bg_count;
    atomic_uint_fast32_t next_item;
    atomic_uint_fast32_t remaining_bg;
} PhxStripPool;

static PhxStripPool g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
    .num_bg_workers = 0u,
    .initialized = 0u,
    .shutting_down = 0u,
    .generation = 0u,
    .job_fn = NULL,
    .job_ctx = NULL,
    .item_count = 0u,
    .grain_size = 1u,
    .active_bg_count = 0u
};

static _Thread_local uint32_t tls_in_worker = 0u;

static void phx_pool_execute_strips(uint32_t worker_id) {
    PhxStripJobFn fn = g_pool.job_fn;
    void* ctx = g_pool.job_ctx;
    uint32_t total = g_pool.item_count;
    uint32_t grain = g_pool.grain_size;
    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(
            &g_pool.next_item, grain, memory_order_relaxed
        );
        if (start >= total) {
            break;
        }
        uint32_t end = start + grain;
        if (end > total || end < start) {
            end = total;
        }
        fn(start, end, worker_id, ctx);
    }
}

static void* phx_worker_main(void* arg) {
    uint32_t wid = *(const uint32_t*)arg;
    uint64_t seen_gen = 0u;
    tls_in_worker = 1u;

    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.shutting_down && g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.work_cv, &g_pool.mu);
        }
        if (g_pool.shutting_down) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_gen = g_pool.generation;
        uint32_t active = g_pool.active_bg_count;
        pthread_mutex_unlock(&g_pool.mu);

        if (wid <= active) {
            phx_pool_execute_strips(wid);
            uint32_t prev = atomic_fetch_sub_explicit(
                &g_pool.remaining_bg, 1u, memory_order_acq_rel
            );
            if (prev == 1u) {
                pthread_mutex_lock(&g_pool.mu);
                pthread_cond_signal(&g_pool.done_cv);
                pthread_mutex_unlock(&g_pool.mu);
            }
        }
    }

    tls_in_worker = 0u;
    return NULL;
}

int32_t phx_pool_init(uint32_t max_threads) {
    pthread_mutex_lock(&g_pool.dispatch_mu);
    if (g_pool.initialized) {
        pthread_mutex_unlock(&g_pool.dispatch_mu);
        return PHX_PAL_OK;
    }

    uint32_t hw = phx_cpu_count();
    uint32_t target = (max_threads == 0u || max_threads > hw) ? hw : max_threads;
    if (target < 1u) {
        target = 1u;
    }
    if (target > PHX_MAX_POOL_THREADS) {
        target = PHX_MAX_POOL_THREADS;
    }

    g_pool.shutting_down = 0u;
    g_pool.generation = 0u;
    g_pool.num_bg_workers = 0u;

    uint32_t bg_needed = target - 1u;
    for (uint32_t i = 0u; i < bg_needed; ++i) {
        g_pool.worker_ids[i] = i + 1u;
        int rc = pthread_create(
            &g_pool.workers[i], NULL, phx_worker_main, &g_pool.worker_ids[i]
        );
        if (rc != 0) {
            pthread_mutex_lock(&g_pool.mu);
            g_pool.shutting_down = 1u;
            pthread_cond_broadcast(&g_pool.work_cv);
            pthread_mutex_unlock(&g_pool.mu);
            for (uint32_t j = 0u; j < i; ++j) {
                pthread_join(g_pool.workers[j], NULL);
            }
            g_pool.shutting_down = 0u;
            pthread_mutex_unlock(&g_pool.dispatch_mu);
            return PHX_PAL_ERR_THREAD;
        }
        g_pool.num_bg_workers = i + 1u;
    }

    g_pool.initialized = 1u;
    pthread_mutex_unlock(&g_pool.dispatch_mu);
    return PHX_PAL_OK;
}

uint32_t phx_pool_thread_count(void) {
    if (!g_pool.initialized) {
        return phx_cpu_count();
    }
    return g_pool.num_bg_workers + 1u;
}

void phx_pool_dispatch(
    PhxStripJobFn fn,
    void* ctx,
    uint32_t item_count,
    uint32_t grain_size,
    uint32_t requested_threads
) {
    if (fn == NULL || item_count == 0u) {
        return;
    }
    uint32_t grain = grain_size == 0u ? 1u : grain_size;

    if (requested_threads == 1u || item_count <= grain || tls_in_worker != 0u) {
        fn(0u, item_count, 0u, ctx);
        return;
    }

    if (!g_pool.initialized) {
        if (phx_pool_init(0u) != PHX_PAL_OK) {
            fn(0u, item_count, 0u, ctx);
            return;
        }
    }

    pthread_mutex_lock(&g_pool.dispatch_mu);

    uint32_t max_total = g_pool.num_bg_workers + 1u;
    uint32_t target_threads = (requested_threads == 0u || requested_threads > max_total)
        ? max_total
        : requested_threads;

    uint32_t max_useful = (item_count + grain - 1u) / grain;
    if (target_threads > max_useful) {
        target_threads = max_useful;
    }

    if (target_threads <= 1u || g_pool.num_bg_workers == 0u) {
        pthread_mutex_unlock(&g_pool.dispatch_mu);
        fn(0u, item_count, 0u, ctx);
        return;
    }

    uint32_t active_bg = target_threads - 1u;

    pthread_mutex_lock(&g_pool.mu);
    g_pool.job_fn = fn;
    g_pool.job_ctx = ctx;
    g_pool.item_count = item_count;
    g_pool.grain_size = grain;
    g_pool.active_bg_count = active_bg;
    atomic_store_explicit(&g_pool.next_item, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_pool.remaining_bg, active_bg, memory_order_release);
    g_pool.generation += 1u;
    pthread_cond_broadcast(&g_pool.work_cv);
    pthread_mutex_unlock(&g_pool.mu);

    /* Calling thread acts as worker 0 to prevent core oversubscription. */
    tls_in_worker = 1u;
    phx_pool_execute_strips(0u);
    tls_in_worker = 0u;

    if (atomic_load_explicit(&g_pool.remaining_bg, memory_order_acquire) != 0u) {
        pthread_mutex_lock(&g_pool.mu);
        while (atomic_load_explicit(&g_pool.remaining_bg, memory_order_acquire) != 0u) {
            pthread_cond_wait(&g_pool.done_cv, &g_pool.mu);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }

    pthread_mutex_unlock(&g_pool.dispatch_mu);
}

void phx_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool.dispatch_mu);
    if (!g_pool.initialized) {
        pthread_mutex_unlock(&g_pool.dispatch_mu);
        return;
    }

    pthread_mutex_lock(&g_pool.mu);
    g_pool.shutting_down = 1u;
    pthread_cond_broadcast(&g_pool.work_cv);
    pthread_mutex_unlock(&g_pool.mu);

    for (uint32_t i = 0u; i < g_pool.num_bg_workers; ++i) {
        pthread_join(g_pool.workers[i], NULL);
    }
    g_pool.num_bg_workers = 0u;
    g_pool.initialized = 0u;
    g_pool.shutting_down = 0u;
    pthread_mutex_unlock(&g_pool.dispatch_mu);
}

/* ---------- Dedicated Async Stage Thread & Bounded Ring Queue ---------- */

typedef struct {
    pthread_t   tid;
    PhxThreadFn fn;
    void*       ctx;
} PhxStageThread;

static void* phx_stage_thread_entry(void* arg) {
    PhxStageThread* st = (PhxStageThread*)arg;
    st->fn(st->ctx);
    return NULL;
}

void* phx_thread_spawn(PhxThreadFn fn, void* ctx) {
    if (!fn) return NULL;
    PhxStageThread* st = (PhxStageThread*)calloc(1, sizeof(PhxStageThread));
    if (!st) return NULL;
    st->fn = fn;
    st->ctx = ctx;
    if (pthread_create(&st->tid, NULL, phx_stage_thread_entry, st) != 0) {
        free(st);
        return NULL;
    }
    return (void*)st;
}

void phx_thread_join(void* thread_handle) {
    if (!thread_handle) return;
    PhxStageThread* st = (PhxStageThread*)thread_handle;
    pthread_join(st->tid, NULL);
    free(st);
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  not_empty;
    pthread_cond_t  not_full;
    void**          slots;
    uint32_t        cap;
    uint32_t        head;
    uint32_t        tail;
    uint32_t        count;
    int32_t         closed;
} PhxRingQueue;

void* phx_queue_create(uint32_t capacity) {
    uint32_t cap = capacity > 0u ? capacity : 8u;
    PhxRingQueue* q = (PhxRingQueue*)calloc(1, sizeof(PhxRingQueue));
    if (!q) return NULL;
    q->slots = (void**)calloc(cap, sizeof(void*));
    if (!q->slots) {
        free(q);
        return NULL;
    }
    q->cap = cap;
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->not_empty, NULL);
    pthread_cond_init(&q->not_full, NULL);
    return (void*)q;
}

int32_t phx_queue_push(void* queue, void* item) {
    if (!queue) return PHX_PAL_ERR_INVALID;
    PhxRingQueue* q = (PhxRingQueue*)queue;
    pthread_mutex_lock(&q->mu);
    while (q->count == q->cap && !q->closed) {
        pthread_cond_wait(&q->not_full, &q->mu);
    }
    if (q->closed) {
        pthread_mutex_unlock(&q->mu);
        return PHX_PAL_ERR_IO;
    }
    q->slots[q->tail] = item;
    q->tail = (q->tail + 1u) % q->cap;
    q->count += 1u;
    pthread_cond_signal(&q->not_empty);
    pthread_mutex_unlock(&q->mu);
    return PHX_PAL_OK;
}

int32_t phx_queue_pop(void* queue, void** out_item) {
    if (!queue || !out_item) return PHX_PAL_ERR_INVALID;
    PhxRingQueue* q = (PhxRingQueue*)queue;
    pthread_mutex_lock(&q->mu);
    while (q->count == 0u && !q->closed) {
        pthread_cond_wait(&q->not_empty, &q->mu);
    }
    if (q->count == 0u && q->closed) {
        *out_item = NULL;
        pthread_mutex_unlock(&q->mu);
        return 0; /* Drained & closed */
    }
    *out_item = q->slots[q->head];
    q->head = (q->head + 1u) % q->cap;
    q->count -= 1u;
    pthread_cond_signal(&q->not_full);
    pthread_mutex_unlock(&q->mu);
    return 1; /* Item popped */
}

void phx_queue_close(void* queue) {
    if (!queue) return;
    PhxRingQueue* q = (PhxRingQueue*)queue;
    pthread_mutex_lock(&q->mu);
    q->closed = 1;
    pthread_cond_broadcast(&q->not_empty);
    pthread_cond_broadcast(&q->not_full);
    pthread_mutex_unlock(&q->mu);
}

void phx_queue_destroy(void* queue) {
    if (!queue) return;
    PhxRingQueue* q = (PhxRingQueue*)queue;
    pthread_cond_destroy(&q->not_empty);
    pthread_cond_destroy(&q->not_full);
    pthread_mutex_destroy(&q->mu);
    free(q->slots);
    free(q);
}

/* ---------- Atomic Refcounted 64B-Aligned CoW Buffer ---------- */

typedef struct {
    atomic_int_fast64_t refcount;
    uint64_t            size;
    uint64_t            alignment;
    uint8_t*            data;
} PhxBufferBlock;

void* phx_buf_alloc(uint64_t byte_size, uint64_t alignment, uint32_t zero_init) {
    PhxBufferBlock* blk = (PhxBufferBlock*)malloc(sizeof(PhxBufferBlock));
    if (blk == NULL) {
        return NULL;
    }
    uint64_t align = phx_sanitize_align(alignment);
    uint8_t* mem = zero_init
        ? (uint8_t*)phx_alloc_zeroed(byte_size, align)
        : (uint8_t*)phx_alloc_aligned(byte_size, align);
    if (mem == NULL) {
        free(blk);
        return NULL;
    }
    atomic_init(&blk->refcount, 1);
    blk->size = byte_size;
    blk->alignment = align;
    blk->data = mem;
    return blk;
}

void phx_buf_retain(void* handle) {
    if (handle == NULL) {
        return;
    }
    PhxBufferBlock* blk = (PhxBufferBlock*)handle;
    atomic_fetch_add_explicit(&blk->refcount, 1, memory_order_relaxed);
}

void phx_buf_release(void* handle) {
    if (handle == NULL) {
        return;
    }
    PhxBufferBlock* blk = (PhxBufferBlock*)handle;
    int64_t prev = atomic_fetch_sub_explicit(&blk->refcount, 1, memory_order_acq_rel);
    if (prev == 1) {
        phx_free_aligned(blk->data);
        free(blk);
    }
}

int64_t phx_buf_refcount(void* handle) {
    if (handle == NULL) {
        return 0;
    }
    PhxBufferBlock* blk = (PhxBufferBlock*)handle;
    return atomic_load_explicit(&blk->refcount, memory_order_acquire);
}

uint8_t* phx_buf_data(void* handle) {
    if (handle == NULL) {
        return NULL;
    }
    return ((PhxBufferBlock*)handle)->data;
}

uint64_t phx_buf_size(void* handle) {
    if (handle == NULL) {
        return 0u;
    }
    return ((PhxBufferBlock*)handle)->size;
}

/* ---------- Safe Zero-Copy mmap / Pipe File Reader ---------- */

static int32_t phx_read_stream_to_buf(int fd, uint8_t** out_data, uint64_t* out_size) {
    size_t cap = 65536u;
    size_t len = 0u;
    uint8_t* buf = (uint8_t*)malloc(cap);
    if (buf == NULL) {
        return PHX_PAL_ERR_ALLOC;
    }

    for (;;) {
        if (len == cap) {
            size_t next_cap = cap * 2u;
            if (next_cap < cap) {
                free(buf);
                return PHX_PAL_ERR_ALLOC;
            }
            uint8_t* grown = (uint8_t*)realloc(buf, next_cap);
            if (grown == NULL) {
                free(buf);
                return PHX_PAL_ERR_ALLOC;
            }
            buf = grown;
            cap = next_cap;
        }
        ssize_t n = read(fd, buf + len, cap - len);
        if (n > 0) {
            len += (size_t)n;
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            free(buf);
            return PHX_PAL_ERR_IO;
        }
    }

    *out_data = buf;
    *out_size = (uint64_t)len;
    return PHX_PAL_OK;
}

int32_t phx_file_read_open(
    const char* path,
    uint8_t** out_data,
    uint64_t* out_size,
    uint32_t* out_is_mmap
) {
    if (path == NULL || out_data == NULL || out_size == NULL || out_is_mmap == NULL) {
        return PHX_PAL_ERR_INVALID;
    }
    *out_data = NULL;
    *out_size = 0u;
    *out_is_mmap = 0u;

    int is_stdin = (path[0] == '-' && path[1] == '\0');
    int fd = is_stdin ? STDIN_FILENO : open(path, O_RDONLY);
    if (fd < 0) {
        return PHX_PAL_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        if (st.st_size == 0) {
            if (!is_stdin) {
                close(fd);
            }
            return PHX_PAL_OK;
        }
        size_t sz = (size_t)st.st_size;
        void* mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped != MAP_FAILED) {
            (void)posix_madvise(mapped, sz, POSIX_MADV_SEQUENTIAL);
            if (!is_stdin) {
                close(fd);
            }
            *out_data = (uint8_t*)mapped;
            *out_size = (uint64_t)sz;
            *out_is_mmap = 1u;
            return PHX_PAL_OK;
        }
    }

    int32_t rc = phx_read_stream_to_buf(fd, out_data, out_size);
    if (!is_stdin) {
        close(fd);
    }
    return rc;
}

void phx_file_read_close(uint8_t* data, uint64_t size, uint32_t is_mmap) {
    if (data == NULL) {
        return;
    }
    if (is_mmap != 0u) {
        if (size > 0u) {
            munmap(data, (size_t)size);
        }
    } else {
        free(data);
    }
}

/* ---------- Chunked Reliable File Writer ---------- */

static int32_t phx_fd_write_all(int fd, const uint8_t* data, uint64_t len) {
    uint64_t off = 0u;
    while (off < len) {
        uint64_t rem = len - off;
        size_t chunk = rem > PHX_WRITE_CHUNK_BYTES ? PHX_WRITE_CHUNK_BYTES : (size_t)rem;
        ssize_t w = write(fd, data + off, chunk);
        if (w > 0) {
            off += (uint64_t)w;
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            return PHX_PAL_ERR_IO;
        }
    }
    return PHX_PAL_OK;
}

int32_t phx_file_write_all(const char* path, const uint8_t* data, uint64_t size) {
    if (path == NULL || (data == NULL && size > 0u)) {
        return PHX_PAL_ERR_INVALID;
    }
    int is_stdout = (path[0] == '-' && path[1] == '\0');
    int fd = is_stdout
        ? STDOUT_FILENO
        : open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return PHX_PAL_ERR_IO;
    }

    int32_t rc = phx_fd_write_all(fd, data, size);
    if (!is_stdout) {
        if (close(fd) != 0 && rc == PHX_PAL_OK) {
            rc = PHX_PAL_ERR_IO;
        }
    }
    return rc;
}

typedef struct {
    int      fd;
    int      is_stdout;
    uint8_t* buf;
    uint64_t cap;
    uint64_t used;
} PhxWriter;

void* phx_writer_open(const char* path) {
    if (path == NULL) {
        return NULL;
    }
    int is_stdout = (path[0] == '-' && path[1] == '\0');
    int fd = is_stdout
        ? STDOUT_FILENO
        : open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return NULL;
    }
    PhxWriter* w = (PhxWriter*)malloc(sizeof(PhxWriter));
    if (w == NULL) {
        if (!is_stdout) {
            close(fd);
        }
        return NULL;
    }
    uint8_t* buf = (uint8_t*)phx_alloc_aligned(PHX_WRITE_CHUNK_BYTES, 64u);
    if (buf == NULL) {
        if (!is_stdout) {
            close(fd);
        }
        free(w);
        return NULL;
    }
    w->fd = fd;
    w->is_stdout = is_stdout;
    w->buf = buf;
    w->cap = PHX_WRITE_CHUNK_BYTES;
    w->used = 0u;
    return w;
}

int32_t phx_writer_flush(void* writer) {
    if (writer == NULL) {
        return PHX_PAL_ERR_INVALID;
    }
    PhxWriter* w = (PhxWriter*)writer;
    if (w->used == 0u) {
        return PHX_PAL_OK;
    }
    int32_t rc = phx_fd_write_all(w->fd, w->buf, w->used);
    if (rc == PHX_PAL_OK) {
        w->used = 0u;
    }
    return rc;
}

int32_t phx_writer_write(void* writer, const uint8_t* data, uint64_t len) {
    if (writer == NULL || (data == NULL && len > 0u)) {
        return PHX_PAL_ERR_INVALID;
    }
    if (len == 0u) {
        return PHX_PAL_OK;
    }
    PhxWriter* w = (PhxWriter*)writer;

    if (len >= w->cap) {
        int32_t rc = phx_writer_flush(w);
        if (rc != PHX_PAL_OK) {
            return rc;
        }
        return phx_fd_write_all(w->fd, data, len);
    }

    if (w->used + len > w->cap) {
        int32_t rc = phx_writer_flush(w);
        if (rc != PHX_PAL_OK) {
            return rc;
        }
    }
    memcpy(w->buf + w->used, data, (size_t)len);
    w->used += len;
    return PHX_PAL_OK;
}

int32_t phx_writer_close(void* writer) {
    if (writer == NULL) {
        return PHX_PAL_ERR_INVALID;
    }
    PhxWriter* w = (PhxWriter*)writer;
    int32_t rc = phx_writer_flush(w);
    if (!w->is_stdout) {
        if (close(w->fd) != 0 && rc == PHX_PAL_OK) {
            rc = PHX_PAL_ERR_IO;
        }
    }
    phx_free_aligned(w->buf);
    free(w);
    return rc;
}

/* ---------- DLPack v1.0 Per-Plane Export ---------- */

static void phx_dlpack_deleter(PhxDLManagedTensorVersioned* self) {
    if (self == NULL) {
        return;
    }
    void* blk = self->manager_ctx;
    free(self->dl_tensor.shape);
    free(self->dl_tensor.strides);
    free(self);
    phx_buf_release(blk);
}

PhxDLManagedTensorVersioned* phx_dlpack_export_plane(
    void* buf_handle,
    uint64_t byte_offset,
    int32_t device_type,
    int32_t device_id,
    uint8_t dtype_code,
    uint8_t dtype_bits,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* strides,
    uint64_t flags
) {
    if (buf_handle == NULL || ndim <= 0 || ndim > 8 || shape == NULL || strides == NULL) {
        return NULL;
    }
    PhxBufferBlock* blk = (PhxBufferBlock*)buf_handle;
    if (byte_offset > blk->size) {
        return NULL;
    }

    PhxDLManagedTensorVersioned* mt =
        (PhxDLManagedTensorVersioned*)calloc(1u, sizeof(PhxDLManagedTensorVersioned));
    int64_t* sh = (int64_t*)malloc((size_t)ndim * sizeof(int64_t));
    int64_t* st = (int64_t*)malloc((size_t)ndim * sizeof(int64_t));
    if (mt == NULL || sh == NULL || st == NULL) {
        free(mt);
        free(sh);
        free(st);
        return NULL;
    }

    memcpy(sh, shape, (size_t)ndim * sizeof(int64_t));
    memcpy(st, strides, (size_t)ndim * sizeof(int64_t));

    phx_buf_retain(buf_handle);

    mt->version.major = PHX_DLPACK_MAJOR_VERSION;
    mt->version.minor = PHX_DLPACK_MINOR_VERSION;
    mt->manager_ctx = buf_handle;
    mt->deleter = phx_dlpack_deleter;
    mt->flags = flags;

    mt->dl_tensor.data = blk->data;
    mt->dl_tensor.device.device_type = device_type;
    mt->dl_tensor.device.device_id = device_id;
    mt->dl_tensor.ndim = ndim;
    mt->dl_tensor.dtype.code = dtype_code;
    mt->dl_tensor.dtype.bits = dtype_bits;
    mt->dl_tensor.dtype.lanes = 1u;
    mt->dl_tensor.shape = sh;
    mt->dl_tensor.strides = st;
    mt->dl_tensor.byte_offset = byte_offset;
    return mt;
}

void phx_dlpack_consume_and_release(PhxDLManagedTensorVersioned* tensor) {
    if (tensor != NULL && tensor->deleter != NULL) {
        tensor->deleter(tensor);
    }
}

/* ---------- Streaming Pipe / Stdin Reader & Async-Signal-Safe Stop ---------- */

static volatile sig_atomic_t g_phx_stop_requested = 0;

static void phx_sig_handler(int sig) {
    (void)sig;
    g_phx_stop_requested = 1;
}

void phx_install_signal_handlers(void) {
    g_phx_stop_requested = 0;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = phx_sig_handler;
    sigemptyset(&sa.sa_mask);
    /* Deliberately omit SA_RESTART so blocking read() returns EINTR immediately on SIGINT/SIGTERM. */
    sa.sa_flags = 0;
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);
    (void)signal(SIGPIPE, SIG_IGN);
}

int32_t phx_signal_stop_requested(void) {
    return g_phx_stop_requested ? 1 : 0;
}

void phx_signal_reset(void) {
    g_phx_stop_requested = 0;
}

int32_t phx_stream_open_read(const char* path, int32_t* out_fd) {
    if (out_fd == NULL) {
        return PHX_PAL_ERR_INVALID;
    }
    *out_fd = -1;
    if (path == NULL || path[0] == '\0' || (path[0] == '-' && path[1] == '\0')) {
        *out_fd = STDIN_FILENO;
        return PHX_PAL_OK;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return PHX_PAL_ERR_IO;
    }
    *out_fd = (int32_t)fd;
    return PHX_PAL_OK;
}

int64_t phx_stream_read_exact(int32_t fd, uint8_t* dst, int64_t nbytes) {
    if (fd < 0 || dst == NULL || nbytes < 0) {
        return -1;
    }
    int64_t got = 0;
    while (got < nbytes) {
        if (g_phx_stop_requested) {
            return (got == 0) ? -2 : got;
        }
        size_t chunk = (size_t)(nbytes - got);
        if (chunk > (size_t)(16 * 1024 * 1024)) {
            chunk = (size_t)(16 * 1024 * 1024);
        }
        ssize_t n = read((int)fd, dst + got, chunk);
        if (n > 0) {
            got += (int64_t)n;
        } else if (n == 0) {
            return got; /* EOF */
        } else {
            if (errno == EINTR) {
                if (g_phx_stop_requested) {
                    return -2;
                }
                continue;
            }
            return -1;
        }
    }
    return got;
}

void phx_stream_close_read(int32_t fd) {
    if (fd > 2) {
        close((int)fd);
    }
}
