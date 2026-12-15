#ifndef PHOENIX_PAL_H
#define PHOENIX_PAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phoenix C11 Platform Abstraction Layer (PAL).
 * Single C FFI boundary imported exclusively by src/phx_core/pal.mojo.
 * All public ABI types use fixed-width <stdint.h> integers or raw pointers.
 */

#define PHX_PAL_OK              0
#define PHX_PAL_ERR_INVALID    -1
#define PHX_PAL_ERR_ALLOC      -2
#define PHX_PAL_ERR_IO         -3
#define PHX_PAL_ERR_THREAD     -4

/* Strip-pool worker callback: processes items in [start_item, end_item). */
typedef void (*PhxStripJobFn)(
    uint32_t start_item,
    uint32_t end_item,
    uint32_t worker_id,
    void* ctx
);

/* Aligned heap allocation (alignment rounded up to power-of-two >= 64). */
void*    phx_alloc_aligned(uint64_t byte_size, uint64_t alignment);
void*    phx_alloc_zeroed(uint64_t byte_size, uint64_t alignment);
void     phx_free_aligned(void* ptr);

/* Monotonic clock, CPU topology, process peak RSS (KiB), stderr & exit. */
uint64_t phx_time_ns(void);
uint32_t phx_cpu_count(void);
uint64_t phx_peak_rss_kb(void);
void     phx_write_stderr(const uint8_t* data, uint64_t len);
void     phx_exit(int32_t code);

/* Persistent hybrid-core dynamic atomic strip pool (N-1 workers + caller = worker 0). */
int32_t  phx_pool_init(uint32_t max_threads);
void     phx_pool_dispatch(
    PhxStripJobFn fn,
    void* ctx,
    uint32_t item_count,
    uint32_t grain_size,
    uint32_t requested_threads
);
void     phx_pool_shutdown(void);
uint32_t phx_pool_thread_count(void);

/* Dedicated async pipeline stage thread & bounded MPMC ring queue (O(1) RAM overlap). */
typedef void (*PhxThreadFn)(void* ctx);
void*    phx_thread_spawn(PhxThreadFn fn, void* ctx);
void     phx_thread_join(void* thread_handle);

void*    phx_queue_create(uint32_t capacity);
int32_t  phx_queue_push(void* queue, void* item);
int32_t  phx_queue_pop(void* queue, void** out_item);
void     phx_queue_close(void* queue);
void     phx_queue_destroy(void* queue);

/* Atomic refcounted 64B-aligned CoW buffer handle (opaque PhxBufferBlock*). */
void*    phx_buf_alloc(uint64_t byte_size, uint64_t alignment, uint32_t zero_init);
void     phx_buf_retain(void* handle);
void     phx_buf_release(void* handle);
int64_t  phx_buf_refcount(void* handle);
uint8_t* phx_buf_data(void* handle);
uint64_t phx_buf_size(void* handle);

/* Safe zero-copy mmap reader (falls back to buffered read on pipes/empty files). */
int32_t  phx_file_read_open(
    const char* path,
    uint8_t** out_data,
    uint64_t* out_size,
    uint32_t* out_is_mmap
);
void     phx_file_read_close(uint8_t* data, uint64_t size, uint32_t is_mmap);

/* Atomic one-shot file write with 4 MiB chunking and EINTR/short-write retry. */
int32_t  phx_file_write_all(const char* path, const uint8_t* data, uint64_t size);

/* Streaming 4 MiB buffered file writer (constant RAM for multi-GB media). */
void*    phx_writer_open(const char* path);
int32_t  phx_writer_write(void* writer, const uint8_t* data, uint64_t len);
int32_t  phx_writer_flush(void* writer);
int32_t  phx_writer_close(void* writer);

/*
 * Official DLPack v1.0 C ABI structures (https://dmlc.github.io/dlpack/latest/).
 * Used for zero-copy per-plane tensor export from refcounted Phoenix frames.
 */
#define PHX_DLPACK_MAJOR_VERSION 1u
#define PHX_DLPACK_MINOR_VERSION 0u

#define PHX_KDL_CPU   1
#define PHX_KDL_CUDA  2

#define PHX_DLPACK_INT    0u
#define PHX_DLPACK_UINT   1u
#define PHX_DLPACK_FLOAT  2u

typedef struct {
    uint32_t major;
    uint32_t minor;
} PhxDLPackVersion;

typedef struct {
    int32_t device_type;
    int32_t device_id;
} PhxDLDevice;

typedef struct {
    uint8_t  code;
    uint8_t  bits;
    uint16_t lanes;
} PhxDLDataType;

typedef struct {
    void*         data;
    PhxDLDevice   device;
    int32_t       ndim;
    PhxDLDataType dtype;
    int64_t*      shape;
    int64_t*      strides;
    uint64_t      byte_offset;
} PhxDLTensor;

typedef struct PhxDLManagedTensorVersioned {
    PhxDLPackVersion version;
    void*            manager_ctx;
    void (*deleter)(struct PhxDLManagedTensorVersioned* self);
    uint64_t         flags;
    PhxDLTensor      dl_tensor;
} PhxDLManagedTensorVersioned;

/*
 * Exports a refcounted PhxBufferBlock slice as a DLPack v1.0 managed tensor.
 * Retains buf_handle; calling tensor->deleter(tensor) frees metadata and releases buf_handle.
 */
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
);

void phx_dlpack_consume_and_release(PhxDLManagedTensorVersioned* tensor);

/* ---------- Streaming Pipe / Stdin Reader & Async-Signal-Safe Stop ---------- */
void    phx_install_signal_handlers(void);
int32_t phx_signal_stop_requested(void);
void    phx_signal_reset(void);
int32_t phx_stream_open_read(const char* path, int32_t* out_fd);
int64_t phx_stream_read_exact(int32_t fd, uint8_t* dst, int64_t nbytes);
void    phx_stream_close_read(int32_t fd);

#ifdef __cplusplus
}
#endif

#endif /* PHOENIX_PAL_H */
