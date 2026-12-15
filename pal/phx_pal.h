#ifndef PHOENIX_PAL_H
#define PHOENIX_PAL_H

/*
 * Phoenix C11 Platform Abstraction Layer (PAL) — Thin adapter over `deps/stolas`.
 *
 * All base OS, aligned memory, refcounted CoW buffers, DLPack v1.0, mmap/buffered file I/O,
 * work-stealing job pool, async stage threads, bounded MPMC queues, and stream/signal primitives
 * are implemented in `deps/stolas/pal/stolas_os.c` and `deps/stolas/pal/stolas_jobs.c`.
 * Phoenix domain PAL modules (`phx_audio_*`, `phx_codecs`, `phx_gpu`, `phx_nvcodec`, `phx_vk*`)
 * include this header unchanged.
 */

#include "stolas_os.h"
#include "stolas_jobs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define PHX_PAL_OK          STOLAS_OK
#define PHX_PAL_ERR_INVALID STOLAS_ERR_INVALID
#define PHX_PAL_ERR_ALLOC   STOLAS_ERR_ALLOC
#define PHX_PAL_ERR_IO      STOLAS_ERR_IO
#define PHX_PAL_ERR_THREAD  STOLAS_ERR_THREAD

/* Job pool & thread callback typedefs */
typedef StolasWorkJobFn PhxStripJobFn;
typedef StolasThreadFn  PhxThreadFn;

/* Official DLPack v1.0 constants & structs */
#define PHX_DLPACK_MAJOR_VERSION STOLAS_DLPACK_MAJOR_VERSION
#define PHX_DLPACK_MINOR_VERSION STOLAS_DLPACK_MINOR_VERSION

#define PHX_KDL_CPU   STOLAS_KDL_CPU
#define PHX_KDL_CUDA  STOLAS_KDL_CUDA

#define PHX_DLPACK_INT   STOLAS_DLPACK_INT
#define PHX_DLPACK_UINT  STOLAS_DLPACK_UINT
#define PHX_DLPACK_FLOAT STOLAS_DLPACK_FLOAT

typedef StolasDLPackVersion            PhxDLPackVersion;
typedef StolasDLDevice                 PhxDLDevice;
typedef StolasDLDataType               PhxDLDataType;
typedef StolasDLTensor                 PhxDLTensor;
typedef StolasDLManagedTensorVersioned PhxDLManagedTensorVersioned;

/* Aligned heap allocation */
#define phx_alloc_aligned  stolas_alloc_aligned
#define phx_alloc_zeroed   stolas_alloc_zeroed
#define phx_free_aligned   stolas_free_aligned

/* Monotonic clock, CPU topology, peak RSS, stderr & exit */
#define phx_time_ns        stolas_time_ns
#define phx_cpu_count      stolas_cpu_count
#define phx_peak_rss_kb    stolas_peak_rss_kb
#define phx_write_stderr   stolas_write_stderr
#define phx_exit           stolas_exit

/* Persistent hybrid-core work-stealing strip pool */
#define phx_pool_init         stolas_job_pool_init_with_threads
#define phx_pool_dispatch     stolas_work_pool_dispatch
#define phx_pool_shutdown     stolas_job_pool_shutdown
#define phx_pool_thread_count stolas_job_pool_thread_count

/* Dedicated async pipeline stage thread & bounded MPMC ring queue */
#define phx_thread_spawn   stolas_thread_spawn
#define phx_thread_join    stolas_thread_join

#define phx_queue_create   stolas_queue_create
#define phx_queue_push     stolas_queue_push
#define phx_queue_pop      stolas_queue_pop
#define phx_queue_close    stolas_queue_close
#define phx_queue_destroy  stolas_queue_destroy

/* Atomic refcounted 64B-aligned CoW buffer handle */
#define phx_buf_alloc      stolas_buf_alloc
#define phx_buf_retain     stolas_buf_retain
#define phx_buf_release    stolas_buf_release
#define phx_buf_refcount   stolas_buf_refcount
#define phx_buf_data       stolas_buf_data
#define phx_buf_size       stolas_buf_size

/* Safe zero-copy mmap reader & buffered/one-shot file writers */
#define phx_file_read_open  stolas_file_read_open
#define phx_file_read_close stolas_file_read_close
#define phx_file_write_all  stolas_file_write_all

#define phx_writer_open     stolas_writer_open
#define phx_writer_write    stolas_writer_write
#define phx_writer_flush    stolas_writer_flush
#define phx_writer_close    stolas_writer_close

/* Official DLPack v1.0 zero-copy managed tensor export */
#define phx_dlpack_export_plane        stolas_dlpack_export_buffer
#define phx_dlpack_consume_and_release stolas_dlpack_consume_and_release

/* Streaming pipe / stdin reader & async-signal-safe stop */
#define phx_install_signal_handlers stolas_install_signal_handlers
#define phx_signal_stop_requested   stolas_signal_stop_requested
#define phx_signal_reset            stolas_signal_reset
#define phx_stream_open_read        stolas_stream_open_read
#define phx_stream_read_exact       stolas_stream_read_exact
#define phx_stream_close_read       stolas_stream_close_read

#ifdef __cplusplus
}
#endif

#endif /* PHOENIX_PAL_H */
