/* Phoenix Lock-Free Async Audio File Streamer (MIT OR Apache-2.0)
 *
 * Reads RIFF/WAVE (PCM16 / IEEE Float32) asynchronously on a background worker thread and pushes
 * Float32 interleaved frames directly into a caller-owned 64B-aligned `PhxAudioSpscView` ring.
 * Zero mutexes, zero syscalls, and zero allocations ever touch the RT audio thread.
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

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#endif

struct PhxAudioStreamer {
    PhxAudioSpscView ring;
    FILE*            fp;
    uint64_t         data_offset;
    uint64_t         data_bytes;
    uint64_t         bytes_read;
    uint32_t         sample_rate;
    uint32_t         channels;
    uint32_t         is_float32;
    uint32_t         loop_playback;
    _Atomic uint32_t stop_req;
    _Atomic uint32_t is_eof;
    _Atomic uint32_t is_error;
    _Atomic uint64_t frames_pushed;
#if !defined(_WIN32)
    pthread_t        worker;
    int              started;
#endif
};

static uint16_t rd_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int phx_parse_wav_stream_hdr(FILE* fp, PhxAudioStreamer* st) {
    uint8_t head[12];
    if (fread(head, 1u, 12u, fp) != 12u) {
        return 0;
    }
    if (memcmp(head, "RIFF", 4u) != 0 || memcmp(head + 8, "WAVE", 4u) != 0) {
        return 0;
    }
    int has_fmt = 0;
    int has_data = 0;
    uint16_t fmt = 0u;
    uint16_t bits = 0u;

    while (!has_data) {
        uint8_t chdr[8];
        if (fread(chdr, 1u, 8u, fp) != 8u) {
            break;
        }
        uint32_t csz = rd_u32_le(chdr + 4);
        if (memcmp(chdr, "fmt ", 4u) == 0 && csz >= 16u) {
            uint8_t fb[40];
            uint32_t rlen = csz < sizeof(fb) ? csz : (uint32_t)sizeof(fb);
            if (fread(fb, 1u, rlen, fp) != rlen) {
                return 0;
            }
            if (csz > rlen) {
                if (fseek(fp, (long)(csz - rlen), SEEK_CUR) != 0) return 0;
            }
            fmt = rd_u16_le(fb);
            st->channels = rd_u16_le(fb + 2);
            st->sample_rate = rd_u32_le(fb + 4);
            bits = rd_u16_le(fb + 14);
            if (fmt == 0xFFFEu && rlen >= 26u) {
                fmt = rd_u16_le(fb + 24);
            }
            has_fmt = 1;
        } else if (memcmp(chdr, "data", 4u) == 0) {
            long pos = ftell(fp);
            if (pos < 0) return 0;
            st->data_offset = (uint64_t)pos;
            st->data_bytes = (uint64_t)csz;
            has_data = 1;
            break;
        } else {
            uint32_t skip = csz + (csz & 1u);
            if (fseek(fp, (long)skip, SEEK_CUR) != 0) {
                return 0;
            }
        }
    }
    if (!has_fmt || !has_data || st->channels == 0u || st->channels > 8u || st->sample_rate == 0u) {
        return 0;
    }
    if (fmt == 1u && bits == 16u) {
        st->is_float32 = 0u;
    } else if (fmt == 3u && bits == 32u) {
        st->is_float32 = 1u;
    } else {
        return 0;
    }
    return 1;
}

static void phx_sleep_ms(uint32_t ms) {
#if defined(_WIN32)
    Sleep(ms);
#else
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
#endif
}

static void* phx_streamer_worker(void* raw) {
    PhxAudioStreamer* st = (PhxAudioStreamer*)raw;
    uint32_t ch = st->channels;
    uint32_t bps = st->is_float32 ? 4u : 2u;
    uint32_t frame_bytes = ch * bps;
    const uint32_t CHUNK_FRAMES = 512u;
    uint8_t* raw_buf = (uint8_t*)malloc((size_t)CHUNK_FRAMES * frame_bytes);
    float*   f32_buf = (float*)malloc((size_t)CHUNK_FRAMES * ch * sizeof(float));
    if (!raw_buf || !f32_buf) {
        free(raw_buf);
        free(f32_buf);
        atomic_store_explicit(&st->is_error, 1u, memory_order_release);
        return NULL;
    }

    while (!atomic_load_explicit(&st->stop_req, memory_order_acquire)) {
        uint64_t rem_bytes = st->data_bytes - st->bytes_read;
        if (rem_bytes < frame_bytes) {
            if (st->loop_playback && st->data_bytes >= frame_bytes) {
                if (fseek(st->fp, (long)st->data_offset, SEEK_SET) == 0) {
                    st->bytes_read = 0u;
                    continue;
                }
            }
            atomic_store_explicit(&st->is_eof, 1u, memory_order_release);
            break;
        }
        uint32_t want_frames = CHUNK_FRAMES;
        uint64_t rem_frames = rem_bytes / frame_bytes;
        if ((uint64_t)want_frames > rem_frames) {
            want_frames = (uint32_t)rem_frames;
        }
        size_t got = fread(raw_buf, frame_bytes, want_frames, st->fp);
        if (got == 0u) {
            atomic_store_explicit(&st->is_eof, 1u, memory_order_release);
            break;
        }
        st->bytes_read += (uint64_t)got * frame_bytes;
        uint32_t total_samples = (uint32_t)got * ch;
        if (st->is_float32) {
            memcpy(f32_buf, raw_buf, (size_t)total_samples * sizeof(float));
        } else {
            const int16_t* s16 = (const int16_t*)raw_buf;
            const float inv = 1.0f / 32768.0f;
            for (uint32_t i = 0u; i < total_samples; ++i) {
                f32_buf[i] = (float)s16[i] * inv;
            }
        }

        uint32_t pushed = 0u;
        while (pushed < (uint32_t)got && !atomic_load_explicit(&st->stop_req, memory_order_acquire)) {
            uint32_t n = phx_audio_spsc_push(
                &st->ring, f32_buf + (size_t)pushed * ch, (uint32_t)got - pushed
            );
            if (n > 0u) {
                pushed += n;
                atomic_fetch_add_explicit(&st->frames_pushed, (uint64_t)n, memory_order_relaxed);
            } else {
                phx_sleep_ms(1u);
            }
        }
    }

    free(raw_buf);
    free(f32_buf);
    return NULL;
}

int32_t phx_audio_streamer_open(
    const PhxAudioStreamerConfig* cfg,
    PhxAudioStreamer**            out_streamer
) {
    if (!cfg || !cfg->path || !cfg->target_pcm_ring || !out_streamer) {
        return PHX_AUDIO_ERR_INVALID;
    }
    *out_streamer = NULL;
    FILE* fp = fopen(cfg->path, "rb");
    if (!fp) {
        return PHX_AUDIO_ERR_IO;
    }
    PhxAudioStreamer* st = (PhxAudioStreamer*)calloc(1u, sizeof(PhxAudioStreamer));
    if (!st) {
        fclose(fp);
        return PHX_AUDIO_ERR_OOM;
    }
    st->fp = fp;
    st->ring = *cfg->target_pcm_ring;
    st->loop_playback = cfg->loop_playback;
    atomic_init(&st->stop_req, 0u);
    atomic_init(&st->is_eof, 0u);
    atomic_init(&st->is_error, 0u);
    atomic_init(&st->frames_pushed, 0u);

    if (!phx_parse_wav_stream_hdr(fp, st)) {
        fclose(fp);
        free(st);
        return PHX_AUDIO_ERR_INVALID;
    }
    if (st->ring.slot_bytes != st->channels * (uint32_t)sizeof(float)) {
        fclose(fp);
        free(st);
        return PHX_AUDIO_ERR_INVALID;
    }
#if !defined(_WIN32)
    if (pthread_create(&st->worker, NULL, phx_streamer_worker, st) != 0) {
        fclose(fp);
        free(st);
        return PHX_AUDIO_ERR_INIT;
    }
    st->started = 1;
#endif
    *out_streamer = st;
    return PHX_AUDIO_OK;
}

void phx_audio_streamer_close(PhxAudioStreamer* st) {
    if (!st) {
        return;
    }
    atomic_store_explicit(&st->stop_req, 1u, memory_order_release);
#if !defined(_WIN32)
    if (st->started) {
        pthread_join(st->worker, NULL);
        st->started = 0;
    }
#endif
    if (st->fp) {
        fclose(st->fp);
    }
    free(st);
}

int32_t phx_audio_streamer_info(
    const PhxAudioStreamer* st,
    PhxAudioStreamerInfo*   out_info
) {
    if (!st || !out_info) {
        return PHX_AUDIO_ERR_INVALID;
    }
    out_info->sample_rate   = st->sample_rate;
    out_info->channels      = st->channels;
    out_info->is_eof        = atomic_load_explicit(&st->is_eof, memory_order_acquire);
    out_info->is_error      = atomic_load_explicit(&st->is_error, memory_order_acquire);
    out_info->frames_pushed = atomic_load_explicit(&st->frames_pushed, memory_order_relaxed);
    return PHX_AUDIO_OK;
}
