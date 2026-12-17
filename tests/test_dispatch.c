#include "phx_pal.h"

#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    uint32_t rows;
    uint32_t threads;
    atomic_uint visits[1024];
} StripBatch;

static void visit_strip(uint32_t begin, uint32_t end, uint32_t worker, void* context) {
    StripBatch* batch = context;
    assert(begin < end && end <= batch->rows);
    assert(worker < batch->threads);
    for (uint32_t i = begin; i < end; ++i) {
        atomic_fetch_add_explicit(&batch->visits[i], 1u, memory_order_relaxed);
    }
}

int main(void) {
    const uint32_t caps[] = {2, 8, 2, 4, 8, 3};
    if (phx_pool_init(8u) != PHX_PAL_OK || phx_pool_thread_count() != 8u) return 1;
    for (uint32_t i = 0; i < 600; ++i) {
        /* Change the cap before reusing a stack slot for the next batch. */
        StripBatch batch = {.rows = i % 2 ? 1024u : 32u, .threads = caps[i % (sizeof caps / sizeof caps[0])]};
        phx_pool_dispatch(visit_strip, &batch, batch.rows, 16u, batch.threads);
        for (uint32_t row = 0; row < batch.rows; ++row) {
            assert(atomic_load_explicit(&batch.visits[row], memory_order_relaxed) == 1u);
        }
    }
    phx_pool_shutdown();
    puts("PASS dispatch | 600 alternating strip batches, each row visited once");
    return 0;
}
