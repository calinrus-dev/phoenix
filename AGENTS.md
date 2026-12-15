# Agent Guidelines (`AGENTS.md`)

Rules for AI coding agents and automated contributors working in `phoenix`:

1. **Maintainer Mindset (Zero Bloat):**
   - Keep code, identifiers, comments, and documentation in concise technical English.
   - Touch only what is needed. Do not add speculative abstractions, dead code, or hype prose.
   - Never add internal version suffixes (`*_v1`, `*_new`, `*_old`) to modules or identifiers. Replace code in place.

2. **Hard Architectural Invariants (Never Violate):**
   - **Clean-Room Dual License (`MIT OR Apache-2.0`):** Never copy LGPL/GPL source code from FFmpeg or link/dlopen `libav*` inside the Phoenix process. Any future legacy codec adapter must run strictly out-of-process over `memfd` + Unix socket IPC.
   - **Single FFI Boundary (`phx_core.pal`):** Only `src/phx_core/pal.mojo` may declare C FFI `external_call` bindings to `pal/phx_pal.c`. Upper packages (`phx_io`, `phx_dsp`, `phx_graph`, `phx_cli`) must remain pure Mojo with zero direct C FFI or Python interop.
   - **Strict Unidirectional Package DAG:**
     - `phx_core`: 0 internal dependencies
     - `phx_io`: `phx_core` only
     - `phx_dsp`: `phx_core` only
     - `phx_graph`: `phx_core`, `phx_dsp`
     - `phx_cli`: `phx_core`, `phx_io`, `phx_dsp`, `phx_graph`
     Every standalone package must pass `python3 scripts/check_standalone.py`.
   - **Exact Media Contracts:**
     - `Rational64` timestamp rescaling must use `Int128` intermediates with explicit `RoundMode` (`FLOOR`, `NEAREST`, `CEIL`).
     - `VideoFormat` always carries all 6 color/sampling descriptors (`pixel_format`, `color_matrix`, `color_transfer`, `color_primaries`, `color_range`, `chroma_location`).
     - `phx_graph` must reject implicit color-space conversions and implicit `MemoryDomain` transfers (`HostLinear` <-> `DeviceGPU`).
     - `DLPack` exports are strictly per-plane (`DLManagedTensorVersioned`) with exact strides and refcount release; never emit bogus single-tensor views of chroma-subsampled planar YUV.
   - **Numerical & Spatial Accuracy:**
     - Fixed-point `Int16` SIMD YUV<->RGB must never overflow across `[0, 255]^3` (verified against `Float64` reference with `MAE <= 1 LSB`).
     - Zero-copy `YUV420p` crop folds only on even `(x, y)` coordinates.
     - Resamplers use pixel-center coordinate mapping `(dst + 0.5) * (src_len / dst_len) - 0.5`.
     - Audio biquad EQ and ITU-R BS.1770-4 K-weighting filters maintain internal state in `Float64`.
   - **Zero-Intermediate-Frame Fusion & Hybrid-Core Threading:**
     - Multi-stage video pixel pipelines stream through `<= 24 KiB`/thread L1 scratch strips (fitting 32 KiB E-core L1d) with dynamic atomic strip-queue scheduling in `pal/phx_pal.c` (persistent `N-1` workers + caller as worker 0).
     - Lanczos3 resampling uses a sliding-window line ring buffer rather than allocating a full intermediate frame.
   - **Mojo 1.2.0 Idioms & C11 Discipline:**
     - `src/` is Mojo 1.2.0 (`comptime`, `Pointer`, `Span`, `def`, `--Werror`, zero Python).
     - `pal/` is strict C11 (`-std=c11 -Wall -Wextra -Werror`) tested under ASan/UBSan.

3. **Verification Gates:**
   Run `pixi run test` (which runs hygiene, C11 ASan/UBSan PAL tests, standalone package isolation checks, and all Mojo test suites) before declaring completion. All benchmark claims must match verified outputs (`MAE` / `PSNR`) under both single-thread and multi-thread runs.
