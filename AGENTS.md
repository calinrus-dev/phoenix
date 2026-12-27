# Agent Guidelines (`AGENTS.md`)

Rules for AI coding agents and automated contributors working in `phoenix`:

1. **Maintainer Mindset (Zero Bloat):**
   - Keep code, identifiers, comments, and documentation in concise technical English.
   - Touch only what is needed. Do not add speculative abstractions, dead code, or hype prose.
   - Never add internal version suffixes (`*_v1`, `*_new`, `*_old`) to modules or identifiers. Replace code in place.

2. **Hard Architectural Invariants (Never Violate):**
   - **Clean-Room Dual License (`MIT OR Apache-2.0`):** Never copy LGPL/GPL source code from FFmpeg or link/dlopen `libav*`, `miniaudio`, `FMOD`, `Wwise`, or `JUCE` inside the Phoenix process. Any future legacy codec adapter must run strictly out-of-process over `memfd` + Unix socket IPC.
   - **Freestanding Zero-Heap Audio Core (`phx_audio`):** `src/phx_audio/` must remain 100% freestanding with zero internal dependencies, zero PAL/OS/CUDA linkage, zero heap/CRT allocations (`llvm-nm -u` verified: no `KGEN_CompilerRT_AlignedAlloc`/`malloc`/`free`/`pthread_mutex`), and zero `raises` on real-time paths (caller-supplied 64B-aligned `AudioArena`).
   - **Single FFI Boundary (`phx_core/pal*.mojo`):** Only `src/phx_core/pal*.mojo` may declare C FFI `external_call` bindings to `deps/stolas/pal/` (shared base OS/jobs/CoW/DLPack PAL) and `pal/` (`phx_audio_*.c`, `phx_gpu.c`, `phx_vk.c`, `phx_vk_fdtd.c`, `phx_codecs*.c`, `phx_nvcodec.c`). Upper packages (`phx_io`, `phx_dsp`, `phx_codec`, `phx_graph`, `phx_cli`) must remain pure Mojo with zero direct C FFI or Python interop.
   - **Strict Unidirectional Package DAG:**
     - `phx_audio`: 0 internal dependencies (zero PAL, zero heap)
     - `phx_core`: 0 internal Mojo dependencies (wraps `deps/stolas` + `pal/`)
     - `phx_io`: `phx_audio`, `phx_core`
     - `phx_dsp`: `phx_audio`, `phx_core`
     - `phx_codec`: `phx_core`
     - `phx_graph`: `phx_audio`, `phx_core`, `phx_dsp`
     - `phx_cli`: all packages
     Every standalone package must pass `python3 scripts/check_standalone.py` (`6/6`).
   - **Exact Media & Audio Contracts:**
     - `Rational64` timestamp rescaling must use `Int128` intermediates with explicit `RoundMode` (`FLOOR`, `NEAREST`, `CEIL`).
     - `VideoFormat` always carries all 6 color/sampling descriptors (`pixel_format`, `color_matrix`, `color_transfer`, `color_primaries`, `color_range`, `chroma_location`).
     - `phx_graph` must reject implicit color-space conversions and implicit `MemoryDomain` transfers (`HostLinear` <-> `DeviceGPU`).
     - `DLPack` exports are strictly per-plane (`DLManagedTensorVersioned`) with exact strides and refcount release; never emit bogus single-tensor views of chroma-subsampled planar YUV.
     - Audio C ABI (`pal/phx_audio_abi.h`) preserves `<= 4` scalar integer/pointer arguments, `<stdint.h>` fixed-width types, hardware FTZ+DAZ on RT callbacks, and 64B cache-line separated wait-free SPSC rings (`PhxAudioSpscView`).
     - `ClipMixer` never steals a voice or drops a clip silently. A refused load or play returns `PHX_AUD_ERR_*`, and running out of room also increments `dropped_clips` or `dropped_voices` (`tests/test_audio_clips.mojo`).
     - A lost audio device never spins the real-time thread. Backends report it once, and it is reopened at most every 100 ms with the same sample rate and channel count (`tests/test_audio_recovery.c`).
   - **Numerical & Spatial Accuracy:**
     - Fixed-point `Int16` SIMD YUV<->RGB must never overflow across `[0, 255]^3` (verified against `Float64` reference with `MAE <= 1 LSB`).
     - Zero-copy `YUV420p` crop folds only on even `(x, y)` coordinates.
     - Resamplers use pixel-center coordinate mapping `(dst + 0.5) * (src_len / dst_len) - 0.5`.
     - Audio biquad EQ, Cytomic SVF, and ITU-R BS.1770-4 K-weighting filters maintain internal state in `Float64`; 2D/3D FDTD enforces strict CFL stability bounds.
   - **Zero-Intermediate-Frame Fusion & Hybrid-Core Threading:**
     - Multi-stage video pixel pipelines stream through `<= 24 KiB`/thread L1 scratch strips (fitting 32 KiB E-core L1d) with dynamic atomic work-stealing scheduling via `deps/stolas/pal/stolas_jobs.c` (persistent workers + caller as worker 0).
     - When updating Stolas, keep the alternating thread limits in `tests/test_dispatch.c` covered by ThreadSanitizer and the packaged PAL consumer.
     - Lanczos3 resampling uses a sliding-window line ring buffer rather than allocating a full intermediate frame.
   - **Mojo 1.2.0 Idioms & C11 Discipline:**
     - `src/` is Mojo 1.2.0 (`comptime`, `Pointer`, `Span`, `def`, `--Werror`, zero Python).
     - `pal/` is strict C11 (`-std=c11 -Wall -Wextra -Werror` on Linux/macOS, `/W4 /WX` on Windows) tested under ASan/UBSan and TSan.
     - Handwritten `pal/*.c` and `pal/*.h` files stay within 800 lines (`scripts/check_hygiene.py`). Downstream builds compile `phx_audio_backends.c` by name, so split it into private headers and never into more `.c` files. Add private headers to `PRIVATE_PAL_HEADERS` in `scripts/package.py`.

3. **Documentation Parity (Mandatory on Every Change & PR):**
   - Always update `README.md`, `docs/ARCHITECTURE.md`, `docs/GPU_ARCHITECTURE.md`, `docs/PIPELINE_SPEC.md`, `docs/ROADMAP.md`, `AGENTS.md`, `CONTRIBUTING.md`, and `bench/RESULTS.md` (when performance changes) in the **same commit or PR** whenever modules, CLI commands, codecs, GPU/audio backends, submodules, or gates change. Never merge a PR with stale documentation.

4. **Verification Gates:**
   Run `pixi run test` (all 14 gates: hygiene, C11 ASan/UBSan + TSan PAL, `6/6` standalone isolation builds, unit + 10k fuzz, 198 container fuzz, 18 FFmpeg interop cases, and out-of-tree zero-PAL/zero-heap `llvm-nm -u` consumer) and `pixi run dist` for packaging/ABI changes before declaring completion. All benchmark claims must match verified outputs (`MAE` / `PSNR`) under both single-thread and multi-thread runs.
