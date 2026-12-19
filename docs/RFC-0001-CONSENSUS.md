# RFC-0001: Architectural Debate & Consensus Record

This document records the key architectural trade-offs debated and resolved prior to scaffolding Phoenix v0.1.

## 1. Clean-Room Licensing vs. `libav*` FFI Bridge

- **Initial Proposal:** Dual-license core (`MIT OR Apache-2.0`) and add an optional `plugins/libav_bridge` using Mojo `OwnedDLHandle` (`dlopen`) for legacy codecs.
- **Critique:** System FFmpeg builds are commonly compiled with `--enable-gpl --enable-version3`. In-process `dlopen` does not reliably isolate copyleft licensing, and `libavcodec`/`libavutil` change struct ABI layouts across major versions (e.g., FFmpeg 9 bumped all 7 libraries simultaneously).
- **Consensus:** Zero `libav*` dependency or `dlopen` in core or plugins. Core stays 100% clean-room `MIT OR Apache-2.0`. Any future legacy codec bridge will run strictly out-of-process over `memfd` + Unix socket IPC.

## 2. 2030 Standards Without Premature Bloat

- **Initial Proposal:** Dedicated C2PA struct inside `Frame`, `moq.mojo` stubs, and a single `TensorView` over `Frame`.
- **Critique:** Per-frame C2PA manifests bloat hot paths (C2PA is container/segment-level JUMBF/COSE); stub modules add dead code; chroma-subsampled `YUV420p` cannot be exported as one zero-copy DLPack tensor without lying about plane strides.
- **Consensus:**
  - Replace dedicated C2PA frame fields with a generic refcounted `SideData` bag (`ICC_PROFILE`, `HDR10_METADATA`, `C2PA_MANIFEST`, `CUSTOM`).
  - Bake MoQ object framing directly into `Packet` (`group_id`, `object_id`, `KEYFRAME | DISCARDABLE`).
  - Implement strict per-plane **DLPack v1.0 (`DLManagedTensorVersioned`)** (`frame.plane_dlpack(i)`) with exact strides and refcount-releasing deleter.

## 3. Standalone Mojo 1.3 Toolchain vs. `max` GPU Runtime

- **Empirical Finding:** Probing local `Mojo 1.3.0 (2016d0cd)` showed that standalone `mojo` (`std.mojoc`, ~43 MB) provides full CPU SIMD, `Atomic[T]`, `Pointer`, `Span`, and LLVM/MLIR codegen, while `gpu.host.DeviceContext` and `parallelize` live in the multi-gigabyte `max` package.
- **Consensus:** Keep default builds lightweight (`mojo >= 1.2`, `clang`, `lld`) backed by a strict ~250-line C11 PAL (`pal/phx_pal.c`) for persistent hybrid-core atomic strip scheduling and safe `mmap`/buffered I/O. Keep GPU execution cleanly specified under `MemoryDomain` contracts and an optional `[feature.gpu]` roadmap (`docs/GPU_ARCHITECTURE.md`) so host CPU pipelines never suffer PCIe round-trip regressions.

## 4. Compile-Time Fusion vs. Runtime CLI Pipelines

- **Initial Proposal:** Rely on Mojo `comptime` specialization for fused pipelines.
- **Critique:** Arbitrary runtime CLI chains cannot instantiate $N!$ compile-time combinations without blowing up binary size and compile times.
- **Consensus:** Adopt a **3-tier hybrid engine**:
  - **Tier 0:** Pre-execution algebraic graph collapse (`crop` -> zero-copy view on even `4:2:0` bounds, adjacent linear ops -> single `3x4` affine matrix, explicit `clamp`/`gamma` barriers).
  - **Tier 1:** Universal L1 strip-streaming executor (`STRIP_W = 256`, `<= 24 KiB`/thread fitting 32 KiB E-core L1d) with zero intermediate frame buffers.
  - **Tier 2:** `comptime`-specialized register-resident fast paths (overflow-proof `Int16` SIMD `YUV420p <-> RGB24/RGBA`, fused `YUV -> RGB + Grade -> YUV`, sliding-window 8-row ring-buffer Lanczos3, and `Float64`-state single-pass audio DSP).

## 5. Numerical & Benchmarking Rigor

- **Caught Traps:**
  - Naive `Q8`/`Q6` `Int16` BT.709 blue channel (`2.1124 * (U - 128)`) overflows `Int16`; solved with `Q6`/`Q7` -> `Q5` rounded high-multiply (`max 17,557 < 32,767`) tested across all 8 `[0, 255]^3` cube corners.
  - Nearest-neighbor chroma fails `MAE <= 1 LSB` against `ffmpeg`/`zscale`; solved with MPEG-2 `Left` bilinear chroma upsampling.
  - `Float32` biquad state drifts on 38 Hz BS.1770-4 poles (`r ≈ 0.995`); solved with `Float64` state (`SIMD[float64, 2]`).
  - FFmpeg's `eq` operates in YUV space, not RGB; matched benchmarks use `lutrgb` (exact RGB formula) plus both `scale` and `zscale`.
  - Benchmarks must report BOTH `1T vs 1T` and `all-cores vs all-cores`, warm `tmpfs` I/O, median + min/max across >= 5 runs, peak RSS, and verified `MAE` + `PSNR`.
