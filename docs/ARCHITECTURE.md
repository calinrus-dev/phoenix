# Phoenix Architecture

Phoenix is a clean-room, data-oriented multimedia engine written in **Mojo 1.2** with a minimal **C11 platform layer** (`pal/`). It is designed to solve three structural limitations of legacy C/assembly media stacks:

1. **Multi-Backend Assembly Maintenance:** Instead of duplicating pixel/DSP routines across C templates, NASM macros, ARM `rasm` assembly, and SPIR-V shaders, Phoenix expresses SIMD vector math and tile schedules in a single typed Mojo codebase lowered through MLIR/LLVM.
2. **Unfused Memory-Bound Pipelines:** Traditional filter graphs materialize full intermediate frames in DRAM between consecutive filters and can silently insert host-device transfers. Phoenix folds algebraic transforms, checks color/memory domains before execution, and streams pixels through L1-resident strips (`<= 24 KiB`/thread) with zero intermediate frame allocations.
3. **2030 Media & AI Readiness:** Frames expose per-plane **DLPack v1.0** (`DLManagedTensorVersioned`) zero-copy views for AI runtimes, carry generic refcounted `SideData` (ICC profiles, HDR10+, future C2PA manifests), and model packets with **Media over QUIC (MoQ)** object/group semantics (`group_id`, `object_id`, discardability, exact `Rational64` timestamps).

## Module Dependency Graph

Every package compiles and passes tests in isolation with only its declared dependencies (`python3 scripts/check_standalone.py`):

```text
pal/ (C11 static archive: phx_pal.c + phx_gpu.c + phx_codecs.c)
  |
  v  [Single FFI boundary: src/phx_core/pal.mojo]
+------------+
|  phx_core  |  Rational64 (Int128), VideoFormat (6 fields), AudioFormat,
+------------+  CoW BufferRef, GpuBufferRef, Frame, Packet, SideData, DLPack v1.0
   ^      ^                 ^
   |      +--------+        +-----------------------+
   |               |                                |
+----------+  +---------+                    +-----------+
|  phx_io  |  | phx_dsp |                    | phx_codec |
+----------+  +---------+                    +-----------+
 BitReader/     Int16/F32 SIMD YUV<->RGB,     Clean-room BSD codecs:
 Writer, Y4M,   L1 strip fusion, AVX2 FIR,    AV1 (dav1d / SVT-AV1),
 WAV, IVF, OBU, Chebyshev gamma, CUDA/NVRTC   H.264 (OpenH264 + avcC),
 MP4/CMAF Mux   GPU fused pipeline + kDLCUDA  Opus (libopus + dOps)
   ^               ^                                ^
   |          +-----------+                         |
   |          | phx_graph |  Typed DAG IR, .phx & pipe parser, algebraic
   |          +-----------+  optimizer, Host/GPU domain checker, --explain
   |               ^                                |
   +-------+-------+--------------------------------+
           |
      +---------+
      | phx_cli |  probe, validate, remux, transcode, run, graph, devices, bench
      +---------+
```

## Core Design Pillars

### 1. Single C11 Platform Boundary (`pal/phx_pal.c`)

Standalone Mojo 1.2 (`std.mojoc`) ships without the multi-gigabyte `max` accelerator runtime. Routing OS primitives through a ~250-line strict C11 static library (`-std=c11 -Wall -Wextra -Werror`) keeps builds fast and portable:

- **Hybrid-Core Dynamic Atomic Strip Pool:** Maintains a persistent pool of `N - 1` background pthreads while the calling thread acts as worker 0 (preventing oversubscription). Workers steal strip batches via `atomic_fetch_add_explicit(..., memory_order_relaxed)`. On asymmetric P+E CPUs (such as Intel Alder Lake 6P+8E), P-cores pull roughly 2x the work of E-cores without barrier straggling. Idle workers park on a condition variable instead of burning power. Single-thread mode (`threads == 1`) executes directly inline with zero synchronization.
- **Safe Zero-Copy File I/O:** Uses `mmap(MAP_PRIVATE)` + `posix_madvise(..., POSIX_MADV_SEQUENTIAL)` only for non-empty regular files (`S_ISREG` and `size > 0`), automatically falling back to buffered `read()` on pipes, FIFOs, and empty files. Writes use a 4 MiB chunked `write_all()` loop resilient to `EINTR` and short writes. Structured stderr diagnostics and exit helpers route through the same PAL boundary.
- **64-Byte Aligned Allocations:** Matches cache-line boundaries and AVX2/AVX-512 alignment requirements across CPU frames and scratch strips.

### 2. Exact Media Contracts (`phx_core`)

- **`Rational64` with `Int128` Rescaling:** Cross-multiplying 64-bit timestamps across media timebases (`1/90000`, `1/48000`, `1001/30000`, `1/10^9`) overflows `Int64`. `rescale()` computes exact `Int128` intermediates with explicit `RoundMode` (`FLOOR`, `NEAREST`, `CEIL`) and Euclidean `gcd` reduction.
- **Complete 6-Field `VideoFormat`:** Every video edge carries `pixel_format`, `color_matrix`, `color_transfer`, `color_primaries`, `color_range` (`LIMITED` vs `FULL`), and `chroma_location` (`LEFT`, `CENTER`, `TOP_LEFT`). Missing range or chroma metadata is forbidden.
- **Refcounted Copy-on-Write `BufferPool`:** Size-class 64B-aligned slabs with atomic refcounts and `is_unique()` copy-on-write checks support out-of-order frame lifetimes and multi-branch fan-out DAGs safely.
- **Per-Plane DLPack v1.0:** `plane_dlpack(plane_idx)` constructs an exact `DLManagedTensorVersioned` descriptor with 2D/3D shape, element strides, `kDLCPU` / `kDLCUDA` device info, and a deleter callback releasing the underlying buffer refcount. Chroma-subsampled multi-plane formats are never misrepresented as one contiguous tensor.
- **Generic `SideData` & MoQ-Ready `Packet`:** `SideData` attaches arbitrary refcounted binary payloads (`ICC_PROFILE`, `HDR10_METADATA`, `C2PA_MANIFEST`, `CUSTOM`) without bloating hot frame structs. `Packet` includes `group_id`, `object_id`, and `KEYFRAME | DISCARDABLE | CORRUPT` flags for direct mapping onto Media over QUIC object streams.

### 3. Three-Tier Fused Execution Engine (`phx_dsp` + `phx_graph`)

1. **Tier 0 — Algebraic Graph Optimizer (`phx_graph`):**
   - Validates explicit color spaces and `MemoryDomain` edges (`HostLinear`, `DeviceGPU`, `ExternalDMA`). Implicit domain copies or RGB ops on YUV streams fail validation with structured diagnostics.
   - Folds even-aligned `YUV420p` crops (and any RGB crop) into zero-copy pointer/dimension views (`0` compute, `0` bytes allocated).
   - Collapses adjacent unclamped linear/affine RGB ops (`gain`, `bias`, `contrast`, `channel_mix`) into a single `3x4` affine matrix. Explicit `clamp` and non-linear `gamma` act as algebraic barriers while remaining fused inside the same single-pass strip stage.
2. **Tier 1 — L1-Resident Strip-Streaming Engine (`STRIP_W = 256`):**
   - Each worker operates on a thread-local scratch strip (`256` pixels x `2` rows x `3` `Float32` planes = `6 KiB` active working set, well under Alder Lake's `32 KiB` E-core L1d budget).
   - Arbitrary runtime CLI filter sequences run in-place inside L1 scratch: 1 DRAM read + 1 DRAM write regardless of chain length.
3. **Tier 2 — Register-Resident Fast Paths & Sliding-Window Resampler:**
   - **Overflow-Proof `Int16` SIMD (`width = 16` on AVX2) & `Float32` FMA Kernels:** Uses `Q6`/`Q7` pre-scaled inputs with `Q14`/`Q13` coefficients and rounded high-multiply (`Q5` intermediate max `17,557 < 32,767`), guaranteeing zero `Int16` wrap across all `[0, 255]^3` inputs with `MAE <= 1 LSB` against `Float64` reference.
   - **MPEG-2 `Left` Bilinear Chroma Upsampling:** Matches `zscale` / `swscale` accurate chroma siting (`[3*c0 + c1 + 2] >> 2`) instead of blocky nearest-neighbor chroma.
   - **Sliding-Window Transposed-SIMD Resampler & Chebyshev Gamma:** Separable Bilinear (2-tap) and Lanczos3 (6-tap) with exact pixel-center coordinate mapping `(dst + 0.5) * (src_len / dst_len) - 0.5`, caching only an 8-row horizontal ring buffer per strip/tile. The horizontal FIR pre-transposes 8-output-pixel blocks (`h_resample_row_f32_blocked`) for zero-shuffle `vbroadcastss` + `vfmadd231ps` AVX2 execution, while `gamma` uses a register-resident degree-4 Chebyshev minimax AVX2 polynomial (`0` LUT memory loads, `< 0.03 LSB` error).
   - **Single-Pass `Float64`-State Audio DSP:** Fuses `gain`, multi-band Transposed Direct Form II biquad EQ, stereo width/remix, and ITU-R BS.1770-4 K-weighted loudness (`400 ms` blocks, `75%` overlap, `-70 LUFS` absolute / `-10 LU` relative gating) into one memory pass over L1 blocks with `Float64` filter state to eliminate low-frequency pole quantization drift.

### 4. Hardened Containers & Next-Gen Bitstreams (`phx_io`)

- **ISOBMFF / MP4 & Fragmented CMAF Demuxer (`mp4_demux.mojo`):** Zero-copy `mmap` parser supporting classic sample tables (`stts`, `ctts` v0/v1, `stsc`, `stsz`, `stco`/`co64`, `stss`, `elst`, verbatim `stsd` preservation) and fragmented CMAF (`mvex`/`trex`, `moof`/`traf`/`tfhd`/`tfdt`/`trun`) with direct MoQ `(group_id, object_id)` GOP mapping. Enforces box recursion depth caps (`<= 16`), sample count OOM limits (`<= 10_000_000`), and strict slice bounds checking.
- **Single-Pass Web Faststart MP4 Muxer & Remuxer (`mp4_mux.mojo`):** Emits streaming-ready `ftyp -> moov -> mdat` layout in a single file write with automatic `co64` promotion beyond 4 GiB, track filtering (`--track`), keyframe-aligned lossless trimming (`--trim`), fragmented CMAF defragmentation, and lossless `MP4 <-> IVF` conversion.
### 5. Clean-Room Bitstream Codecs & Streaming Transcoder (`phx_codec` + `phx_cli`)

- **Zero `libav*`, BSD-2 / BSD-3 Licensed Backends (`pal/phx_codecs.c` + `src/phx_codec/`):** Conditionally detected via `pkg-config` at build time so Phoenix stays cleanly dual-licensed (`MIT OR Apache-2.0`) and portable across Linux distributions:
  - **AV1:** `libdav1d` decoder (8-bit zero-copy views + 10/12-bit rounded downshift) and `libSvtAv1Enc` encoder (version-guarded for SVT-AV1 1.x–4.x, exporting raw Sequence Header OBU for ISO BMFF `av1C`).
  - **H.264/AVC:** `libopenh264` decoder & encoder paired with a pure-Mojo Annex-B ↔ MP4 AVCC converter and ISO/IEC 14496-15 `avcC` SPS/PPS box parser/builder (`src/phx_codec/h264_nal.mojo`).
  - **Opus Audio:** `libopus` Float32 decoder & encoder with ISO BMFF `dOps` box synthesis (`src/phx_codec/audio_codec.mojo`).
- **O(1)-RAM Streaming Transcode Engine (`src/phx_cli/transcode_cmd.mojo`):** Streams `demux -> decode -> fused CPU AVX2 or CUDA GPU filter (single reused frame buffer) -> encode -> Faststart MP4/IVF/Y4M/WAV` with optional lossless audio passthrough (`--acodec copy`).

### 6. Runtime-Loaded GPU Compute (`pal/phx_gpu.c` + `src/phx_dsp/gpu_pipeline.mojo`)

- Dynamically loads `libcuda.so.1` and `libnvrtc.so` via `dlopen` (degrading cleanly on CPU-only hosts), retains the CUDA primary context for zero-copy `kDLCUDA` DLPack v1.0 export, caches SM-specific PTX on disk keyed by an FNV-1a kernel source hash, and executes full fused video pipelines (including 2-pass separable Bilinear/Lanczos3 + 3x4 affine grade + clamp + gamma) entirely inside VRAM.
