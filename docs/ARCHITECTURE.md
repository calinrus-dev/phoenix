# Phoenix Architecture

Phoenix is a clean-room, data-oriented multimedia engine and standalone library collection written in **Mojo 1.2** with a strict **C11 platform layer** (`pal/`). It is designed to solve three structural limitations of legacy C/assembly media stacks:

1. **Multi-Backend Assembly Maintenance:** Instead of duplicating pixel/DSP routines across C templates, NASM macros, and handwritten assembly, Phoenix expresses SIMD vector math and tile schedules in typed Mojo 1.2 lowered through MLIR/LLVM, paired with runtime-loaded CUDA/NVRTC and portable Vulkan Compute SPIR-V shaders.
2. **Unfused Memory-Bound Pipelines:** Traditional filter graphs materialize full intermediate frames in DRAM between consecutive filters and silently insert PCIe transfers. Phoenix folds algebraic transforms, checks color/memory domains before execution, streams CPU pixels through L1-resident strips (`<= 24 KiB`/thread), and keeps hardware transcodes (`NVDEC → CUDA → NVENC`) 100% resident in VRAM.
3. **Standalone Consumability & 2030 Readiness:** The pure audio DSP layer (`phx_audio`) compiles **freestanding with zero PAL, zero CUDA, and zero OS I/O** for direct embedding in game engines or real-time audio kernels. Video frames expose per-plane **DLPack v1.0** (`kDLCPU` & `kDLCUDA`), generic refcounted `SideData`, and MoQ-ready `Packet(group_id, object_id)`.

## Module Dependency Graph

Every package compiles and passes tests in strict isolation (`python3 scripts/check_standalone.py`, 6/6 packages) and precompiles via `mojo precompile --Werror` (`pixi run build-packages`):

```text
+-------------------------------------------------------------------+
|  phx_audio (100% Freestanding — ZERO PAL, ZERO CUDA, ZERO OS I/O) |
|  Biquad F64, BS.1770-4 LUFS, SIMD PolyphaseResampler (44.1k<->48k)|
|  4x TruePeakLimiter, ConstantPowerPanner, Occlusion LPF, WAV mem  |
+-------------------------------------------------------------------+
             ^                           ^
             |                           |
pal/ (C11: phx_pal.c + phx_gpu.c + phx_vk.c + phx_codecs.c + phx_nvcodec.c)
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
 Y4M, WAV,     Int16/F32 SIMD YUV<->RGB,      BSD software codecs:
 IVF, MP4,     L1 strip fusion, AVX2 FIR,     AV1 (dav1d / SVT-AV1),
 CMAF, MKV/    raw RGBA/BGRA/NV12 ingest,     H.264 (OpenH264 + avcC),
 WebM (EBML),  linear Lanczos3 mipgen,        HEVC (hvcC), Opus (dOps),
 OBU, PNG,     CUDA/NVRTC + Vulkan SPIR-V     FLAC (libFLAC),
 .phxmip       GPU fused pipelines            runtime NVDEC / NVENC
   ^               ^                                ^
   |          +-----------+                         |
   |          | phx_graph |  Typed DAG IR, .phx & pipe parser, algebraic
   |          +-----------+  optimizer, Host/GPU domain checker, --explain
   |               ^                                |
   +-------+-------+--------------------------------+
           |
      +---------+
      | phx_cli |  devices, probe, validate, remux, transcode,
      +---------+  record, mipgen, run, graph, bench
```

## Core Design Pillars

### 1. Freestanding Zero-PAL Audio Layer (`src/phx_audio/`)

`phx_audio` has **zero internal dependencies** and uses only Mojo `std.math` and SIMD primitives. It links cleanly with **no `libphoenix_pal.a`**, verified out-of-tree in `tests/test_external_consumer.py` from both precompiled `phx_audio.mojoc` and the compiler-independent source tarball:

- **`biquad.mojo`:** `Float64` Transposed Direct Form II RBJ filters (`low_pass`, `high_pass`, `low_shelf`, `peaking`, `high_shelf`, BS.1770-4 K-weighting) and single-pass fused EQ + stereo width + BS.1770-4 gated LUFS.
- **`resampler.mojo`:** Streaming zero-allocation-per-block SIMD `PolyphaseResampler` (64 Kaiser-windowed sinc phases × 16 taps, linear phase interpolation, mirrored ring history) supporting `44.1 kHz ↔ 48 kHz` and arbitrary ratios.
- **`limiter.mojo`:** ITU-R BS.1770-4 Annex 2 **4x-oversampled** lookahead `TruePeakLimiter` + `measure_true_peak_dbtp` with stereo-linked smooth attack/release, FIR-center alignment, and strict ceiling compliance (`<= ceiling_dbtp` even on `+3 dBTP` `Fs/4` inter-sample bursts).
- **`spatial.mojo`:** Zipper-free `ConstantPowerPanner` (`L² + R² = 1.0`) and `DistanceOcclusionFilter` (inverse-distance rolloff + logarithmic low-pass cutoff modulation in `Float64`).
- **`wav_mem.mojo`:** Pure in-memory RIFF/WAVE PCM16 & IEEE Float32 parser and writer operating strictly over pointers/slices with zero OS/filesystem calls (`phx_io/wav.mojo` delegates directly to it).

### 2. Single C11 Platform Boundary (`pal/`)

All OS, threading, codec, and GPU runtime calls route through strict C11 (`-std=c11 -Wall -Wextra -Werror`, tested under ASan/UBSan) exposed exclusively through `src/phx_core/pal.mojo`:

- **`pal/phx_pal.c`:** Persistent hybrid-core atomic strip pool (`N - 1` workers + caller), bounded thread-safe `PhxRingQueue` + stage threads for async pipelines, atomic refcounted CoW `PhxBufferBlock`, safe `mmap`/buffered writer, `EINTR`-aware `phx_stream_read_exact` for `stdin`/named pipes, async-signal-safe `SIGINT`/`SIGTERM` handler (`sig_atomic_t`), and per-plane DLPack v1.0 descriptors.
- **`pal/phx_gpu.c`:** Runtime `dlopen` CUDA Driver + NVRTC JIT with FNV-1a PTX disk caching, `kDLCUDA` DLPack v1.0, YUV420p/NV12 fused Lanczos3+Grade kernels, and packed `RGBA8/BGRA8/RGB24 → NV12` VRAM ingest kernels.
- **`pal/phx_vk.c` + `pal/phx_vk_spv.h`:** Zero-header, runtime `dlopen("libvulkan.so.1")` cross-vendor **Vulkan 1.1+ Compute** backend executing embedded SPIR-V 1.3 shaders (`pal/shaders/*.comp`) into `DEVICE_LOCAL` VRAM with `vkCmdCopyBuffer` `HOST_CACHED` readback.
- **`pal/phx_codecs.c` & `pal/phx_nvcodec.c`:** Clean-room BSD codecs (`dav1d`, `SVT-AV1`, `OpenH264`, `libopus`, `libFLAC`) and runtime `dlopen` NVIDIA Video Codec SDK 13.1 (`libnvcuvid.so.1`, `libnvidia-encode.so.1`) keeping NV12 surfaces 100% in VRAM.

### 3. Streaming Raw Recording (`phoenix record`) & Linear Mipmaps (`phoenix mipgen`)

- **`phoenix record` (`src/phx_cli/record_cmd.mojo` + `src/phx_dsp/raw_ingest.mojo`):** Reads `RGBA8`/`BGRA8`/`RGB24`/`NV12` frames from `stdin` or named pipes in O(1) RAM (single reused staging buffer), converts on hybrid-core CPU SIMD or directly into NVENC VRAM via CUDA (`--hw --gpu`), optionally muxes a concurrent raw PCM F32/S16 → Opus audio track (auto-resampling non-48 kHz streams with `phx_audio.PolyphaseResampler`), and finalizes a valid Faststart MP4 (`moov < mdat`) cleanly on EOF, `SIGINT`, or `SIGTERM`.
- **`phoenix mipgen` (`src/phx_dsp/mipgen.mojo` + `src/phx_io/png.mojo`):** Decodes/encodes standard PNGs in pure Mojo (full RFC 1950/1951 Inflate including dynamic Huffman), converts sRGB textures once via exact IEC 61966-2-1 LUT into linear `Float32`, generates full separable Lanczos3/Bilinear mipmap chains across the hybrid thread pool (conserving linear energy to `-0.000018%`), supports `--normal-map` unit-length renormalization and `--premultiply-alpha`, and outputs PNG sequences and/or 64-byte-aligned `.phxmip` GPU binary chains.

### 4. Hardened Containers & Async / Zero-Copy Pipelines

- **Containers (`phx_io`):** Full ISOBMFF/MP4 & fragmented CMAF demuxer + single-pass Faststart muxer/remuxer (preserving B-frame `ctts` offsets), clean-room **Matroska/WebM (`EBML`)** demuxer & muxer (`MP4 ↔ MKV/WebM`), `AV1/AV2 OBU`/`av1C`, `IVF`, `Y4M`, `WAV`, `PNG`, and `.phxmip`.
- **Pipelines (`phx_cli`):** Zero-copy VRAM hardware transcoding (`NVDEC → CUDA NV12 → NVENC H.264/HEVC`), decoupled multi-threaded ring-buffer software transcoding (`dav1d`/`OpenH264` + filter thread → `PhxRingQueue` → `SVT-AV1`), and 13 automated test gates including 198 fuzz vectors and 18 `ffmpeg -v error` interop checks.
