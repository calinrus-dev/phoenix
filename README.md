# Phoenix

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CI](https://github.com/calinrus-dev/phoenix/actions/workflows/ci.yml/badge.svg)](https://github.com/calinrus-dev/phoenix/actions/workflows/ci.yml)

A clean-room, data-oriented multimedia engine and standalone library suite written in **Mojo 1.2** with a strict C11 platform layer, clean-room bitstream codecs, runtime-loaded GPU compute (**CUDA/NVRTC + portable Vulkan Compute SPIR-V**), and zero-copy hardware transcoding (**NVDEC/NVENC**).

Phoenix replaces handwritten multi-ISA assembly, untyped string filtergraphs, hidden PCIe transfers, and multi-pass DRAM frame bouncing with a single typed Mojo SIMD codebase, a **100% freestanding zero-PAL audio DSP library (`phx_audio`)**, streaming raw capture (`phoenix record`), linear-space GPU texture mipmap generation (`phoenix mipgen`), algebraic graph fusion, end-to-end AV1/H.264/HEVC/Opus/FLAC transcoding, and hardened container parsers (`MP4/CMAF`, `Matroska/WebM`, `IVF`, `Y4M`, `WAV`, `PNG`).

> [!NOTE]
> **Phoenix v0.4** ships:
> - **Freestanding zero-PAL `phx_audio` package** (pure Mojo `std.math`/SIMD, zero `libphoenix_pal.a`, zero CUDA/OS I/O) with SIMD polyphase streaming resampler (`44.1 kHz ↔ 48 kHz`), ITU-R BS.1770-4 4x True-Peak Limiter, constant-power stereo panner + distance/occlusion LPF, and in-memory WAV PCM16/F32 codec — packaged as `.mojoc`, compiler-independent source tarballs, and relocatable CLI+PAL bundles (`pixi run dist`).
> - **Streaming raw recorder (`phoenix record`)** from `stdin`/pipe (`RGBA8`/`BGRA8`/`RGB24`/`NV12` + optional raw PCM → Opus) to Faststart MP4 in O(1) RAM with clean `SIGINT`/`SIGTERM` container finalization.
> - **Linear-space texture mipmap generator (`phoenix mipgen`)** with IEC 61966-2-1 sRGB↔linear Lanczos3 filtering (`-0.000018%` energy drift across 12 levels), tangent-space normal-map unit-length renormalization, pure-Mojo PNG codec, and 64B-aligned `.phxmip` output.
> - **Zero-copy RTX VRAM transcoding (`NVDEC → CUDA NV12 Lanczos3+Grade → NVENC H.264/HEVC`)** (**2.01x** faster than `ffmpeg cuvid+zscale+lutrgb+nvenc` on 1080p 120f), **portable cross-vendor Vulkan 1.1+ Compute SPIR-V** (`1,405 FPS` Lanczos3, `5,434 FPS` Grade, `MAE_y = 0.0604 LSB`), decoupled async ring-buffer transcode queues, Matroska/WebM (`EBML`), and 24-bit `libFLAC` — with zero `libav*` linkage.

## Highlights

- **Freestanding Zero-PAL Audio Library (`phx_audio`) & Consumable Distribution (`pixi run dist`):** Compiles in strict isolation via `mojo precompile --Werror` with zero OS/PAL/CUDA linkage — consumable directly by freestanding game/audio engines via `dist/packages/phx_audio.mojoc` or the version-independent `dist/phoenix-libs-src-*.tar.gz`, verified out-of-tree in `tests/test_external_consumer.py`.
- **Streaming Raw Frame Recorder (`phoenix record`):** Encodes raw `RGBA8` / `BGRA8` / `RGB24` / `NV12` video frames from `stdin` or named pipes (with optional raw PCM F32/S16 → Opus audio resampled via `phx_audio.PolyphaseResampler`) into web-ready Faststart MP4 (`moov < mdat`) in O(1) RAM, with CUDA/NVENC hardware acceleration (`--hw --gpu`) and async-signal-safe `SIGINT`/`SIGTERM` shutdown.
- **Physically Accurate GPU Texture Mipmaps (`phoenix mipgen`):** Clean-room pure-Mojo PNG decoder/encoder (full RFC 1950/1951 Inflate) + separable Lanczos3/Bilinear downsampling in linear `Float32` space (preserving linear luminance energy on high-contrast textures), `--normal-map` unit-length renormalization, and GPU-ready 64B-aligned `.phxmip` containers.
- **Dual GPU Compute Backends (`CUDA/NVRTC` + Portable `Vulkan Compute SPIR-V`) & Zero-Copy `NVDEC/NVENC`:** Both GPU backends load at runtime via `dlopen` (zero link-time GPU dependency on CPU-only hosts). CUDA/NVRTC reaches **2,983 FPS** Lanczos3+Grade & **10,146 FPS** Grade in VRAM with `kDLCUDA` DLPack v1.0; portable Vulkan 1.1+ SPIR-V Compute reaches **1,405 FPS** Lanczos3+Grade & **5,434 FPS** Grade (`MAE_y = 0.0604 LSB`); zero-copy `NVDEC → CUDA → NVENC` transcodes 1080p→720p H.264/HEVC at **185 FPS** end-to-end (**2.01x** faster than `ffmpeg` cuvid+CPU-filter+nvenc).
- **Clean-Room Codecs & Hardened Containers (`phx_io` + `phx_codec`):** BSD-licensed `libdav1d`, `libSvtAv1Enc`, `libopenh264`, `libopus`, and `libFLAC` plus pure-Mojo `avcC`/`hvcC`/`av1C`/`dOps`, ISOBMFF/MP4 & fragmented CMAF, Matroska/WebM (`EBML`), IVF, Y4M, WAV, and PNG. Verified by **198 fuzz/adversarial tests** (`0` crashes, `0` raw tracebacks) and an **18-case `ffmpeg -v error` interop matrix**.

## Measured Benchmarks vs. FFmpeg n9.1

Measured on an Intel Core i7-12700H (6P+8E, 20T) + NVIDIA GeForce RTX 3070 Ti Laptop GPU over warm `/dev/shm` `tmpfs` (`1T` pinned to P-core 0 for both tools). Full methodology, honest short-clip software AV1 transcode gap, and raw JSON in [`bench/RESULTS.md`](bench/RESULTS.md).

| Workload | Mode | Phoenix v0.4 | Baseline (`ffmpeg n9.1` / CPU) | Speedup | Verified Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1080p 30f `YUV420p -> RGB24` (BT.709) | `1T` / `MT` | **142.5 ms** / **115.8 ms** | `218.1 ms` / `138.9 ms` (`zscale`) | **1.53x** / **1.20x** | **63.71 dB** PSNR (`MAE 0.024 LSB` vs `zscale`) |
| 1080p 60f Fused `crop -> rgb -> grade+gamma -> yuv420` | `1T` / `MT` | **327.8 ms** / **176.0 ms** | `372.4 ms` / `285.1 ms` (`zscale+lutrgb`) | **1.14x** / **1.62x** | **47.90 dB** PSNR (`MAE 0.145 LSB`) |
| 1080p 60f Fused `+ Lanczos3 960x540` | `MT` | **248.5 ms** | `260.4 ms` (`zscale+lutrgb`) | **1.05x** | **48.67 dB** PSNR (`MAE 0.183 LSB` vs `zscale`) |
| **CUDA/NVRTC GPU Fused Lanczos3 + Grade** (1080p 60f) | `VRAM` / `PCIe` | **20.11 ms** / **46.00 ms** | `140.17 ms` (Phoenix 20T CPU AVX2) | **6.97x** / **3.05x** | `MAE_rgb 0.38 LSB`, `MAE_y 0.061 LSB`, `kDLCUDA` |
| **CUDA/NVRTC GPU Fused Grade + Gamma** (1080p 60f) | `VRAM` | **5.91 ms** (`10,146 fps`) | `140.17 ms` (Phoenix 20T CPU AVX2) | **23.7x** | Sub-LSB match vs CPU AVX2 |
| **Vulkan Compute SPIR-V Fused Lanczos3 / Grade** (1080p 60f) | `VRAM` | **42.71 ms** / **11.04 ms** | `140.17 ms` (Phoenix 20T CPU AVX2) | **3.28x** / **12.7x** | **`MAE_y = 0.0604 LSB`** (portable cross-vendor) |
| **RTX Zero-Copy VRAM Transcode** (1080p 120f H.264→720p Lanczos3+Grade→H.264) | `NVDEC+CUDA+NVENC` | **647.6 ms** (`185 fps`) | `1,299.0 ms` (`ff cuvid+nvenc`) / `984.6 ms` (`x264`) | **2.01x** / **1.52x** | `ffmpeg -v error` 0 errors, Faststart `moov < mdat` |
| 300s 48 kHz Stereo F32 (`gain + 3xEQ F64 + width + BS.1770-4`) | `1T` | **204.2 ms** (`1,469x RT`) | `1,367.7 ms` (`219x RT`) | **6.70x** | **0.043 LU** delta, `MAE 4e-6` |
| Lossless MP4 Faststart Remux (10s 720p H.264+AAC) | `1T` | **13.61 ms** | `50.27 ms` (`-c copy +faststart`) | **3.69x** | `ffmpeg -v error` 0 errors, `moov` < `mdat` |
| ISOBMFF/MP4 Container Probe (`--json`) | `1T` | **16.71 ms** | `75.35 ms` (`ffprobe`) | **4.51x** | Exact brand, duration, tracks, codecs |

## CLI Usage

```bash
# Discover CPU topology, CUDA/NVRTC GPU, Vulkan Compute GPU, and clean-room codecs
phoenix devices

# Zero-copy RTX VRAM hardware transcode (NVDEC -> CUDA NV12 Lanczos3+Grade -> NVENC H.264/HEVC)
phoenix transcode input.mp4 -o out_720p.mp4 --vcodec h264_nvenc --acodec copy --bitrate 4000k \
  -p "to_rgb(matrix=bt709, range=limited) |> scale(1280x720, filter=lanczos3) |> grade(gain=1.08, gamma=1.05) |> to_yuv420(matrix=bt709, range=limited)"

# Record streaming raw RGBA8/BGRA8/RGB24/NV12 frames from stdin (+ optional PCM audio -> Opus) to Faststart MP4
my_renderer | phoenix record --width 1920 --height 1080 --fps 60 --pix-fmt rgba8 --hw --gpu \
  --audio-in /tmp/audio.pipe --audio-fmt f32 --audio-rate 48000 --audio-ch 2 -o capture.mp4

# Generate linear-space Lanczos3 texture mipmap chains (PNG sequence + GPU-ready .phxmip) or normal maps
phoenix mipgen albedo.png -o albedo_mips --format both --filter lanczos3
phoenix mipgen normal.png -o normal_mips.phxmip --normal-map --format both

# Lossless cross-container remux (MP4 <-> MKV/WebM/IVF) & lossless 24-bit FLAC / Opus audio
phoenix remux clip.mp4 -o clip.mkv
phoenix transcode master.wav -o master.flac --acodec flac
phoenix transcode master.wav -o stream.mp4 --acodec opus --abitrate 128k

# Built-in CPU + CUDA + Vulkan Compute steady-state benchmark
phoenix bench --gpu -n 60
```

## Standalone Packages & Distribution

Every package compiles and passes tests in an isolated include tree (`pixi run test-standalone`, 6/6 packages), and builds into `.mojoc` + compiler-independent source tarballs + relocatable CLI/C-ABI bundles (`pixi run dist`):

| Package | Path | Internal Dependencies | Linkage | Provides |
| :--- | :--- | :--- | :---: | :--- |
| **`phx_audio`** | [`src/phx_audio/`](src/phx_audio/) | **None** | **Zero PAL / Freestanding** | `BiquadCoeffs` (`Float64`), BS.1770-4 LUFS, SIMD `PolyphaseResampler` (`44.1k↔48k`), 4x `TruePeakLimiter`, `ConstantPowerPanner` + `DistanceOcclusionFilter`, in-memory WAV PCM16/F32. |
| `phx_core` | [`src/phx_core/`](src/phx_core/) | — *(wraps `pal/`)* | `libphoenix_pal.a` | `Rational64` (`Int128`), 6-field `VideoFormat`, `AudioFormat`, CoW `BufferRef`, `GpuBufferRef`, `VideoFrame`/`AudioFrame`, per-plane `kDLCPU`/`kDLCUDA` DLPack v1.0, `SideData`, MoQ `Packet`. |
| `phx_io` | [`src/phx_io/`](src/phx_io/) | `phx_audio`, `phx_core` | `libphoenix_pal.a` | `BitReader`/`BitWriter`, `Y4M`, `WAV`, `IVF`, `ISOBMFF/MP4` + CMAF, `Matroska/WebM (EBML)`, `AV1/AV2 OBU` & `av1C`, pure-Mojo `PNG` (RFC 1950/1951 Inflate) & `.phxmip`. |
| `phx_dsp` | [`src/phx_dsp/`](src/phx_dsp/) | `phx_audio`, `phx_core` | `libphoenix_pal.a` | `Int16`/F32 SIMD YUV↔RGB, AVX2 Chebyshev gamma, transposed 8-wide AVX2 Bilinear/Lanczos3, raw `RGBA/BGRA/RGB24/NV12` ingest, linear `mipgen`, CUDA/NVRTC + Vulkan Compute SPIR-V pipelines. |
| `phx_codec` | [`src/phx_codec/`](src/phx_codec/) | `phx_core` | `libphoenix_pal.a` | Clean-room BSD codecs (`dav1d`, `SVT-AV1`, `OpenH264`, `libopus`, `libFLAC`), runtime `NVDEC`/`NVENC`, pure-Mojo `avcC`/`hvcC`/`dOps`. |
| `phx_graph` | [`src/phx_graph/`](src/phx_graph/) | `phx_audio`, `phx_core`, `phx_dsp` | `libphoenix_pal.a` | Typed DAG IR, `\|>` & `.phx` parser, color/chroma/`HostLinear`↔`DeviceGPU` domain validator, algebraic optimizer, `--explain` & DOT output. |
| `phx_cli` | [`src/phx_cli/`](src/phx_cli/) | all | `libphoenix_pal.a` | Native CLI binary (`devices`, `probe`, `validate`, `remux`, `transcode`, `record`, `mipgen`, `run`, `graph`, `bench`). |

## Quick Start

Requires [Pixi](https://pixi.sh/) (installs Mojo 1.2, Clang, LLD, and Python automatically; optional system `pkg-config` libraries `dav1d`, `SvtAv1Enc`, `openh264`, `opus`, `flac` enable clean-room codecs, and runtime `libcuda`/`libnvrtc`/`libvulkan`/`libnvcuvid`/`libnvidia-encode` enable GPU acceleration automatically):

```bash
pixi install
pixi run test            # All 13 gates: hygiene, C11 ASan/UBSan PAL, 6 standalone builds, unit, 198 fuzz, 18 FFmpeg interop, out-of-tree zero-PAL consumer
pixi run build           # Builds native ./build/phoenix
pixi run build-packages  # Precompiles standalone dist/packages/*.mojoc
pixi run dist            # Builds .mojoc packages + source tarball + relocatable CLI/PAL/pkg-config bundle + SHA256SUMS
```

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [RFC-0001: Architectural Debate & Consensus](docs/RFC-0001-CONSENSUS.md)
- [Pipeline & `.phx` Specification](docs/PIPELINE_SPEC.md)
- [GPU & Accelerator Architecture](docs/GPU_ARCHITECTURE.md)
- [Benchmark Report vs. FFmpeg n9.1](bench/RESULTS.md)
- [Roadmap](docs/ROADMAP.md)
- [Contributing](CONTRIBUTING.md) & [Security](SECURITY.md)

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option. Clean-room implementation with zero `libav*` linkage or copyleft code.
