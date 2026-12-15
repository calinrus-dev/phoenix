# Phoenix

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CI](https://github.com/calinrus-dev/phoenix/actions/workflows/ci.yml/badge.svg)](https://github.com/calinrus-dev/phoenix/actions/workflows/ci.yml)

A clean-room, data-oriented multimedia engine written in **Mojo 1.2** with a strict C11 platform layer, clean-room bitstream codecs, and runtime-compiled GPU compute.

Phoenix replaces handwritten multi-ISA assembly, untyped string filtergraphs, hidden PCIe transfers, and multi-pass DRAM frame bouncing with a single typed Mojo SIMD codebase, algebraic graph fusion, end-to-end AV1/H.264/Opus transcoding, CUDA/NVRTC GPU acceleration with `kDLCUDA` DLPack v1.0, real ISOBMFF/MP4/CMAF container tooling, and hardened parser security.

> [!NOTE]
> Phoenix v0.3 ships end-to-end **O(1)-RAM streaming transcoding** (AV1 via `dav1d`/`SVT-AV1`, H.264 via `OpenH264` + pure-Mojo `avcC`, Opus via `libopus` + `dOps`), **CUDA Driver + NVRTC GPU compute** (`3,045 FPS` 1080p Lanczos3+Grade & `10,700 FPS` 1080p Grade in VRAM on RTX 3070 Ti), Faststart MP4/CMAF/IVF remuxing & validation, 192 fuzz tests, and a 10-case `ffmpeg n9.1` transcode/remux interop matrix — with zero `libav*` linkage. Hardware NVDEC/NVENC + Vulkan Video and async decoupled transcode queues are next on the [Roadmap](docs/ROADMAP.md).

## Highlights

- **Real Clean-Room Transcoding (`phx_codec` + `phoenix transcode`):** Streaming O(1)-RAM decode -> fused CPU AVX2 or GPU filter -> encode -> Faststart MP4/IVF/Y4M/WAV using BSD-licensed libraries (`libdav1d`, `libSvtAv1Enc`, `libopenh264`, `libopus`) plus pure-Mojo H.264 Annex-B ↔ AVCC/`avcC`, AV1/AV2 OBU/`av1C`, and Opus `dOps` builders. Lossless audio passthrough (`--acodec copy`) works out of the box.
- **CUDA Driver + NVRTC GPU Acceleration (`phx_dsp` + `phx_graph`):** Runtime `dlopen` (zero link-time dependency on CPU-only hosts), SM-targeted NVRTC JIT with FNV-1a PTX disk caching, explicit `to_device() |> ... |> to_host()` MemoryDomain validation, and zero-copy **`kDLCUDA` DLPack v1.0** VRAM tensor export (**6.99x–24.6x** faster than 20-thread CPU AVX2 in VRAM; **3.04x** even with full PCIe round-trips; sub-LSB `MAE = 0.06–0.38 LSB` accuracy vs CPU).
- **Real Container & Bitstream Tooling (`phx_io`):** Full ISOBMFF/MP4 & fragmented CMAF demuxer (`stts`, `ctts` v0/v1, `stsc`, `stsz`, `stco`/`co64`, `stss`, `elst`, `moof`/`traf`/`trun`), single-pass web-ready **Faststart MP4 muxer/remuxer** (`3.76x` faster than `ffmpeg -c copy -movflags +faststart`), keyframe-aligned `--trim`, `MP4 <-> IVF`, and deep structural validation (`phoenix validate`).
- **Hardened Against Corrupt & Malicious Media:** Enforces box depth limits, OOM sample-count guards, overflow-safe 64-bit box bounds, and strict LEB128/bitstream bounds. Verified against 192 crafted attack vectors and seeded bit-flip fuzz cases (`0` crashes, `0` raw tracebacks).
- **Single Typed Language, Zero Assembly Files:** Overflow-proof `Int16` (`Q6/Q7 -> Q5`) YUV<->RGB SIMD (`63.71 dB` PSNR vs `zscale`), transposed 8-wide AVX2 horizontal Lanczos3/Bilinear FIR (`1.17x–1.18x` vs `zscale+lutrgb`), register-resident AVX2 Chebyshev gamma, and single-pass `Float64`-state Biquad EQ + ITU-R BS.1770-4 LUFS (`1,466x` realtime, `0.041 LU` delta vs `ffmpeg ebur128`).

## Measured Benchmarks vs. FFmpeg n9.1

Measured on an Intel Core i7-12700H (6P+8E, 20T) + NVIDIA GeForce RTX 3070 Ti Laptop GPU over warm `/dev/shm` `tmpfs` (`1T` pinned to P-core 0 for both tools). Full methodology, honest short-clip transcode analysis, and raw JSON in [`bench/RESULTS.md`](bench/RESULTS.md).

| Workload | Mode | Phoenix v0.3 | Baseline (`ffmpeg n9.1` / CPU) | Speedup | Verified Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1080p 30f `YUV420p -> RGB24` (BT.709) | `1T` | **119.3 ms** | `315.7 ms` (`sws`) / `305.4 ms` (`zscale`) | **2.65x** / **2.56x** | **63.71 dB** PSNR (`MAE 0.024 LSB` vs `zscale`) |
| 1080p 60f Fused `crop -> rgb -> grade+gamma -> yuv420` | `1T` / `MT` | **364.1 ms** / **190.8 ms** | `469.6 ms` / `327.8 ms` (`zscale+lutrgb`) | **1.29x** / **1.72x** | **47.90 dB** PSNR (`MAE 0.145 LSB`) |
| 1080p 60f Fused `+ Lanczos3 960x540` | `1T` / `MT` | **447.2 ms** / **283.5 ms** | `521.5 ms` / `334.7 ms` (`zscale+lutrgb`) | **1.17x** / **1.18x** | **48.67 dB** PSNR (`MAE 0.183 LSB` vs `zscale`) |
| **RTX 3070 Ti GPU Fused Lanczos3 + Grade** (1080p 60f) | `VRAM` / `PCIe` | **19.70 ms** / **45.27 ms** | `137.75 ms` (Phoenix 20T CPU AVX2) | **6.99x** / **3.04x** | `MAE_rgb 0.38 LSB`, `MAE_y 0.06 LSB`, `kDLCUDA` |
| **RTX 3070 Ti GPU Fused Grade + Gamma** (1080p 60f) | `VRAM` | **5.61 ms** (`10,700 fps`) | `137.75 ms` (Phoenix 20T CPU AVX2) | **24.6x** (`22.2 Gpix/s`) | Sub-LSB match vs CPU AVX2 |
| 300s 48 kHz Stereo F32 (`gain + 3xEQ F64 + width + BS.1770-4`) | `1T` | **204.7 ms** (`1,466x RT`) | `1,363.2 ms` (`220x RT`) | **6.66x** | **0.041 LU** delta, `MAE 4.1e-6` |
| Lossless MP4 Faststart Remux (10s 720p H.264+AAC) | `1T` | **13.17 ms** | `49.53 ms` (`-c copy +faststart`) | **3.76x** | `ffmpeg -v error` 0 errors, `moov` < `mdat` |
| ISOBMFF/MP4 Container Probe (`--json`) | `1T` | **15.68 ms** | `74.51 ms` (`ffprobe`) | **4.75x** | Exact brand, duration, tracks, codecs |

## CLI Usage

```bash
# Discover CPU topology, CUDA/NVRTC GPU device, and compiled clean-room codecs
phoenix devices

# Transcode H.264+AAC MP4 -> AV1+AAC Faststart MP4 with RTX GPU Lanczos3 + Grade (lossless audio copy)
phoenix transcode input.mp4 -o av1_720p.mp4 --vcodec av1 --acodec copy --preset 8 --crf 30 --gpu \
  -p "to_rgb(matrix=bt709, range=limited) |> scale(1280x720, filter=lanczos3) |> grade(gain=1.08, gamma=1.05) |> to_yuv420(matrix=bt709, range=limited)"

# Transcode AV1 MP4 -> H.264 Faststart MP4, or WAV <-> Opus Faststart MP4
phoenix transcode av1.mp4 -o h264.mp4 --vcodec h264 --bitrate 2000k
phoenix transcode audio.wav -o audio_opus.mp4 --acodec opus --abitrate 128k
phoenix transcode audio_opus.mp4 -o decoded.wav

# Inspect, validate, and single-pass Faststart remux / trim
phoenix probe clip.mp4 --boxes
phoenix validate clip.mp4
phoenix remux clip.mp4 -o web_faststart.mp4 --trim 1.0..5.0

# Typed left-to-right video & audio pipelines (--gpu optional, --explain for optimizer report)
phoenix run input.y4m -o out.y4m --gpu --explain \
  -p "crop(x=160, y=90, w=1600, h=900) |> to_rgb(matrix=bt709, range=limited) |> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92) |> scale(960x540, filter=lanczos3) |> to_yuv420(matrix=bt709, range=limited)"

# Built-in CPU + RTX GPU VRAM/PCIe micro-benchmark
phoenix bench --gpu -n 60
```

## Standalone Packages

Each library compiles and passes tests in an isolated include tree (`pixi run test-standalone`, 5/5 packages):

| Package | Path | Internal Dependencies | Provides |
| :--- | :--- | :--- | :--- |
| `phx_core` | [`src/phx_core/`](src/phx_core/) | — *(wraps `pal/`)* | `Rational64` (`Int128`), 6-field `VideoFormat`, `AudioFormat`, CoW `BufferRef`, `GpuBufferRef`, `VideoFrame`/`AudioFrame`, per-plane `kDLCPU`/`kDLCUDA` DLPack v1.0, `SideData`, MoQ `Packet`. |
| `phx_io` | [`src/phx_io/`](src/phx_io/) | `phx_core` | Bounds-checked `BitReader`/`BitWriter`, zero-copy `Y4M`, `WAV`, `IVF`, `ISOBMFF/MP4` + CMAF demuxer, Faststart MP4 muxer/remuxer (`av01`/`avc1`/`Opus`), `AV1/AV2 OBU` parser & `av1C` builder. |
| `phx_dsp` | [`src/phx_dsp/`](src/phx_dsp/) | `phx_core` | Overflow-proof `Int16`/F32 SIMD YUV<->RGB, AVX2 Chebyshev gamma, transposed 8-wide AVX2 Bilinear/Lanczos3 resampler, CUDA/NVRTC GPU fused pipeline (`GpuVideoFrame`, `GpuPipelineRunner`), `Float64` Biquad EQ & BS.1770-4 LUFS. |
| `phx_codec` | [`src/phx_codec/`](src/phx_codec/) | `phx_core` | Clean-room BSD codec wrappers (`Av1Decoder`/`Av1Encoder`, `H264Decoder`/`H264Encoder`, `OpusDecoder`/`OpusEncoder`), pure-Mojo H.264 Annex-B ↔ AVCC/`avcC`, and Opus `dOps`. |
| `phx_graph` | [`src/phx_graph/`](src/phx_graph/) | `phx_core`, `phx_dsp` | Typed DAG IR, `\|>` & `.phx` parser, color/chroma/`HostLinear`↔`DeviceGPU` domain validator, algebraic optimizer, `--explain` & Graphviz DOT output. |
| `phx_cli` | [`src/phx_cli/`](src/phx_cli/) | `phx_core`, `phx_io`, `phx_dsp`, `phx_codec`, `phx_graph` | Native CLI binary (`devices`, `probe`, `validate`, `remux`, `transcode`, `run`, `graph`, `bench`). |

## Quick Start

Requires [Pixi](https://pixi.sh/) (installs Mojo 1.2, Clang, LLD, and Python automatically; optional system `pkg-config` libraries `dav1d`, `SvtAv1Enc`, `openh264`, `opus` enable clean-room transcoding, and NVIDIA CUDA Driver + NVRTC enable `--gpu` automatically):

```bash
pixi install
pixi run test        # All 11 gates: hygiene, C11 ASan/UBSan PAL, 5 standalone builds, unit, codec, CLI, 192 fuzz tests, 10 FFmpeg interop cases
pixi run build       # Builds native ./build/phoenix
./build/phoenix devices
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
