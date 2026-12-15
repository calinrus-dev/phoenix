# Phoenix

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CI](https://github.com/calinrus-dev/phoenix/actions/workflows/ci.yml/badge.svg)](https://github.com/calinrus-dev/phoenix/actions/workflows/ci.yml)

A clean-room, data-oriented multimedia engine written in **Mojo 1.2** with a strict C11 platform layer.

Phoenix replaces handwritten multi-ISA assembly, untyped string filtergraphs, hidden PCIe transfers, and multi-pass DRAM frame bouncing with a single typed Mojo SIMD codebase, algebraic graph fusion, real ISOBMFF/MP4/CMAF & AV1/AV2 OBU container tooling, zero-copy memory contracts, and hardened parser security.

> [!NOTE]
> Phoenix v0.2 ships verified container demuxing/remuxing/validation (MP4, fragmented CMAF, IVF, AV1/AV2 OBU, Y4M, WAV), a fused SIMD video/audio graph engine, 192 adversarial fuzz tests, and full `ffmpeg n9.1` interoperability checks. Hardware video decode/encode (Vulkan Video) and optional GPU compute are next on the [Roadmap](docs/ROADMAP.md).

## Highlights

- **Real Container & Bitstream Tooling (`phx_io`):** Full clean-room ISOBMFF/MP4 and fragmented CMAF demuxer (`stts`, `ctts` v0/v1, `stsc`, `stsz`, `stco`/`co64`, `stss`, `elst`, `moof`/`traf`/`trun`), single-pass web-ready **Faststart MP4 remuxer** (`3.86x` faster than `ffmpeg -c copy -movflags +faststart`), keyframe-aligned lossless `--trim`, `MP4 <-> IVF` conversion, and a clean-room **AV1/AV2 OBU parser + `av1C` builder** — verified bit-clean by `ffmpeg -v error` across H.264 (B-frames) + AAC, HEVC (`hvc1`), AV1, and fragmented CMAF.
- **Hardened Against Corrupt & Malicious Media:** Enforces depth limits, OOM sample-count guards, overflow-safe 64-bit box bounds, and strict LEB128/bitstream bounds. Verified against 192 crafted attack vectors, truncations, and seeded bit-flip fuzz cases (`0` crashes, `0` raw tracebacks).
- **Single Typed Language, Zero Assembly Files:** Overflow-proof `Int16` (`Q6/Q7 -> Q5`) YUV<->RGB SIMD (`63.71 dB` PSNR vs `libzimg`/`zscale`), transposed 8-wide AVX2 horizontal Lanczos3/Bilinear FIR (`0.98x` 1T parity with `zscale`), register-resident AVX2 Chebyshev gamma, and single-pass `Float64`-state Biquad EQ + ITU-R BS.1770-4 LUFS (`1,478x` realtime, `0.049 LU` delta vs `ffmpeg ebur128`).
- **Hybrid-Core Atomic Strip Scheduling (`pal/`):** Strict C11 PAL (`-Wall -Wextra -Werror`, ASan/UBSan verified) with a persistent `N - 1` + caller dynamic atomic strip pool tuned for asymmetric P+E CPUs, safe `mmap`/pipe I/O, and 4 MiB chunked writers.
- **2030 Media & AI Contracts Built In:** `Rational64` (`Int128` rescaling), mandatory 6-field `VideoFormat` colorimetry, explicit `MemoryDomain` (`HostLinear`/`DeviceGPU`/`ExternalDMA`) validation, atomic-refcounted CoW 64B buffers, strict per-plane **DLPack v1.0** (`DLManagedTensorVersioned`) export, generic `SideData` bags (ICC, HDR10+, C2PA), and **Media over QUIC (MoQ)** GOP `(group_id, object_id)` packet mapping.

## Measured Benchmarks vs. FFmpeg n9.1

Measured on an Intel Core i7-12700H (6P+8E, 20T) over warm `/dev/shm` `tmpfs` (median of 5 runs, `1T` pinned to P-core 0 for both tools). Full methodology, thermal notes, and raw JSON in [`bench/RESULTS.md`](bench/RESULTS.md).

| Workload | Mode | Phoenix (Mojo 1.2) | FFmpeg n9.1 | Speedup | Verified Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1080p 30f `YUV420p -> RGB24` (BT.709) | `1T` | **118.0 ms** | `247.8 ms` (`sws`) / `220.0 ms` (`zscale`) | **2.10x** / **1.86x** | **63.71 dB** PSNR (`MAE 0.024 LSB` vs `zscale`) |
| 1080p 60f Fused `crop -> rgb -> grade+gamma -> yuv420` | `1T` / `MT` | **333.1 ms** / **169.8 ms** | `376.1 ms` / `267.9 ms` (`zscale+lutrgb`) | **1.13x** / **1.58x** | **47.90 dB** PSNR (`MAE 0.145 LSB`) |
| 1080p 60f Fused `+ Lanczos3 960x540` | `1T` | **433.2 ms** | `407.2 ms` (`sws`) / `423.8 ms` (`zscale`) | **0.94x** / **0.98x** | **48.67 dB** PSNR (`MAE 0.183 LSB` vs `zscale`) |
| 300s 48 kHz Stereo F32 (`gain + 3xEQ F64 + width + BS.1770-4`) | `1T` | **202.9 ms** (`1,478x RT`) | `1,378.8 ms` (`218x RT`) | **6.79x** | **0.049 LU** delta, `MAE 4.1e-6` |
| Lossless MP4 Faststart Remux (10s 720p H.264+AAC) | `1T` | **13.01 ms** | `50.23 ms` (`-c copy +faststart`) | **3.86x** | `ffmpeg -v error` 0 errors, `moov` < `mdat` |
| ISOBMFF/MP4 Container Probe (`--json`) | `1T` | **21.57 ms** | `42.02 ms` (`ffprobe`) | **1.95x** | Exact brand, duration, tracks, codecs |

## CLI Usage

```bash
# Inspect containers, tracks, and full ISOBMFF box tree
phoenix probe clip.mp4 --boxes
phoenix probe clip.mp4 --json

# Deep structural & bitstream validation (MP4/CMAF, AV1/AV2 OBUs, IVF, Y4M, WAV)
phoenix validate clip.mp4

# Single-pass web-ready Faststart MP4 remux, keyframe-snapped lossless trim, or MP4 <-> IVF
phoenix remux clip.mp4 -o web_faststart.mp4
phoenix remux clip.mp4 -o cut.mp4 --trim 1.0..5.0
phoenix remux av1.mp4 -o av1.ivf
phoenix remux av1.ivf -o wrapped_av1.mp4

# Typed left-to-right video & audio pipelines with compile-time diagnostics and --explain
phoenix run input.y4m -o out.y4m --explain \
  -p "crop(x=160, y=90, w=1600, h=900) |> to_rgb(matrix=bt709, range=limited) |> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92) |> scale(960x540, filter=lanczos3) |> to_yuv420(matrix=bt709, range=limited)"

phoenix run master.wav -o out.wav \
  -p "gain(db=-1.5) |> eq_lowshelf(freq=120, gain_db=2.0, q=0.707) |> eq_peak(freq=1000, gain_db=-1.5, q=1.4) |> eq_highshelf(freq=8000, gain_db=1.5, q=0.707) |> width(amount=1.15) |> measure_lufs()"

# Declarative multi-output .phx DAG files
phoenix run examples/video_master_and_preview.phx --explain
```

## Standalone Packages

Each library compiles and passes tests in an isolated include tree (`pixi run test-standalone`):

| Package | Path | Internal Dependencies | Provides |
| :--- | :--- | :--- | :--- |
| `phx_core` | [`src/phx_core/`](src/phx_core/) | — *(wraps `pal/`)* | `Rational64` (`Int128`), 6-field `VideoFormat`, `AudioFormat`, CoW `BufferRef`, `VideoFrame`/`AudioFrame`, per-plane DLPack v1.0, `SideData`, MoQ `Packet`. |
| `phx_io` | [`src/phx_io/`](src/phx_io/) | `phx_core` | Bounds-checked `BitReader`/`BitWriter`, zero-copy `Y4M`, `WAV`, `IVF`, full `ISOBMFF/MP4` + CMAF demuxer, single-pass Faststart MP4 muxer/remuxer, `AV1/AV2 OBU` parser & `av1C` builder. |
| `phx_dsp` | [`src/phx_dsp/`](src/phx_dsp/) | `phx_core` | Overflow-proof `Int16`/F32 SIMD YUV<->RGB, AVX2 Chebyshev gamma, transposed 8-wide AVX2 Bilinear/Lanczos3 ring-buffer resampler, `Float64` Biquad EQ & ITU-R BS.1770-4 LUFS. |
| `phx_graph` | [`src/phx_graph/`](src/phx_graph/) | `phx_core`, `phx_dsp` | Typed DAG IR, `\|>` & `.phx` parser, color/chroma/memory-domain validator, algebraic optimizer, `--explain` & Graphviz DOT output. |
| `phx_cli` | [`src/phx_cli/`](src/phx_cli/) | `phx_core`, `phx_io`, `phx_dsp`, `phx_graph` | Native CLI binary (`probe`, `validate`, `remux`, `run`, `graph`, `bench`). |

## Quick Start

Requires [Pixi](https://pixi.sh/) (installs Mojo 1.2, Clang, LLD, and Python automatically):

```bash
pixi install
pixi run test        # All 10 gates: hygiene, C11 ASan/UBSan PAL, standalone builds, unit, CLI, 192 fuzz tests, FFmpeg interop
pixi run build       # Builds native ./build/phoenix
./build/phoenix --help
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
