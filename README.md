# Phoenix

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

A clean-room, data-oriented multimedia engine written in **Mojo 1.2** with a strict C11 platform layer.

Phoenix targets the architectural ceilings of legacy C/assembly media pipelines — replacing handwritten multi-ISA assembly, untyped string filtergraphs, hidden PCIe copies, and multi-pass DRAM frame bouncing with a single typed Mojo SIMD codebase, algebraic graph fusion, zero-copy memory contracts, and 2030-ready media/AI primitives.

> [!NOTE]
> Phoenix v0.1 is a working foundation (containers, typed DAG compiler, fused SIMD video/audio engines, CLI, and verified benchmarks against `ffmpeg n9.1`). It is **not** a drop-in replacement for FFmpeg's 400+ codecs. See the [Roadmap](docs/ROADMAP.md) for what ships today and what comes next.

## Highlights

- **Single Typed Language, Zero Assembly Files:** Overflow-proof `Int16` (`Q6/Q7 -> Q5`) and `Float32` FMA SIMD kernels written purely in Mojo 1.2.0 (`--Werror`), matching `libzimg`/`zscale` BT.709 Limited MPEG-2 Left chroma conversion at **63.71 dB PSNR** (`MAE = 0.024 LSB`).
- **Zero-Intermediate-Frame Fusion:** Consecutive linear RGB ops collapse algebraically into one `3x4` affine matrix, even-aligned crops fold into zero-copy plane pointer views, non-linear gamma runs as a register-resident AVX2 Chebyshev polynomial, and Bilinear/Lanczos3 scaling streams through a persistent per-worker sliding-window ring buffer (`0 B` intermediate full-frame allocations).
- **Hybrid-Core Atomic Strip Scheduling:** A ~350-line strict C11 PAL (`pal/phx_pal.c`, ASan/UBSan verified) runs a persistent `N - 1` worker pool (caller = worker 0) with dynamic atomic grain stealing tuned for asymmetric P+E CPUs (Alder Lake / Apple Silicon), plus safe `mmap`/pipe I/O and 4 MiB chunked writers.
- **Human-First Typed Pipelines (`|>` & `.phx`):** Strict left-to-right pipeline expressions and multi-output `.phx` DAG scripts with compile-style error diagnostics (rejects RGB ops on raw YUV, odd `4:2:0` crops, and implicit `HostLinear` <-> `DeviceGPU` transfers) and `--explain` memory-budget inspection.
- **2030 Media & AI Contracts Built In:** Exact `Rational64` with `Int128` overflow-safe rescaling, mandatory 6-field `VideoFormat` colorimetry, atomic-refcounted Copy-on-Write 64B buffers, strict per-plane **DLPack v1.0** (`DLManagedTensorVersioned`) zero-copy tensor export, generic `SideData` bags (ICC, HDR10+, C2PA), and **Media over QUIC (MoQ)**-ready `Packet` framing (`group_id`, `object_id`, discardability).

## Measured Benchmarks vs. FFmpeg n9.1

Measured on an Intel Core i7-12700H (6P+8E, 20T) over warm `/dev/shm` `tmpfs` (median of 5 runs, `1T` pinned to P-core 0 for both tools). Full methodology, ranges, and honest limits in [`bench/RESULTS.md`](bench/RESULTS.md).

| Workload | Mode | Phoenix | FFmpeg n9.1 | Speedup | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1080p 30f `YUV420p -> RGB24` (BT.709) | `1T` | **126.8 ms** | `258.5 ms` (`sws`) / `233.2 ms` (`zscale`) | **2.04x** / **1.84x** | **63.71 dB** PSNR (`MAE 0.024 LSB` vs `zscale`) |
| 1080p 60f Fused `crop -> rgb -> grade+gamma -> yuv420` | `MT` | **197.9 ms** | `279.4 ms` (`zscale+lutrgb`) | **1.41x** | **47.90 dB** PSNR (`MAE 0.145 LSB`) |
| 1080p 60f Fused `crop -> rgb -> grade+gamma -> Lanczos3 -> yuv420` | `MT` | **184.0 ms** | `191.3 ms` (`sws`) / `283.5 ms` (`zscale`) | **1.04x** / **1.54x** | **48.67 dB** PSNR (`MAE 0.183 LSB` vs `zscale`) |
| 300s 48 kHz Stereo F32 (`gain + 3-band Float64 EQ + width + BS.1770-4 LUFS`) | `1T` | **208.0 ms** (`1,442x RT`) | `1,386.8 ms` (`216x RT`) | **6.67x** | **0.046 LU** delta, `MAE 4.1e-6` |
| ISOBMFF/MP4 Container Probe (`--json`) | `1T` | **21.90 ms** | `77.22 ms` (`ffprobe`) | **3.53x** | Exact brand, duration, tracks, codecs |

## Ergonomics: Phoenix vs. FFmpeg

**FFmpeg (`zscale` + `lutrgb`):**
```bash
ffmpeg -i input.y4m -vf "crop=1600:900:160:90,zscale=min=709:rin=limited:cin=left:f=bilinear,format=gbrp,lutrgb='r=255*pow(clip(((val/255)*1.15+0.02-0.5)*1.08+0.5,0,1),0.92):g=255*pow(clip(((val/255)*1.15+0.02-0.5)*1.08+0.5,0,1),0.92):b=255*pow(clip(((val/255)*1.15+0.02-0.5)*1.08+0.5,0,1),0.92)',zscale=w=960:h=540:f=lanczos:m=709:r=limited,format=yuv420p" out.y4m
```

**Phoenix (`-p` with `--explain`):**
```bash
phoenix run input.y4m -o out.y4m --explain \
  -p "crop(x=160, y=90, w=1600, h=900) |> to_rgb(matrix=bt709, range=limited) |> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92) |> scale(960x540, filter=lanczos3) |> to_yuv420(matrix=bt709, range=limited)"
```

Multi-output declarative `.phx` DAG ([`examples/video_master_and_preview.phx`](examples/video_master_and_preview.phx)):
```phx
in src = file("input.y4m")

let graded = src
  |> crop(x=160, y=90, w=1600, h=900)
  |> to_rgb(matrix=bt709, range=limited)
  |> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92)

out master  = graded |> scale(1280x720, filter=lanczos3) |> to_yuv420(matrix=bt709, range=limited) |> write("master_720p.y4m")
out preview = graded |> scale(640x360,  filter=bilinear) |> to_yuv420(matrix=bt709, range=limited) |> write("preview_360p.y4m")
```

## Standalone Packages

Each library compiles and passes tests in an isolated include tree (`pixi run test-standalone`):

| Package | Path | Internal Dependencies | Provides |
| :--- | :--- | :--- | :--- |
| `phx_core` | [`src/phx_core/`](src/phx_core/) | — *(wraps `pal/`)* | `Rational64` (`Int128`), 6-field `VideoFormat`, `AudioFormat`, CoW `BufferRef`, `VideoFrame`/`AudioFrame`, per-plane DLPack v1.0, `SideData`, MoQ `Packet`. |
| `phx_io` | [`src/phx_io/`](src/phx_io/) | `phx_core` | Bounds-checked `BitReader`/`BitWriter` (Exp-Golomb, LEB128), zero-copy `Y4M`, `WAV` (PCM16/F32), `IVF` read/write, recursive `ISOBMFF/MP4` box & track probe. |
| `phx_dsp` | [`src/phx_dsp/`](src/phx_dsp/) | `phx_core` | Overflow-proof `Int16`/F32 SIMD YUV<->RGB, AVX2 Chebyshev gamma, sliding-window Bilinear/Lanczos3 ring-buffer resampler, `Float64` Biquad EQ & ITU-R BS.1770-4 LUFS. |
| `phx_graph` | [`src/phx_graph/`](src/phx_graph/) | `phx_core`, `phx_dsp` | Typed DAG IR, `\|>` & `.phx` parser, color/chroma/memory-domain validator, algebraic optimizer, `--explain` & Graphviz DOT output. |
| `phx_cli` | [`src/phx_cli/`](src/phx_cli/) | `phx_core`, `phx_io`, `phx_dsp`, `phx_graph` | Native CLI binary (`probe`, `run`, `graph`, `bench`). |

## Quick Start

Requires [Pixi](https://pixi.sh/) (installs Mojo 1.2, Clang, LLD, and Python automatically):

```bash
pixi install
pixi run test        # Hygiene, C11 PAL ASan/UBSan, standalone isolation, unit & CLI suites
pixi run build       # Builds native ./build/phoenix
./build/phoenix --help
./build/phoenix bench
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
