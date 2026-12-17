# Phoenix vs. FFmpeg n9.1 Benchmark Results

The [saved run](results.json) used Phoenix built with Mojo 1.2 and FFmpeg n9.1. The table identifies the baseline for each workload. Bench 6 compares Phoenix backends on the same laptop.

## Hardware & Protocol

- **CPU** Intel Core i7-12700H with 20 logical CPUs and AVX2/FMA.
- **GPU** NVIDIA GeForce RTX 3070 Ti Laptop GPU, 8 GiB. CUDA, NVRTC, Vulkan, NVDEC and NVENC were available.
- **Storage** The input files were warm in `/dev/shm` on tmpfs.
- **Timing** The [harness](run_bench.py#L65-L82) runs each command once to warm up, then records five wall times, ten for the probe and three for each transcode. The median includes process startup and I/O. Bench 6 uses [the internal timer](run_bench.py#L544-L560) for a 60-frame workload.
- **CPU affinity** The harness pins the single-thread filters, audio and remux to CPU 0 when `taskset` is available. The probe and multithreaded runs are unpinned.
- **Checks** The harness compares RGB output in Bench 1, the first Y4M frame in Benches 2 and 2B, and audio samples and loudness in Bench 3. The [interop suite](../tests/test_interop.py) checks decoding and container structure on separate fixtures. Successful decoding alone does not measure video quality.
- **Reproduction** Run `pixi run bench` in a fresh checkout. The command replaces `bench/results.json`. Available codecs and devices determine which cases run.

The recorded timings predate the [Stolas worker barrier fix](https://github.com/calinrus-dev/stolas/pull/2). Re-run the same workloads before drawing conclusions about multi-thread throughput with the updated pool.

## Recorded results

| Workload | Mode | Phoenix v0.4 (Mojo 1.2) | Baseline (`ffmpeg n9.1` / CPU) | Baseline time / Phoenix time | Checks |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 1080p 30f `YUV420p -> RGB24`** (BT.709 Limited, MPEG-2 Left bilinear) | `1T` / `MT` | **142.5 ms** / **115.8 ms** | `218.1 ms` / `138.9 ms` (`zscale`) · `258.8 ms` / `154.2 ms` (`sws`) | **1.53x–1.82x** (`1T`) · **1.20x–1.33x** (`MT`) | `MAE = 0.024 LSB`, **63.71 dB** PSNR vs `zscale` |
| **2. 1080p 60f Fused `crop -> rgb -> grade+gamma -> Lanczos3 960x540 -> yuv420`** | `1T` / `MT` | `432.9 ms` / **248.5 ms** | `422.6 ms` / `260.4 ms` (`zscale+lutrgb`) | `0.98x` / **1.05x** | `MAE = 0.183 LSB`, **48.67 dB** PSNR vs `zscale+lutrgb` |
| **2B. 1080p 60f L1-Strip Fused `crop(1600x900) -> rgb -> grade+gamma -> yuv420`** | `1T` / `MT` | **327.8 ms** / **176.0 ms** | `372.4 ms` / `285.1 ms` (`zscale+lutrgb`) | **1.14x** / **1.62x** | `MAE = 0.145 LSB`, **47.90 dB** PSNR vs `zscale+lutrgb` |
| **3. 300s 48 kHz Stereo F32 Audio** (`gain + 3-band Float64 EQ + width + BS.1770-4 LUFS`) | `1T` | **204.2 ms** (`1,469x RT`) | `1,367.7 ms` (`219x RT`) | **6.70x** faster | **0.043 LU** delta (`-28.36` vs `-28.40`), `MAE = 4e-6` |
| **4. ISOBMFF/MP4 Container Probe (`--json`)** | Unpinned | **16.71 ms** | `75.35 ms` (`ffprobe`) | **4.51x** faster | Exact brand, duration, tracks, codecs |
| **5. Lossless MP4 Faststart Remux** (10s 720p H.264 B-frames + AAC) | `1T` | **13.61 ms** | `50.27 ms` (`-c copy -movflags +faststart`) | **3.69x** faster | `ffmpeg -v error` 0 errors, exact packet count, `moov` < `mdat` |
| **6A. CUDA/NVRTC GPU VRAM Fused Lanczos3 + Grade** (1080p 60f) | `CUDA VRAM` / `PCIe` | **20.11 ms** (`2,983 fps`) / **46.00 ms** (`1,304 fps`) | `140.17 ms` (Phoenix 20T CPU AVX2) | **6.97x** / **3.05x** vs 20T CPU | `MAE_rgb = 0.376 LSB`, `MAE_y = 0.061 LSB`, `kDLCUDA` |
| **6B. CUDA/NVRTC GPU VRAM Fused Grade + Gamma** (1080p 60f) | `CUDA VRAM` | **5.91 ms** (`10,146 fps`) | No CPU grade-only timing | — | Sub-LSB match vs CPU AVX2 |
| **6C. Portable Vulkan Compute SPIR-V VRAM** (1080p 60f Lanczos3 / Grade) | `Vulkan VRAM` | **42.71 ms** (`1,405 fps`) / **11.04 ms** (`5,434 fps`) | `140.17 ms` (Phoenix 20T CPU AVX2) | **3.28x** / — vs 20T CPU | **`MAE_y = 0.0604 LSB`** (tested on the listed NVIDIA GPU) |
| **7. Short-Clip Software AV1 Transcode** (720p 90f AV1 MP4 → 640×360 Lanczos3+Grade → AV1 MP4) | `CPU` / `GPU` | `524.48 ms` / `721.31 ms` | `300.72 ms` (`ffmpeg libsvtav1 + zscale`) | `0.57x` / `0.42x` | See interop suite for AV1 cases |
| **8. Zero-Copy RTX VRAM HW Transcode** (1080p 120f H.264 → 720p Lanczos3+Grade → H.264 Faststart MP4) | `NVDEC+CUDA+NVENC` | **647.6 ms** (`185 fps`) | `1,299.0 ms` (`ff cuvid+zscale+lutrgb+nvenc`) · `984.6 ms` (`ff x264`) | **2.01x** vs `ff HW` · **1.52x** vs `ff CPU` | Separate decode check, `zero_copy_vram=yes`, `moov < mdat` |

### Additional Standalone v0.4 Verification

- **`phoenix mipgen` (2048×2048 RGBA8 → 12-level Linear-Space sRGB→Linear Lanczos3 `.phxmip`):** **`467.9 ms`** (`11.95 Mpix/s`), linear luminance energy drift **`-0.000018%`** on a worst-case 1 px black/white checkerboard (vs `-57%` luminance loss from naive gamma-space box filtering).

## Engineering notes and limits

- **RTX transcode (Bench 8).** Phoenix ran decoding, filtering and encoding on the GPU in 647.6 ms. The [FFmpeg command](run_bench.py#L668-L694) used hardware decoding and encoding with CPU filters and took 1,299.0 ms. That comparison includes memory transfers. The run did not measure an all-GPU FFmpeg filter chain.
- **GPU filters (Bench 6).** The CPU reference includes Lanczos3 scaling. The grade-only CUDA and Vulkan timings omit that step. Compare the scaling rows for the same operation. The PCIe row includes transfers.
- **Short AV1 transcode (Bench 7).** The [stored medians](results.json) are 524.48 ms for Phoenix on the CPU, 721.31 ms with GPU filtering and 300.72 ms for FFmpeg. In [both transcode comparisons](run_bench.py#L608-L694), Phoenix scales before grading and FFmpeg grades before scaling. The measurements describe those pipelines and do not isolate filter cost.
- **Single-Pass Faststart Remux (`3.69x`):** `ffmpeg -movflags +faststart` writes the output file once and performs a second pass to relocate `moov` before `mdat`. Phoenix computes `moov` offsets in memory over `mmap` and writes `ftyp -> moov -> mdat` in one sequential pass.
