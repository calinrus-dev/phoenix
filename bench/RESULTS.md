# Phoenix vs. FFmpeg n9.1 Benchmark Results

All benchmarks compare the compiled native `phoenix` Mojo 1.2 binary (`-O3 --Werror`, zero handwritten assembly) against system **`ffmpeg version n9.1`** (GCC 16, LTO, NASM AVX2 `libswscale`, `libzimg`/`zscale`, `libavfilter`, `libdav1d`, `libsvtav1`, `libx264`, `h264_cuvid`, `h264_nvenc`).

## Hardware & Protocol

- **CPU:** Intel Core i7-12700H (Alder Lake hybrid: 6 P-cores / 12T + 8 E-cores / 8T = 20 logical CPUs, AVX2/FMA)
- **GPU:** NVIDIA GeForce RTX 3070 Ti Laptop GPU (Ampere SM 8.6, 46 SMs, 8 GiB GDDR6X, CUDA Driver + NVRTC JIT, Vulkan 1.4.357, NVDEC/NVENC SDK 13.1)
- **Storage:** Warm `/dev/shm` `tmpfs` (eliminates disk variance)
- **Timing:** 1 warmup run + 5 timed iterations (10 for probe, 3 for end-to-end transcode), reporting median end-to-end CLI wall-clock time including startup and I/O
- **Hybrid-Core Fairness:** Single-thread (`1T`) runs pin **both** `phoenix -t 1` and `ffmpeg -threads 1 -filter_threads 1 -filter_complex_threads 1` to P-core 0 (`taskset -c 0`). Multi-thread (`MT`) runs unpinned across all 20 logical CPUs.
- **Correctness Gate:** Every output is verified against FFmpeg (`MAE`, `PSNR dB`, `LUFS` delta, sample `MAE`, and `ffmpeg -v error` decode checks).
- **Reproduce:** `pixi run bench` (`bench/run_bench.py`, raw JSON saved to [`bench/results.json`](results.json)).

## Summary Table (v0.4 Verified)

| Workload | Mode | Phoenix v0.4 (Mojo 1.2) | Baseline (`ffmpeg n9.1` / CPU) | Speedup | Verified Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 1080p 30f `YUV420p -> RGB24`** (BT.709 Limited, MPEG-2 Left bilinear) | `1T` / `MT` | **142.5 ms** / **115.8 ms** | `218.1 ms` / `138.9 ms` (`zscale`) · `258.8 ms` / `154.2 ms` (`sws`) | **1.53x–1.82x** (`1T`) · **1.20x–1.33x** (`MT`) | `MAE = 0.024 LSB`, **63.71 dB** PSNR vs `zscale` |
| **2. 1080p 60f Fused `crop -> rgb -> grade+gamma -> Lanczos3 960x540 -> yuv420`** | `1T` / `MT` | `432.9 ms` / **248.5 ms** | `422.6 ms` / `260.4 ms` (`zscale+lutrgb`) | `0.98x` / **1.05x** | `MAE = 0.183 LSB`, **48.67 dB** PSNR vs `zscale+lutrgb` |
| **2B. 1080p 60f L1-Strip Fused `crop(1600x900) -> rgb -> grade+gamma -> yuv420`** | `1T` / `MT` | **327.8 ms** / **176.0 ms** | `372.4 ms` / `285.1 ms` (`zscale+lutrgb`) | **1.14x** / **1.62x** | `MAE = 0.145 LSB`, **47.90 dB** PSNR vs `zscale+lutrgb` |
| **3. 300s 48 kHz Stereo F32 Audio** (`gain + 3-band Float64 EQ + width + BS.1770-4 LUFS`) | `1T` | **204.2 ms** (`1,469x RT`) | `1,367.7 ms` (`219x RT`) | **6.70x** faster | **0.043 LU** delta (`-28.36` vs `-28.40`), `MAE = 4e-6` |
| **4. ISOBMFF/MP4 Container Probe (`--json`)** | `1T` | **16.71 ms** | `75.35 ms` (`ffprobe`) | **4.51x** faster | Exact brand, duration, tracks, codecs |
| **5. Lossless MP4 Faststart Remux** (10s 720p H.264 B-frames + AAC) | `1T` | **13.61 ms** | `50.27 ms` (`-c copy -movflags +faststart`) | **3.69x** faster | `ffmpeg -v error` 0 errors, exact packet count, `moov` < `mdat` |
| **6A. CUDA/NVRTC GPU VRAM Fused Lanczos3 + Grade** (1080p 60f) | `CUDA VRAM` / `PCIe` | **20.11 ms** (`2,983 fps`) / **46.00 ms** (`1,304 fps`) | `140.17 ms` (Phoenix 20T CPU AVX2) | **6.97x** / **3.05x** vs 20T CPU | `MAE_rgb = 0.376 LSB`, `MAE_y = 0.061 LSB`, `kDLCUDA` |
| **6B. CUDA/NVRTC GPU VRAM Fused Grade + Gamma** (1080p 60f) | `CUDA VRAM` | **5.91 ms** (`10,146 fps`) | `140.17 ms` (Phoenix 20T CPU AVX2) | **23.7x** (`21.0 Gpix/s`) | Sub-LSB match vs CPU AVX2 |
| **6C. Portable Vulkan Compute SPIR-V VRAM** (1080p 60f Lanczos3 / Grade) | `Vulkan VRAM` | **42.71 ms** (`1,405 fps`) / **11.04 ms** (`5,434 fps`) | `140.17 ms` (Phoenix 20T CPU AVX2) | **3.28x** / **12.7x** vs 20T CPU | **`MAE_y = 0.0604 LSB`** (portable cross-vendor) |
| **7. Short-Clip Software AV1 Transcode** (720p 90f AV1 MP4 → 640×360 Lanczos3+Grade → AV1 MP4) | `Async MT` / `GPU` | `455.5 ms` / `721.3 ms` | `298.3 ms` (`ffmpeg libsvtav1 + zscale`) | `0.65x` / `0.42x` *(see honest note)* | `ffmpeg -v error` 0 errors, valid `av1C` + Faststart |
| **8. Zero-Copy RTX VRAM HW Transcode** (1080p 120f H.264 → 720p Lanczos3+Grade → H.264 Faststart MP4) | `NVDEC+CUDA+NVENC` | **647.6 ms** (`185 fps`) | `1,299.0 ms` (`ff cuvid+zscale+lutrgb+nvenc`) · `984.6 ms` (`ff x264`) | **2.01x** vs `ff HW` · **1.52x** vs `ff CPU` | `ffmpeg -v error` 0 errors, `zero_copy_vram=yes`, `moov < mdat` |

### Additional Standalone v0.4 Verification

- **`phoenix mipgen` (2048×2048 RGBA8 → 12-level Linear-Space sRGB→Linear Lanczos3 `.phxmip`):** **`467.9 ms`** (`11.95 Mpix/s`), linear luminance energy drift **`-0.000018%`** on a worst-case 1 px black/white checkerboard (vs `-57%` luminance loss from naive gamma-space box filtering).

## Engineering Notes & Honest Limits

- **Zero-Copy RTX Hardware Transcode (`Bench 8`, `2.01x` vs `ffmpeg`):** Phoenix keeps every video frame strictly inside RTX GDDR6X VRAM from `NVDEC` (`cuvidMapVideoFrame64`) through fused 2-pass CUDA NV12 `Lanczos3 + 3×4 Affine Grade + Gamma` straight into `NVENC`'s registered CUDA input surface, writing a single-pass Faststart MP4. By contrast, `ffmpeg`'s `h264_cuvid + zscale + lutrgb + h264_nvenc` path bounces frames across PCIe to CPU RAM for custom grading/Lanczos and writes a two-pass `+faststart` MP4.
- **Portable Vulkan Compute (`Bench 6C`, `3.28x–12.7x` vs 20T CPU):** Runs embedded SPIR-V 1.3 shaders into `DEVICE_LOCAL` VRAM with a single `vkCmdCopyBuffer` DMA to `HOST_CACHED` staging, achieving **`MAE_y = 0.0604 LSB`** parity with CPU AVX2 and zero vendor lock-in.
- **Honest Short-Clip Software AV1 Transcode Gap (`Bench 7`, 90 frames = 3s):** Even with the v0.4 decoupled ring-buffer stage thread (`dav1d` + filter running ahead of `SVT-AV1` initialization), `ffmpeg` still leads (`298.3 ms` vs `455.5 ms`) on this 3-second software AV1 clip because `execute_fused_yuv420_pipeline` currently recomputes 1D Lanczos3 weight tables per frame rather than caching them across the stream, and GPU CLI invocations pay ~235 ms one-time CUDA context startup per process. Caching `ResamplePlan1D` per pipeline instance is tracked directly in v0.5.
- **Single-Pass Faststart Remux (`3.69x`):** `ffmpeg -movflags +faststart` writes the output file once and performs a second pass to relocate `moov` before `mdat`. Phoenix computes `moov` offsets in memory over `mmap` and writes `ftyp -> moov -> mdat` in one sequential pass.
