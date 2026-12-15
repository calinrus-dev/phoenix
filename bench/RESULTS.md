# Phoenix vs. FFmpeg n9.1 Benchmark Results

All benchmarks compare the compiled native `phoenix` Mojo 1.2 binary (`-O3 --Werror`, zero handwritten assembly) against system **`ffmpeg version n9.1`** (GCC 16, LTO, NASM AVX2 `libswscale`, `libzimg`/`zscale`, `libavfilter`, `libdav1d`, `libsvtav1`).

## Hardware & Protocol

- **CPU:** Intel Core i7-12700H (Alder Lake hybrid: 6 P-cores / 12T + 8 E-cores / 8T = 20 logical CPUs, AVX2/FMA)
- **GPU:** NVIDIA GeForce RTX 3070 Ti Laptop GPU (Ampere SM 8.6, 46 SMs, 8 GiB GDDR6X, CUDA Driver + NVRTC JIT)
- **Storage:** Warm `/dev/shm` `tmpfs` (eliminates disk variance)
- **Timing:** 1 warmup run + 5 timed iterations (10 for probe, 3 for end-to-end transcode), reporting median end-to-end CLI wall-clock time including startup and I/O
- **Hybrid-Core Fairness:** Single-thread (`1T`) runs pin **both** `phoenix -t 1` and `ffmpeg -threads 1 -filter_threads 1 -filter_complex_threads 1` to P-core 0 (`taskset -c 0`). Multi-thread (`MT`) runs unpinned across all 20 logical CPUs.
- **Correctness Gate:** Every output is verified against FFmpeg (`MAE`, `PSNR dB`, `LUFS` delta, sample `MAE`, and `ffmpeg -v error` decode checks).
- **Reproduce:** `pixi run bench` (`bench/run_bench.py`, raw JSON saved to [`bench/results.json`](results.json)).

## Summary Table

| Workload | Mode | Phoenix v0.3 (Mojo 1.2) | Baseline (`ffmpeg n9.1` / CPU) | Speedup | Verified Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 1080p 30f `YUV420p -> RGB24`** (BT.709 Limited, MPEG-2 Left bilinear) | `1T` | **119.3 ms** (`251 fps`) | `315.7 ms` (`sws`) / `305.4 ms` (`zscale`) | **2.65x** / **2.56x** | `MAE = 0.024 LSB`, **63.71 dB** PSNR vs `zscale` |
| **2. 1080p 60f Fused `crop -> rgb -> grade+gamma -> Lanczos3 960x540 -> yuv420`** | `1T` / `MT` | **447.2 ms** / **283.5 ms** | `521.5 ms` / `334.7 ms` (`zscale+lutrgb`) | **1.17x** / **1.18x** | `MAE = 0.183 LSB`, **48.67 dB** PSNR vs `zscale+lutrgb` |
| **2B. 1080p 60f L1-Strip Fused `crop(1600x900) -> rgb -> grade+gamma -> yuv420`** | `1T` / `MT` | **364.1 ms** / **190.8 ms** | `469.6 ms` / `327.8 ms` (`zscale+lutrgb`) | **1.29x** / **1.72x** | `MAE = 0.145 LSB`, **47.90 dB** PSNR vs `zscale+lutrgb` |
| **3. 300s 48 kHz Stereo F32 Audio** (`gain + 3-band Float64 EQ + width + BS.1770-4 LUFS`) | `1T` | **204.7 ms** (`1,466x RT`) | `1,363.2 ms` (`220x RT`) | **6.66x** faster | **0.041 LU** delta (`-28.36` vs `-28.40`), `MAE = 4.1e-6` |
| **4. ISOBMFF/MP4 Container Probe (`--json`)** | `1T` | **15.68 ms** | `74.51 ms` (`ffprobe`) | **4.75x** faster | Exact brand, duration, tracks, codecs |
| **5. Lossless MP4 Faststart Remux** (10s 720p H.264 B-frames + AAC) | `1T` | **13.17 ms** | `49.53 ms` (`-c copy -movflags +faststart`) | **3.76x** faster | `ffmpeg -v error` 0 errors, exact packet count, `moov` < `mdat` |
| **6A. RTX 3070 Ti GPU VRAM-Resident Fused Lanczos3 + Grade + Gamma** (1080p 60f) | `GPU VRAM` | **19.70 ms** (`3,045 fps`) | `137.75 ms` (Phoenix 20T CPU AVX2) | **6.99x** vs 20T CPU | `MAE_rgb = 0.376 LSB`, `MAE_y = 0.061 LSB`, `kDLCUDA` DLPack v1.0 |
| **6B. RTX 3070 Ti GPU VRAM-Resident Fused Grade + Gamma** (1080p 60f) | `GPU VRAM` | **5.61 ms** (`10,700 fps`) | `137.75 ms` (Phoenix 20T CPU AVX2) | **24.6x** (`22.2 Gpix/s`) | Sub-LSB match vs CPU AVX2 |
| **6C. RTX 3070 Ti GPU PCIe Round-Trip** (`H2D + Lanczos3 + Grade + D2H`, 1080p 60f) | `GPU PCIe` | **45.27 ms** (`1,325 fps`) | `137.75 ms` (Phoenix 20T CPU AVX2) | **3.04x** vs 20T CPU | Sub-LSB match vs CPU AVX2 |
| **7. End-to-End AV1 Transcode** (720p 90f AV1 MP4 -> 640x360 Lanczos3+Grade -> AV1 Faststart MP4) | `MT CPU` / `GPU` | `408.3 ms` / `644.9 ms` | `306.8 ms` (`ffmpeg libsvtav1 + zscale`) | `0.75x` / `0.48x` *(short-clip cold startup)* | `ffmpeg -v error` 0 errors, valid `av1C` + Faststart |

## Engineering Notes & Real Limits

- **RTX 3070 Ti GPU Compute (`6.99x`–`24.6x` over 20T CPU):** Keeping frames in VRAM (`DeviceGPU`) eliminates host DRAM round-trips and drives 1080p fused Lanczos3 + Grade + Gamma at **3,045 FPS** (`19.70 ms` for 60 frames) and fused Grade + Gamma at **10,700 FPS** (`5.61 ms` for 60 frames). Even with full per-frame PCIe H2D+D2H transfers, steady-state throughput reaches **1,325 FPS** (`3.04x` over 20T CPU).
- **Short-Clip Transcode Gap (`Bench 7`, 90 frames = 3s):** Phoenix streams decode -> filter -> encode in **O(1) constant RAM** with an FNV-1a hashed PTX disk cache (shaving ~310 ms off NVRTC JIT startup). On a very short 3-second clip, `ffmpeg` leads (`306.8 ms` vs `408.3 ms` CPU / `644.9 ms` GPU) because: (1) `phoenix` currently drives `dav1d` -> filter -> `SVT-AV1` synchronously on one control loop rather than decoupled async stage queues (planned for v0.4), and (2) GPU CLI invocation pays ~235 ms one-time NVIDIA CUDA driver `cuInit`/`cuDevicePrimaryCtxRetain` cold startup per process, which amortizes away on longer videos or when paired with hardware decode/encode (NVDEC/NVENC or Vulkan Video).
- **Single-Pass Faststart Remux (`3.76x`):** `ffmpeg -movflags +faststart` writes the output file once and performs a second pass to move `moov` before `mdat`. Phoenix computes `moov` offsets in memory over `mmap` and writes `ftyp -> moov -> mdat` in a single sequential pass.
