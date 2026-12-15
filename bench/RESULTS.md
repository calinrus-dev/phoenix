# Phoenix vs. FFmpeg n9.1 Benchmark Results

All benchmarks compare the compiled native `phoenix` Mojo 1.2 binary (`-O3 --Werror`, zero handwritten assembly) against system **`ffmpeg version n9.1`** (GCC 16, LTO, NASM AVX2 `libswscale`, `libzimg`/`zscale`, `libavfilter`).

## Hardware & Protocol

- **CPU:** Intel Core i7-12700H (Alder Lake hybrid: 6 P-cores / 12T + 8 E-cores / 8T = 20 logical CPUs, AVX2/FMA)
- **Storage:** Warm `/dev/shm` `tmpfs` (eliminates disk variance)
- **Timing:** 1 warmup run + 5 timed iterations (10 for probe), reporting median wall-clock end-to-end CLI latency including startup and I/O
- **Hybrid-Core Fairness:** Single-thread (`1T`) benchmarks pin **both** `phoenix -t 1` and `ffmpeg -threads 1 -filter_threads 1 -filter_complex_threads 1` to P-core 0 (`taskset -c 0`) to prevent Linux E-core vs. P-core scheduling jitter. Multi-thread (`MT`) runs unpinned across all 20 logical CPUs.
- **Correctness Gate:** Every output is numerically verified against FFmpeg (`MAE`, `PSNR dB`, `LUFS` delta, sample `MAE`).
- **Reproduce:** `pixi run bench` (`bench/run_bench.py`, raw JSON saved to `bench/results.json`).

## Summary Table

| Workload | Mode | Phoenix (Mojo 1.2) | FFmpeg n9.1 Baseline | Speedup | Verified Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 1080p 30f `YUV420p -> RGB24`** (BT.709 Limited, MPEG-2 Left bilinear) | `1T` | **126.8 ms** (`237 fps`) | `258.5 ms` (`swscale`) / `233.2 ms` (`zscale`) | **2.04x** vs `sws` / **1.84x** vs `zscale` | `MAE = 0.024 LSB`, **63.71 dB** PSNR vs `zscale` |
| **1. 1080p 30f `YUV420p -> RGB24`** | `MT` | **148.5 ms** (`202 fps`) | `146.7 ms` (`swscale`) / `146.5 ms` (`zscale`) | **0.99x** (tmpfs write-bound parity) | `MAE = 0.024 LSB`, **63.71 dB** PSNR vs `zscale` |
| **2. 1080p 60f Fused `crop -> rgb -> grade+gamma -> Lanczos3 960x540 -> yuv420`** | `MT` | **184.0 ms** (`326 fps`) | `191.3 ms` (`sws+lutrgb`) / `283.5 ms` (`zscale+lutrgb`) | **1.04x** vs `sws` / **1.54x** vs `zscale` | `MAE = 0.183 LSB`, **48.67 dB** PSNR vs `zscale+lutrgb` |
| **2. Same Lanczos3 pipeline** | `1T` | `558.0 ms` (`108 fps`) | `405.8 ms` (`sws+lutrgb`) / `424.9 ms` (`zscale+lutrgb`) | `0.73x` vs `sws` / `0.76x` vs `zscale` | `MAE = 0.183 LSB`, **48.67 dB** PSNR vs `zscale+lutrgb` |
| **2B. 1080p 60f L1-Strip Fused `crop(1600x900) -> rgb -> grade+gamma -> yuv420`** | `1T` | **329.6 ms** (`182 fps`) | `380.5 ms` (`zscale+lutrgb`) | **1.15x** vs `zscale+lutrgb` | `MAE = 0.145 LSB`, **47.90 dB** PSNR vs `zscale+lutrgb` |
| **2B. Same L1-Strip Color Grade** | `MT` | **197.9 ms** (`303 fps`) | `279.4 ms` (`zscale+lutrgb`) | **1.41x** vs `zscale+lutrgb` | `MAE = 0.145 LSB`, **47.90 dB** PSNR vs `zscale+lutrgb` |
| **3. 300s 48 kHz Stereo F32 Audio** (`gain + 3-band Float64 EQ + width + BS.1770-4 LUFS`) | `1T` | **208.0 ms** (`1,442x RT`) | `1,386.8 ms` (`216x RT`) | **6.67x** faster | **0.046 LU** delta (`-28.35` vs `-28.40` LUFS), `MAE = 4.1e-6` |
| **4. ISOBMFF/MP4 Container Probe (`--json`)** | `1T` | **21.90 ms** | `77.22 ms` (`ffprobe`) | **3.53x** faster | Exact brand, duration, tracks, codecs, sample counts |

## Analysis & Honest Limits

1. **Where Phoenix Wins Today:**
   - **Single-pass Audio DSP (`6.67x`):** Fusing gain, three cascaded `Float64` Transposed Direct Form II biquads (`SIMD[float64, 2]`), stereo Mid/Side width, and ITU-R BS.1770-4 K-weighted loudness metering into one zero-copy `mmap` pass eliminates 5 intermediate `libavfilter` audio frame allocations and hits `1,442x` realtime on one core.
   - **Overflow-Proof `Int16` SIMD Color Conversion (`2.04x` 1T vs `swscale`, `1.84x` 1T vs `zscale`):** Pure Mojo `Q6/Q7 -> Q5` SIMD (`width=16`) matches `libzimg`/`zscale` at **63.71 dB PSNR** (`MAE = 0.024 LSB`) with zero assembly files. On `MT`, writing `186 MB` of raw RGB24 to `tmpfs` saturates memory write bandwidth (`~1.25 GB/s`), bringing both tools to parity (`148 ms` vs `146 ms`).
   - **L1-Strip Fused Color Grading (`1.15x` 1T / `1.41x` MT vs `zscale+lutrgb`) & Multi-Core Lanczos3 (`1.54x` MT vs `zscale+lutrgb`):** Zero-copy `crop`, collapsed `AffineRgb3x4`, register-resident AVX2 Chebyshev `x^gamma`, and dynamic atomic strip stealing avoid intermediate full-frame buffers and hybrid-core barrier stalls.
   - **Container Probing (`3.53x` vs `ffprobe`):** Zero-copy `mmap` box parsing avoids FFmpeg's codec/format registry startup overhead.

2. **Known v0.1 Bottleneck (Tracked for v0.2):**
   - **Single-Thread Lanczos3 Horizontal FIR (`0.73x` vs `swscale`, `0.76x` vs `zscale`):** Our v0.1 horizontal Lanczos3 computes 12-tap `Float32` dot products one output pixel at a time using `.reduce_add()` shuffles, whereas `libswscale` and `libzimg` use hand-tuned `Int16` `vpmaddwd` horizontal blocks over 4–8 pixels simultaneously. Replacing the scalar-output horizontal reduction with a transposed 4-pixel `Int16` AVX2 block kernel is the primary v0.2 CPU optimization target.
   - **Note on `swscale` Bench 1 PSNR (`32.26 dB`):** `zscale` is the exact ITU-R BT.709 Limited MPEG-2 Left-sited reference (`63.71 dB` match); `swscale`'s `scale=` filter applies different chroma phase/matrix defaults on untagged Y4M inputs.
