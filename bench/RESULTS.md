# Phoenix vs. FFmpeg n9.1 Benchmark Results

All benchmarks compare the compiled native `phoenix` Mojo 1.2 binary (`-O3 --Werror`, zero handwritten assembly) against system **`ffmpeg version n9.1`** (GCC 16, LTO, NASM AVX2 `libswscale`, `libzimg`/`zscale`, `libavfilter`).

## Hardware & Protocol

- **CPU:** Intel Core i7-12700H (Alder Lake hybrid: 6 P-cores / 12T + 8 E-cores / 8T = 20 logical CPUs, AVX2/FMA)
- **Storage:** Warm `/dev/shm` `tmpfs` (eliminates disk variance)
- **Timing:** 1 warmup run + 5 timed iterations (10 for probe), reporting median end-to-end CLI wall-clock time including startup and I/O
- **Hybrid-Core Fairness:** Single-thread (`1T`) runs pin **both** `phoenix -t 1` and `ffmpeg -threads 1 -filter_threads 1 -filter_complex_threads 1` to P-core 0 (`taskset -c 0`). Multi-thread (`MT`) runs unpinned across all 20 logical CPUs.
- **Correctness Gate:** Every output is verified against FFmpeg (`MAE`, `PSNR dB`, `LUFS` delta, sample `MAE`, and `ffmpeg -v error` decode checks).
- **Reproduce:** `pixi run bench` (`bench/run_bench.py`, raw JSON saved to [`bench/results.json`](results.json)).

## Summary Table

| Workload | Mode | Phoenix (Mojo 1.2) | FFmpeg n9.1 Baseline | Speedup | Verified Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 1080p 30f `YUV420p -> RGB24`** (BT.709 Limited, MPEG-2 Left bilinear) | `1T` | **118.0 ms** (`254 fps`) | `247.8 ms` (`sws`) / `220.0 ms` (`zscale`) | **2.10x** / **1.86x** | `MAE = 0.024 LSB`, **63.71 dB** PSNR vs `zscale` |
| **1. 1080p 30f `YUV420p -> RGB24`** | `MT` | **149.5 ms** (`201 fps`) | `151.9 ms` (`sws`) / `148.4 ms` (`zscale`) | **1.02x** / **0.99x** *(tmpfs write-bound)* | `MAE = 0.024 LSB`, **63.71 dB** PSNR vs `zscale` |
| **2. 1080p 60f Fused `crop -> rgb -> grade+gamma -> Lanczos3 960x540 -> yuv420`** | `1T` | **433.2 ms** (`139 fps`) | `407.2 ms` (`sws+lutrgb`) / `423.8 ms` (`zscale+lutrgb`) | **0.94x** / **0.98x** *(transposed 8-wide AVX2 FIR)* | `MAE = 0.183 LSB`, **48.67 dB** PSNR vs `zscale+lutrgb` |
| **2. Same Lanczos3 pipeline** *(sustained thermal MT)* | `MT` | `262.8 ms` *(156.5 ms cool)* | `192.2 ms` (`sws`) / `228.3 ms` (`zscale`) | `0.73x–1.24x` / `0.87x–1.76x` *(laptop thermal variance)* | `MAE = 0.183 LSB`, **48.67 dB** PSNR |
| **2B. 1080p 60f L1-Strip Fused `crop(1600x900) -> rgb -> grade+gamma -> yuv420`** | `1T` / `MT` | **333.1 ms** / **169.8 ms** | `376.1 ms` / `267.9 ms` (`zscale+lutrgb`) | **1.13x** / **1.58x** | `MAE = 0.145 LSB`, **47.90 dB** PSNR vs `zscale+lutrgb` |
| **3. 300s 48 kHz Stereo F32 Audio** (`gain + 3-band Float64 EQ + width + BS.1770-4 LUFS`) | `1T` | **202.9 ms** (`1,478x RT`) | `1,378.8 ms` (`218x RT`) | **6.79x** faster | **0.049 LU** delta (`-28.35` vs `-28.40`), `MAE = 4.1e-6` |
| **4. ISOBMFF/MP4 Container Probe (`--json`)** | `1T` | **21.57 ms** | `42.02 ms` (`ffprobe`) | **1.95x** faster | Exact brand, duration, tracks, codecs |
| **5. Lossless MP4 Faststart Remux** (10s 720p H.264 B-frames + AAC) | `1T` | **13.01 ms** | `50.23 ms` (`-c copy -movflags +faststart`) | **3.86x** faster | `ffmpeg -v error` 0 errors, exact packet count, `moov` < `mdat` |

## Engineering Notes & Limits

- **Single-Pass Faststart Remux (`3.86x`):** `ffmpeg -movflags +faststart` writes the output file once and then performs a full second pass to relocate `moov` ahead of `mdat`. Phoenix computes exact `moov` offsets in memory from zero-copy `mmap` and writes `ftyp -> moov -> mdat` in a single sequential pass.
- **Transposed 8-Wide AVX2 Horizontal FIR:** Replacing per-pixel `.reduce_add()` with 8-output-pixel transposed `vbroadcastss` + `vfmadd231ps` blocks reduced Bench 2 `1T` from `558 ms` to `433.2 ms` (`0.98x` parity with `libzimg`/`zscale` NASM AVX2, zero assembly).
- **Thermal Note on Sustained Laptop MT:** On a thin-and-light Alder Lake laptop (`i7-12700H`), back-to-back 20-thread loops throttle package power after ~25 seconds (isolated cool Bench 2 `MT` measured `156.5 ms` vs `194.5 ms` `swscale` / `276.2 ms` `zscale`; sustained back-to-back `MT` inside the full 50-second suite measured `262.8 ms`). Both figures are reported transparently.
