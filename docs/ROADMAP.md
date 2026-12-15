# Phoenix Roadmap

## v0.1 — Core Foundation (Shipped)

- [x] Clean-room `MIT OR Apache-2.0` unidirectional package architecture (`phx_core`, `phx_io`, `phx_dsp`, `phx_graph`, `phx_cli`)
- [x] Strict C11 PAL (`pal/phx_pal.c`): persistent hybrid-core atomic strip pool (`N-1` + caller), safe `mmap`/pipe reader, 4 MiB chunked writer, 64B aligned allocator, ASan/UBSan verified
- [x] Exact `Rational64` (`Int128` rescaling), 6-field `VideoFormat`, refcounted CoW `BufferRef`, generic `SideData`, MoQ-ready `Packet`, per-plane DLPack v1.0
- [x] Bounds-checked `BitReader`/`BitWriter` + working `Y4M`, `WAV` (PCM16 + Float32), `IVF` read/write, and recursive `ISOBMFF/MP4` box probe
- [x] 3-tier fused SIMD engine: algebraic graph optimizer, L1 strip-streaming executor, overflow-proof `Int16`/F32 SIMD YUV↔RGB, AVX2 Chebyshev gamma, sliding-window Bilinear/Lanczos3 resampler, `Float64`-state single-pass audio EQ + BS.1770-4 LUFS

## v0.2 — Real-World Containers, Interop & Stability Hardening (Shipped)

- [x] Transposed 8-wide AVX2 horizontal FIR resampler (`Bench 2` parity/win vs `libzimg`/`zscale`)
- [x] Full clean-room ISOBMFF/MP4 & fragmented CMAF demuxer (`stts`, `ctts` v0/v1, `stsc`, `stsz`, `stco`/`co64`, `stss`, `elst`, `mvex`/`trex`, `moof`/`traf`/`tfhd`/`tfdt`/`trun`) with MoQ GOP `(group_id, object_id)` mapping
- [x] Single-pass web-ready Faststart MP4 muxer & lossless remuxer (`phoenix remux`: `mp4 -> mp4` faststart, keyframe-snapped `--trim`, CMAF de-fragmentation, `mp4 <-> ivf`)
- [x] Clean-room AV1 & AV2 OBU bitstream parser + ISO BMFF `av1C` builder (`src/phx_io/obu.mojo`)
- [x] Deep container/bitstream validator (`phoenix validate`) and clean stderr error diagnostics (zero raw tracebacks)
- [x] Adversarial/fuzz/OOM-bomb hardening suite (`tests/test_fuzz.py`) + real `ffmpeg n9.1` interoperability matrix (`tests/test_interop.py`)

## v0.3 — Clean-Room Codecs, End-to-End Transcoding & RTX GPU Compute (Shipped)

- [x] Standalone `phx_codec` package (`MIT OR Apache-2.0`, zero `libav*`) wrapping clean-room BSD codecs: **AV1** (`libdav1d` + `libSvtAv1Enc`), **H.264/AVC** (`libopenh264` + pure-Mojo Annex-B ↔ AVCC / `avcC`), and **Opus** (`libopus` + ISO BMFF `dOps`)
- [x] Streaming **O(1)-RAM** `phoenix transcode` CLI supporting `MP4 / IVF / Y4M / WAV` end-to-end transcoding with fused CPU AVX2 or GPU filtering, lossless audio passthrough (`--acodec copy`), and Faststart MP4 muxing
- [x] Runtime `dlopen` **CUDA Driver + NVRTC JIT** GPU backend (`pal/phx_gpu.c`, `src/phx_dsp/gpu_pipeline.mojo`) with FNV-1a PTX disk cache, `DeviceGPU` VRAM frames, real **`kDLCUDA` DLPack v1.0** export, and `to_device() |> ... |> to_host()` graph dispatch
- [x] Hardware & codec discovery command (`phoenix devices [--json]`)

## v0.4 — Freestanding Audio DSP, Consumable Packaging, Streaming Capture, Linear Mipmaps, NVDEC/NVENC & Vulkan Compute (Shipped)

- [x] **Freestanding zero-PAL `phx_audio` package** (zero `libphoenix_pal.a`, zero CUDA, zero OS I/O): `Float64` RBJ Biquads + BS.1770-4 LUFS, streaming zero-alloc SIMD `PolyphaseResampler` (`44.1 kHz ↔ 48 kHz` & arbitrary ratios), ITU-R BS.1770-4 4x `TruePeakLimiter`, `ConstantPowerPanner` + `DistanceOcclusionFilter`, and in-memory WAV PCM16/F32 parser/writer
- [x] **Consumable distribution (`pixi run build-packages` & `pixi run dist`):** standalone `.mojoc` packages (`dist/packages/*.mojoc`), compiler-independent source tarball (`phoenix-libs-src-*.tar.gz`), relocatable CLI + C ABI bundle (`lib/pkgconfig/phoenix-pal.pc` + `SHA256SUMS`), and out-of-tree zero-PAL consumer smoke-test (`tests/test_external_consumer.py`)
- [x] **Streaming raw capture (`phoenix record`):** O(1)-RAM `stdin`/pipe `RGBA8`/`BGRA8`/`RGB24`/`NV12` + optional raw PCM F32/S16 → Opus into Faststart MP4 (`moov < mdat`), CUDA/NVENC `--hw --gpu` ingest, and async-signal-safe `SIGINT`/`SIGTERM` container finalization
- [x] **Linear-space GPU texture mipmap generation (`phoenix mipgen`):** clean-room pure-Mojo PNG decoder/encoder (full RFC 1950/1951 Inflate), IEC 61966-2-1 sRGB↔linear Lanczos3/Bilinear filtering (`-0.000018%` energy drift), `--normal-map` unit-length renormalization, and 64B-aligned `.phxmip` output
- [x] **Zero-copy RTX VRAM hardware transcode (`NVDEC → CUDA NV12 → NVENC H.264/HEVC`):** runtime `dlopen` (`pal/phx_nvcodec.c`), pure-Mojo `hvcC` + `avcC`, **2.01x** faster than `ffmpeg cuvid+zscale+lutrgb+nvenc` on 1080p 120f
- [x] **Portable cross-vendor Vulkan 1.1+ Compute SPIR-V backend (`pal/phx_vk.c` + `pal/shaders/*.comp`):** zero-header runtime `dlopen`, embedded SPIR-V 1.3 (`pal/phx_vk_spv.h`), `1,405 FPS` 1080p Lanczos3 & `5,434 FPS` Grade in VRAM (`MAE_y = 0.0604 LSB`), automatic fallback from CUDA
- [x] **Decoupled multi-threaded ring-buffer async stage queues** (`PhxRingQueue`, `AV1 → AV1` and `H.264 → AV1`), **Matroska/WebM (`EBML`)** demux/mux (`MP4 ↔ MKV/WebM` with B-frame `ctts`), and **24-bit `libFLAC`** lossless audio (`198` fuzz tests + `18` FFmpeg interop checks)

## v0.5 — Cross-Vendor Hardware Video, Texture Compression & 2030 Standards (Next)

- [ ] **Vulkan Video (`VK_KHR_video_decode_queue` / `VK_KHR_video_encode_queue`):** Cross-vendor zero-copy hardware video decode/encode on AMD, Intel Arc, and NVIDIA
- [ ] **Persistent CPU `ResamplePlan1D` cache & multi-stage worker tuning:** Cache 1D Lanczos3 tables across frames in `execute_fused_yuv420_pipeline` to close the short-clip software AV1 transcode gap (`Bench 7`)
- [ ] **KTX2 & BSD BC7/ASTC GPU texture output** in `phoenix mipgen` + Vulkan Compute mipmap generation
- [ ] **Python zero-copy `__dlpack__` v1.0 wheel/module** exporting `kDLCPU` & `kDLCUDA` tensors directly into PyTorch / JAX / NumPy / MAX
- [ ] **Media over QUIC (IETF MOQT / `moq-lite`)** native ingest & relay client mapping directly to `Packet(group_id, object_id)`
- [ ] **C2PA 2.4 JUMBF/COSE** manifest parser, propagation, and signing via `SideData`
