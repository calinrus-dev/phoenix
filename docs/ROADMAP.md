# Phoenix Roadmap

## v0.1 — Core Foundation (Shipped)

- [x] Clean-room `MIT OR Apache-2.0` unidirectional package architecture (`phx_core`, `phx_io`, `phx_dsp`, `phx_graph`, `phx_cli`)
- [x] Strict C11 PAL (now migrated to shared [`deps/stolas`](https://github.com/calinrus-dev/stolas) submodule): work-stealing strip pool, safe `mmap`/pipe reader, 4 MiB chunked writer, 64B aligned allocator, ASan/UBSan verified
- [x] Exact `Rational64` (`Int128` rescaling), 6-field `VideoFormat`, refcounted CoW `BufferRef`, generic `SideData`, MoQ-ready `Packet`, per-plane DLPack v1.0
- [x] Bounds-checked `BitReader`/`BitWriter` + working `Y4M`, `WAV` (PCM16 + Float32), `IVF` read/write, and recursive `ISOBMFF/MP4` box probe
- [x] 3-tier fused SIMD engine: algebraic graph optimizer, L1 strip-streaming executor, overflow-proof `Int16`/F32 SIMD YUV↔RGB, AVX2 Chebyshev gamma, sliding-window Bilinear/Lanczos3 resampler, `Float64`-state single-pass audio EQ + BS.1770-4 LUFS

## v0.2 — Real-World Containers, Interop & Stability Hardening (Shipped)

- [x] Transposed 8-wide AVX2 horizontal FIR resampler (`Bench 2` parity/win vs `libzimg`/`zscale`)
- [x] Full clean-room ISOBMFF/MP4 & fragmented CMAF demuxer with MoQ GOP `(group_id, object_id)` mapping
- [x] Single-pass web-ready Faststart MP4 muxer & lossless remuxer (`phoenix remux`: `mp4 -> mp4` faststart, keyframe-snapped `--trim`, CMAF de-fragmentation, `mp4 <-> ivf`)
- [x] Clean-room AV1 & AV2 OBU bitstream parser + ISO BMFF `av1C` builder (`src/phx_io/obu.mojo`)
- [x] Deep container/bitstream validator (`phoenix validate`) and clean stderr error diagnostics (zero raw tracebacks)
- [x] Adversarial/fuzz/OOM-bomb hardening suite (`tests/test_fuzz.py`) + real `ffmpeg n9.1` interoperability matrix (`tests/test_interop.py`)

## v0.3 — Clean-Room Codecs, End-to-End Transcoding & RTX GPU Compute (Shipped)

- [x] Standalone `phx_codec` package (`MIT OR Apache-2.0`, zero `libav*`) wrapping clean-room BSD codecs: **AV1** (`libdav1d` + `libSvtAv1Enc`), **H.264/AVC** (`libopenh264` + pure-Mojo Annex-B ↔ AVCC / `avcC`), and **Opus** (`libopus` + ISO BMFF `dOps`)
- [x] Streaming **O(1)-RAM** `phoenix transcode` CLI supporting `MP4 / IVF / Y4M / WAV` end-to-end transcoding with fused CPU AVX2 or GPU filtering, lossless audio passthrough (`--acodec copy`), and Faststart MP4 muxing
- [x] Runtime `dlopen` **CUDA Driver + NVRTC JIT** GPU backend (`pal/phx_gpu.c`, `src/phx_dsp/gpu_pipeline.mojo`) with FNV-1a PTX disk cache, `DeviceGPU` VRAM frames, real **`kDLCUDA` DLPack v1.0** export, and `to_device() |> ... |> to_host()` graph dispatch
- [x] Hardware & codec discovery command (`phoenix devices [--json]`)

## v0.4 — Production Real-Time Audio/DAW/Acoustics Engine, Consumable Packaging, Streaming Capture, Mipmaps, NVDEC/NVENC, Vulkan Compute & Shared `stolas` PAL (Shipped)

- [x] **Phase A — Zero-Heap / Zero-CRT Real-Time Audio Core & Native Hardware Audio I/O PAL:**
  - Refactored `phx_audio` to 100% zero-heap/zero-CRT/zero-`raises` over 64B-aligned `AudioArena` & planar SIMD `AudioBlock` (verified via `llvm-nm -u` emitting zero `KGEN_CompilerRT_AlignedAlloc`/`malloc`/`free`).
  - Wait-free 64B cache-line SPSC rings (`AudioCmdRing`, `AudioMeterRing`, `AudioPcmRing`), 64–256-voice `VoicePool` (exact `sample_offset`, Hermite pitch resampling, 5 ms anti-click fades, priority stealing, lock-free streaming), and multibus `AudioEngine` (EQ, aux sends, solo/mute, 4x BS.1770-4 `TruePeakLimiter`, online LUFS).
  - Runtime-`dlopen` C11 PAL audio I/O (`pal/phx_audio_abi.h` `<= 4`-arg ABI, `phoenix-audio.pc`): **PipeWire 0.3** (verified live @ `quantum=128`, `0 xruns`, `0.05%` CPU), **ALSA MMAP + `SCHED_FIFO`**, **Win32 WASAPI `IAudioClient3` + MMCSS**, deterministic **Null** backend, hardware **FTZ+DAZ**, async lock-free WAV streamer, Clang TSan 1M-message SPSC gate, and `phoenix devices` audio discovery.
- [x] **Phase B — DAW Engine, Studio DSP & Partitioned FFT Convolution:**
  - 32-byte POD `AudioEvent` + sample-accurate `MusicalClock` with loop wrap splitting.
  - Lock-free double-buffered modular `AudioGraph` with exact sample-level automatic **Plugin Delay Compensation (PDC)** and external sidechain routing.
  - Float64 **Cytomic ZDF SVF** (7 modes, audio-rate stable), sidechain **VCA Dynamics**, 1st-order **ADAA** saturator, Hermite/Thiran fractional stereo delay, quadrature Chorus/Flanger, W=8 SIMD **`PolySynthSimd8`** (PolyBLEP, mipmapped wavetables, 2-op FM/PM, SIMD ADSR/LFO/SVF), SIMD **`Radix2Fft`** (`< 1e-5` vs DFT), 0-latency uniform/non-uniform Overlap-Save **`PartitionedConvolver`**, and 8/16-line orthogonal Hadamard **`FdnReverb`**.
- [x] **Phase C — Physical Wave Synthesis, 3D Spatial Acoustics & 2D/3D Vulkan FDTD IR Baker:**
  - Digital Waveguides (`WaveguideString` plucked/bowed + `WaveguideTube`) and W=8 SIMD **`ModalSynthSimd`** (16–64 modes, Metal/Stone/Wood/Glass).
  - 4ch ACN/SN3D **`FoaBus`** (energy-invariant 3D rotation), Woodworth ITD + head-shadow/pinna **`FoaBinauralDecoder`**, stereo fallback, and exact 64-byte POD **`AcousticEnvProbe`** ray-tracing contract (`SpatialAcousticProcessor`).
  - CPU SIMD 2D **`Fdtd2DSolver`**, cross-vendor **Vulkan 1.1+ Compute SPIR-V 2D/3D FDTD** (`pal/shaders/fdtd_wave.comp` + `pal/phx_vk_fdtd.c`, verified `< 1e-4` CPU vs Vulkan 2D parity & live 3D Vulkan bake), and **`phoenix acoustic-bake`** CLI -> Float32 WAV IR.
- [x] Verify [changing CPU strip thread limits](../tests/test_dispatch.c) under ThreadSanitizer and against the packaged C11 library.
- [x] Reopen a lost output device on ALSA, PipeWire, WASAPI, CoreAudio and AAudio, with [scripted ALSA and PipeWire failures](../tests/test_audio_recovery.c) under both sanitizer builds.
- [x] Play recorded WAV clips from memory through `ClipMixer` (`src/phx_audio/clips.mojo`), with looped voices at any clip rate, Master/Music/SFX buses and [level, loop, bus and capacity tests](../tests/test_audio_clips.mojo).
- [x] Split the four PAL sources above 800 lines and enforce that limit on handwritten `pal/` files in the [hygiene gate](../scripts/check_hygiene.py).
- [x] **Base PAL Consolidation (`deps/stolas`):** Migrated base OS, aligned memory, refcounted CoW buffers, DLPack v1.0, work-stealing job pool, async stage threads, bounded MPMC queues, file/pipe I/O, and signal handling to the shared [`deps/stolas`](https://github.com/calinrus-dev/stolas) Git submodule via thin `pal/phx_pal.h` adapter.
- [x] **Consumable distribution (`pixi run build-packages` & `pixi run dist`):** standalone `.mojoc` packages (`dist/packages/*.mojoc`), compiler-independent source tarball (`phoenix-libs-src-*.tar.gz`), relocatable CLI + C ABI bundle (`phoenix-pal.pc` + `phoenix-audio.pc` + `SHA256SUMS`), and out-of-tree zero-PAL/zero-heap consumer test (`tests/test_external_consumer.py`).
- [x] **Streaming raw capture (`phoenix record`), linear mipmaps (`phoenix mipgen`), zero-copy RTX `NVDEC → CUDA → NVENC` (2.01x vs FFmpeg), portable Vulkan Compute SPIR-V video filters (`MAE_y = 0.0604 LSB`), Matroska/WebM (`EBML`), and 24-bit `libFLAC`.**

## v0.5 — Cross-Vendor Hardware Video, Texture Compression & 2030 Standards (Next)

- [ ] **Vulkan Video (`VK_KHR_video_decode_queue` / `VK_KHR_video_encode_queue`):** Cross-vendor zero-copy hardware video decode/encode on AMD, Intel Arc, and NVIDIA
- [ ] **Optional `stolas_vk_alloc.c` TLSF VRAM sub-allocator** integration inside `pal/phx_vk_runtime.h`
- [ ] **Async compressed Opus/FLAC streaming** in `pal/phx_audio_stream.c` (expanding beyond WAV PCM16/F32) and native PipeWire MIDI event forwarding into `AudioEvent` rings
- [ ] **Persistent CPU `ResamplePlan1D` cache & multi-stage worker tuning:** Cache 1D Lanczos3 tables across frames in `execute_fused_yuv420_pipeline` to close the short-clip software AV1 transcode gap (`Bench 7`)
- [ ] **KTX2 & BSD BC7/ASTC GPU texture output** in `phoenix mipgen` + Vulkan Compute mipmap generation
- [ ] **Python zero-copy `__dlpack__` v1.0 wheel/module** exporting `kDLCPU` & `kDLCUDA` tensors directly into PyTorch / JAX / NumPy / MAX
- [ ] **Media over QUIC (IETF MOQT / `moq-lite`)** native ingest & relay client mapping directly to `Packet(group_id, object_id)`
- [ ] **C2PA 2.4 JUMBF/COSE** manifest parser, propagation, and signing via `SideData`
