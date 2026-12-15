# Phoenix Roadmap

## v0.1 — Core Foundation (Shipped)

- [x] Clean-room `MIT OR Apache-2.0` unidirectional package architecture (`phx_core`, `phx_io`, `phx_dsp`, `phx_graph`, `phx_cli`)
- [x] Strict C11 PAL (`pal/phx_pal.c`): persistent hybrid-core atomic strip pool (`N-1` + caller), safe `mmap`/pipe reader, 4 MiB chunked writer, 64B aligned allocator, ASan/UBSan verified
- [x] Exact `Rational64` (`Int128` rescaling), 6-field `VideoFormat`, refcounted CoW `BufferRef`, generic `SideData`, MoQ-ready `Packet`, per-plane DLPack v1.0
- [x] Bounds-checked `BitReader`/`BitWriter` + working `Y4M`, `WAV` (PCM16 + Float32), `IVF` read/write, and recursive `ISOBMFF/MP4` box probe
- [x] 3-tier fused SIMD engine: algebraic graph optimizer, L1 strip-streaming executor, overflow-proof `Int16`/F32 SIMD YUV<->RGB, AVX2 Chebyshev gamma, sliding-window Bilinear/Lanczos3 resampler, `Float64`-state single-pass audio EQ + BS.1770-4 LUFS

## v0.2 — Real-World Containers, Interop & Stability Hardening (Shipped)

- [x] Transposed 8-wide AVX2 horizontal FIR resampler (`Bench 2 1T`: `558 ms -> 433 ms`, parity/win vs `libzimg`/`zscale`)
- [x] Full clean-room ISOBMFF/MP4 & fragmented CMAF demuxer (`stts`, `ctts` v0/v1, `stsc`, `stsz`, `stco`/`co64`, `stss`, `elst`, `mvex`/`trex`, `moof`/`traf`/`tfhd`/`tfdt`/`trun`) with MoQ GOP `(group_id, object_id)` mapping
- [x] Single-pass web-ready Faststart MP4 muxer & lossless remuxer (`phoenix remux`: `mp4 -> mp4` faststart, keyframe-snapped `--trim`, CMAF de-fragmentation, `mp4 <-> ivf`)
- [x] Clean-room AV1 & AV2 OBU bitstream parser + ISO BMFF `av1C` builder (`src/phx_io/obu.mojo`)
- [x] Deep container/bitstream validator (`phoenix validate`) and clean stderr error diagnostics (zero raw tracebacks)
- [x] 192-case adversarial/fuzz/OOM-bomb hardening suite (`tests/test_fuzz.py`) + real `ffmpeg n9.1` interoperability matrix (`tests/test_interop.py`)

## v0.3 — Clean-Room Codecs, End-to-End Transcoding & RTX GPU Compute (Shipped)

- [x] Standalone `phx_codec` package (`MIT OR Apache-2.0`, zero `libav*`) wrapping clean-room BSD codecs: **AV1** (`libdav1d` + `libSvtAv1Enc`), **H.264/AVC** (`libopenh264` + pure-Mojo Annex-B ↔ AVCC / `avcC`), and **Opus** (`libopus` + ISO BMFF `dOps`)
- [x] Streaming **O(1)-RAM** `phoenix transcode` CLI supporting `MP4 / IVF / Y4M / WAV` end-to-end transcoding with fused CPU AVX2 or GPU filtering, lossless audio passthrough (`--acodec copy`), and Faststart MP4 muxing (`av01`+`av1C`, `avc1`+`avcC`, `Opus`+`dOps`)
- [x] Runtime `dlopen` **CUDA Driver + NVRTC JIT** GPU backend (`pal/phx_gpu.c`, `src/phx_dsp/gpu_pipeline.mojo`) with FNV-1a PTX disk cache, `DeviceGPU` VRAM frames, real **`kDLCUDA` DLPack v1.0** export, and `to_device() |> ... |> to_host()` graph dispatch (**3,045 FPS** VRAM Lanczos3+Grade, **10,700 FPS** VRAM Grade on RTX 3070 Ti)
- [x] Hardware & codec discovery command (`phoenix devices [--json]`) and expanded 10-case `ffmpeg -v error` transcode interoperability matrix

## v0.4 — Zero-Copy Hardware Codecs, Async Pipelines & 2030 Streaming (Next)

- [ ] Decoupled multi-threaded async transcode stage queues (`demux -> decode -> filter -> encode` concurrent ring buffers) to overtake `ffmpeg` on short-clip software transcodes
- [ ] Zero-copy hardware video decode/encode (**NVDEC/NVENC** + **Vulkan Video `VK_KHR_video_*`**) keeping frames 100% VRAM-resident end-to-end (`ExternalDMA` / `DeviceGPU`)
- [ ] Cross-vendor **Vulkan Compute** GPU filter backend (AMD / Intel Arc / Apple Silicon) + Matroska/WebM (`EBML`) & FLAC container/codec support
- [ ] Media over QUIC (IETF MOQT / `moq-lite`) native ingest & relay client mapping directly to `Packet(group_id, object_id)`
- [ ] C2PA 2.4 JUMBF/COSE manifest parser, propagation, and signing via `SideData`
- [ ] Python `__dlpack__` zero-copy bridge exporting `kDLCPU` & `kDLCUDA` tensors directly into PyTorch / JAX / MAX
