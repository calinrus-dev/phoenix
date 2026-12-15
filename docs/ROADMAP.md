# Phoenix Roadmap

## v0.1 — Core Foundation (Shipped)

- [x] Clean-room `MIT OR Apache-2.0` unidirectional package architecture (`phx_core`, `phx_io`, `phx_dsp`, `phx_graph`, `phx_cli`)
- [x] Strict C11 PAL (`pal/phx_pal.c`): persistent hybrid-core atomic strip pool (`N-1` + caller), safe `mmap`/pipe reader, 4 MiB chunked writer, 64B aligned allocator, ASan/UBSan verified
- [x] Exact `Rational64` (`Int128` rescaling), 6-field `VideoFormat`, refcounted CoW `BufferRef`, generic `SideData`, MoQ-ready `Packet`, per-plane DLPack v1.0
- [x] Bounds-checked `BitReader`/`BitWriter` + working `Y4M`, `WAV` (PCM16 + Float32), `IVF` read/write, and recursive `ISOBMFF/MP4` box probe
- [x] 3-tier fused SIMD engine: algebraic graph optimizer, L1 strip-streaming executor, overflow-proof `Int16`/F32 SIMD YUV<->RGB, AVX2 Chebyshev gamma, sliding-window Bilinear/Lanczos3 resampler, `Float64`-state single-pass audio EQ + BS.1770-4 LUFS

## v0.2 — Real-World Containers, Interop & Stability Hardening (Shipped)

- [x] Transposed 8-wide AVX2 horizontal FIR resampler (`Bench 2 1T`: `558 ms -> 433.2 ms`, `0.98x` parity with `libzimg`/`zscale`)
- [x] Full clean-room ISOBMFF/MP4 & fragmented CMAF demuxer (`stts`, `ctts` v0/v1, `stsc`, `stsz`, `stco`/`co64`, `stss`, `elst`, `mvex`/`trex`, `moof`/`traf`/`tfhd`/`tfdt`/`trun`) with MoQ GOP `(group_id, object_id)` mapping
- [x] Single-pass web-ready Faststart MP4 muxer & lossless remuxer (`phoenix remux`: `mp4 -> mp4` faststart, keyframe-snapped `--trim`, CMAF de-fragmentation, `mp4 <-> ivf`)
- [x] Clean-room AV1 & AV2 OBU bitstream parser + ISO BMFF `av1C` builder (`src/phx_io/obu.mojo`)
- [x] Deep container/bitstream validator (`phoenix validate`) and clean stderr error diagnostics (zero raw tracebacks)
- [x] 192-case adversarial/fuzz/OOM-bomb hardening suite (`tests/test_fuzz.py`) + real `ffmpeg n9.1` interoperability matrix (`tests/test_interop.py`: H.264 B-frames + AAC, HEVC `hvc1`, AV1 MP4↔IVF, fragmented CMAF)

## v0.3 — GPU Zero-Copy, Hardware Codecs & 2030 Streaming (Next)

- [ ] Optional `[feature.gpu]` (`max.gpu.host.DeviceContext`) VRAM-resident fused compute kernels + Python `__dlpack__` zero-copy PyTorch/MAX bridge
- [ ] Vulkan Video (`VK_KHR_video_decode_queue` / `VK_KHR_video_encode_queue`) zero-copy `ExternalDMA` backend for H.264/HEVC/AV1
- [ ] Media over QUIC (IETF MOQT / `moq-lite`) native ingest & relay client mapping directly to `Packet(group_id, object_id)`
- [ ] C2PA 2.4 JUMBF/COSE manifest parser, propagation, and signing via `SideData`
- [ ] Out-of-process isolated legacy codec worker (`memfd` + Unix socket IPC) for optional GPL/LGPL interoperability without contaminating core licensing
