# Phoenix Roadmap

## v0.1 (Current Foundation)

- [x] Clean-room `MIT OR Apache-2.0` unidirectional package architecture (`phx_core`, `phx_io`, `phx_dsp`, `phx_graph`, `phx_cli`)
- [x] Strict C11 PAL (`pal/phx_pal.c`): persistent hybrid-core atomic strip pool (`N-1` + caller), safe `mmap`/pipe reader, 4 MiB chunked writer, 64B aligned allocator, ASan/UBSan verified
- [x] Exact `Rational64` (`Int128` rescaling), 6-field `VideoFormat`, refcounted CoW `BufferPool`, generic `SideData`, MoQ-ready `Packet`, per-plane DLPack v1.0
- [x] Bounds-checked `BitReader`/`BitWriter` + working `Y4M`, `WAV` (PCM16 + Float32), `IVF` read/write, and recursive `ISOBMFF/MP4` box/track probe
- [x] 3-tier fused SIMD engine: algebraic graph optimizer, L1 strip-streaming executor (`<= 24 KiB`/thread), overflow-proof `Int16`/F32 SIMD YUV<->RGB with MPEG-2 `Left` bilinear chroma, sliding-window Bilinear/Lanczos3 resampler, `Float64`-state single-pass audio EQ + BS.1770-4 LUFS
- [x] Human-first CLI (`probe`, `run`, `graph`, `bench`) with `|>` pipeline expressions, `.phx` DAG files, `--explain`, and verified head-to-head benchmarks against `ffmpeg n9.1`

## v0.2 — GPU Zero-Copy & Modern Elementary Streams

- [ ] Optional `[feature.gpu]` (`max.gpu.host.DeviceContext`) VRAM-resident fused compute kernels + `kDLCUDA` DLPack zero-copy PyTorch/MAX bridge
- [ ] Full ISOBMFF/MP4 demuxer & fragmented CMAF muxer (`moof`/`traf`/`trun`, `av1C`, `av2C`, `hvcC`)
- [ ] AV1 / AV2 OBU bitstream parser & packetizer (clean-room from AOMedia AV1 & AV2 v1.0.0 specs)
- [ ] Pure-Mojo high-throughput lossless intra codec (tile-parallel SIMD/GPU compute)

## v0.3 — Hardware Video & Streaming (2027–2030)

- [ ] Vulkan Video (`VK_KHR_video_decode_queue` / `VK_KHR_video_encode_queue`) zero-copy `ExternalDMA` backend
- [ ] Media over QUIC (IETF MOQT / `moq-lite`) native ingest & relay client mapping directly to `Packet(group_id, object_id)`
- [ ] C2PA 2.4 JUMBF/COSE manifest parser, propagation, and signing via `SideData`
- [ ] Out-of-process isolated legacy codec worker (`memfd` + Unix socket IPC) for optional GPL/LGPL interoperability without contaminating core licensing
