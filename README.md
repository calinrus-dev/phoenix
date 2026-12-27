# Phoenix

Phoenix is a media engine and command-line tool written in Mojo and C. You can inspect a container, move compressed tracks between containers, or decode and filter the media before encoding it again. The [audio engine](src/phx_audio/) also builds on its own.

## Move the MP4 index

Some MP4 writers put the index (`moov`) after the media (`mdat`). A player reading the file sequentially then has to wait for the index. The remuxer writes it first and copies the encoded tracks.

With [Pixi](https://pixi.sh/) installed, build from a checkout that includes the [Stolas](https://github.com/calinrus-dev/stolas) submodule.

```sh
git clone --recurse-submodules https://github.com/calinrus-dev/phoenix.git
cd phoenix
pixi install
pixi run build
./build/phoenix remux input.mp4 -o output.mp4
./build/phoenix validate output.mp4
```

Use a local MP4 for the last two commands. To generate test inputs instead, run `pixi run test-interop`. The [first case](tests/test_interop.py#L69-L102) generates three seconds of H.264 and AAC, verifies box order, decodes both files with FFmpeg and compares packet counts per track. Check the log for `PASS test_interop`. The test skips when FFmpeg or ffprobe is missing. The first case needs FFmpeg with libx264 and AAC encoding.

## Measurements

These are medians from the [recorded run](bench/results.json) on an i7-12700H with warm files in memory. Each row measures a different workload.

| Operation | Phoenix | FFmpeg n9.1 |
| --- | ---: | ---: |
| Move the MP4 index, 10 s of 720p H.264 and AAC, one pinned core | 13.61 ms | 50.27 ms |
| Resize, grade and re-encode 90 AV1 frames on the CPU | 524.48 ms | 300.72 ms |

The first case copies compressed packets. The second includes decoding, filtering and encoding. Phoenix scales before grading and the FFmpeg command grades before scaling. See the [commands](bench/run_bench.py) and [input formats, quality checks and GPU paths](bench/RESULTS.md) before comparing runs.

## Code map

- [Container I/O](src/phx_io/) reads and writes media files. Start with the [MP4 writer](src/phx_io/mp4_mux.mojo).
- [Audio](src/phx_audio/) uses caller-provided memory. The [clip mixer](src/phx_audio/clips.mojo) plays WAV clips on Master, Music and SFX buses. The [C interface](pal/phx_audio_abi.h) exposes device streams, callbacks and ring buffers. A stream reopens its output device after losing it.
- [Signal processing](src/phx_dsp/) implements the filters. [Graph validation](src/phx_graph/) checks formats and memory domains.
- [Platform code](pal/) connects audio devices, codecs and accelerators to the engine. Device support depends on the build and host.

## CLI usage

After a local build, use `./build/phoenix` in place of `phoenix` below. Run `./build/phoenix devices --json` to check which codecs and accelerators are available.

```bash
# Discover CPU topology, CUDA/NVRTC GPU, Vulkan Compute GPU, Audio backends/devices, and codecs
phoenix devices --json

# Bake a physical 2D (CPU SIMD or Vulkan) or 3D (Vulkan Compute SPIR-V) room Impulse Response WAV F32
phoenix acoustic-bake -o hall_ir.wav --dims 3d --grid 48x36x24 --sr 48000 --duration 0.25 --gpu

# Zero-copy RTX VRAM hardware transcode (NVDEC -> CUDA NV12 Lanczos3+Grade -> NVENC H.264/HEVC)
phoenix transcode input.mp4 -o out_720p.mp4 --vcodec h264_nvenc --acodec copy --bitrate 4000k \
  -p "to_rgb(matrix=bt709, range=limited) |> scale(1280x720, filter=lanczos3) |> grade(gain=1.08, gamma=1.05) |> to_yuv420(matrix=bt709, range=limited)"

# Record streaming raw RGBA8/BGRA8/RGB24/NV12 frames from stdin (+ optional PCM audio -> Opus) to Faststart MP4
my_renderer | phoenix record --width 1920 --height 1080 --fps 60 --pix-fmt rgba8 --hw --gpu \
  --audio-in /tmp/audio.pipe --audio-fmt f32 --audio-rate 48000 --audio-ch 2 -o capture.mp4

# Generate linear-space Lanczos3 texture mipmap chains (PNG sequence + GPU-ready .phxmip) or normal maps
phoenix mipgen albedo.png -o albedo_mips --format both --filter lanczos3
phoenix mipgen normal.png -o normal_mips.phxmip --normal-map --format both

# Remux an MP4, encode lossless FLAC or encode Opus at 128 kb/s
phoenix remux clip.mp4 -o clip.mkv
phoenix transcode master.wav -o master.flac --acodec flac
phoenix transcode master.wav -o stream.mp4 --acodec opus --abitrate 128k

# Built-in CPU + CUDA + Vulkan Compute steady-state benchmark
phoenix bench --gpu -n 60
```

## Standalone Packages & Distribution

`pixi run test-standalone` checks each of the six libraries in an isolated include tree. The CLI uses all six.

| Package | Path | Internal Dependencies | Linkage | Provides |
| :--- | :--- | :--- | :---: | :--- |
| **`phx_audio`** | [`src/phx_audio/`](src/phx_audio/) | **None** | **Zero PAL / Zero Heap** | `AudioArena`, `AudioBlock`, 64B SPSC rings, 64–256v `VoicePool`, multibus `AudioEngine`, `ClipMixer` for recorded clips, `BiquadCoeffs`, BS.1770-4 LUFS, `PolyphaseResampler`, 4x `TruePeakLimiter`, `MusicalClock` + 32B `AudioEvent`, PDC `AudioGraph` + sidechain, `CytomicSvf`, `VcaDynamics`, `AdaaSaturator`, fractional delay/chorus, `PolySynthSimd8`, SIMD `Radix2Fft`, 0-latency `PartitionedConvolver`, 8/16-line `FdnReverb`, `WaveguideString`/`Tube`, `ModalSynthSimd`, FOA Ambisonics + Binaural HRTF + 64B `AcousticEnvProbe`, CPU SIMD 2D `Fdtd2DSolver`, WAV memory codec. |
| `phx_core` | [`src/phx_core/`](src/phx_core/) | — *(wraps `deps/stolas` + `pal/`)* | `libphoenix_pal.a` | `Rational64` (`Int128`), 6-field `VideoFormat`, `AudioFormat`, CoW `BufferRef`, `GpuBufferRef`, `VideoFrame`/`AudioFrame`, per-plane `kDLCPU`/`kDLCUDA` DLPack v1.0, `SideData`, MoQ `Packet`, audio device & Vulkan FDTD bindings. |
| `phx_io` | [`src/phx_io/`](src/phx_io/) | `phx_audio`, `phx_core` | `libphoenix_pal.a` | `BitReader`/`BitWriter`, `Y4M`, `WAV`, `IVF`, `ISOBMFF/MP4` + CMAF, `Matroska/WebM (EBML)`, `AV1/AV2 OBU` & `av1C`, pure-Mojo `PNG` (RFC 1950/1951 Inflate) & `.phxmip`. |
| `phx_dsp` | [`src/phx_dsp/`](src/phx_dsp/) | `phx_audio`, `phx_core` | `libphoenix_pal.a` | `Int16`/F32 SIMD YUV↔RGB, AVX2 Chebyshev gamma, transposed 8-wide AVX2 Bilinear/Lanczos3, raw `RGBA/BGRA/RGB24/NV12` ingest, linear `mipgen`, CUDA/NVRTC + Vulkan Compute SPIR-V pipelines. |
| `phx_codec` | [`src/phx_codec/`](src/phx_codec/) | `phx_core` | `libphoenix_pal.a` | External codec libraries (`dav1d`, `SVT-AV1`, `OpenH264`, `libopus`, `libFLAC`), runtime `NVDEC`/`NVENC`, pure-Mojo `avcC`/`hvcC`/`dOps`. |
| `phx_graph` | [`src/phx_graph/`](src/phx_graph/) | `phx_audio`, `phx_core`, `phx_dsp` | `libphoenix_pal.a` | Typed DAG IR, `\|>` & `.phx` parser, color/chroma/`HostLinear`↔`DeviceGPU` domain validator, algebraic optimizer, `--explain` & DOT output. |
| `phx_cli` | [`src/phx_cli/`](src/phx_cli/) | all | `libphoenix_pal.a` | Native CLI binary (`devices`, `probe`, `validate`, `remux`, `transcode`, `record`, `mipgen`, `acoustic-bake`, `run`, `graph`, `bench`). |

## Checks and packaging

Run `pixi run test` for the full suite, `pixi run build-packages` for standalone Mojo packages, or `pixi run dist` for the distributable archive.

After pulling changes, run `git submodule update --init --recursive` before rebuilding. The [pinned Stolas revision](https://github.com/calinrus-dev/stolas/pull/2) fixes a race when successive CPU operations use different thread limits. Packaging runs a [C consumer](tests/test_dispatch.c) against the staged headers and static library.

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [RFC-0001: Architectural Debate & Consensus](docs/RFC-0001-CONSENSUS.md)
- [Pipeline & `.phx` Specification](docs/PIPELINE_SPEC.md)
- [GPU & Accelerator Architecture](docs/GPU_ARCHITECTURE.md)
- [Benchmark Report vs. FFmpeg n9.1](bench/RESULTS.md)
- [Roadmap](docs/ROADMAP.md)
- [Contributing](CONTRIBUTING.md) & [Security](SECURITY.md)

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option. Clean-room implementation with zero `libav*`, `miniaudio`, `FMOD`, `Wwise`, or `JUCE` code.
