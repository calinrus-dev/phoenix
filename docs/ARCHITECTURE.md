# Phoenix Architecture

Phoenix is a clean-room, data-oriented multimedia engine, real-time audio/DAW/acoustics engine, and standalone library collection written in **Mojo 1.3** with a strict **C11 platform layer** (`deps/stolas/pal/` for shared OS/jobs/CoW/DLPack primitives + `pal/` for Phoenix audio I/O, codecs, CUDA, and Vulkan Compute).

1. **Multi-Backend Assembly Maintenance:** Instead of duplicating pixel/DSP routines across C templates, NASM macros, and handwritten assembly, Phoenix expresses SIMD vector math and tile schedules in typed Mojo 1.3 lowered through MLIR/LLVM, paired with runtime-loaded CUDA/NVRTC and portable Vulkan Compute SPIR-V shaders.
2. **Unfused Memory-Bound Pipelines:** Traditional filter graphs materialize full intermediate frames in DRAM between consecutive filters and silently insert PCIe transfers. Phoenix folds algebraic transforms, checks color/memory domains before execution, streams CPU pixels through L1-resident strips (`<= 24 KiB`/thread), and keeps hardware transcodes (`NVDEC → CUDA → NVENC`) 100% resident in VRAM.
3. **Zero-Heap Freestanding Audio & 2030 Readiness:** The `phx_audio` package compiles **100% freestanding with zero PAL, zero heap/CRT allocators (`llvm-nm -u` verified), zero locks, zero CUDA, and zero OS I/O** for direct embedding in game engines (Linux, Win64 `/NOENTRY`, Android arm64) and ultra-low-latency DAWs. Video frames expose per-plane **DLPack v1.0** (`kDLCPU` & `kDLCUDA`), generic refcounted `SideData`, and MoQ-ready `Packet(group_id, object_id)`.

## Module Dependency Graph

Every package compiles and passes tests in strict isolation (`python3 scripts/check_standalone.py`, 6/6 packages) and precompiles via `mojo precompile --Werror` (`pixi run build-packages`):

```text
+-----------------------------------------------------------------------------+
|  phx_audio (100% Freestanding — ZERO PAL, ZERO HEAP/CRT, ZERO OS I/O)       |
|  Phase A: AudioArena/AudioBlock, 64B SPSC Rings, 64-256v VoicePool,         |
|           Multibus AudioEngine, Biquad F64, BS.1770-4, PolyphaseResampler,  |
|           4x TruePeakLimiter, ConstantPowerPanner, Occlusion LPF, WAV mem,  |
|           ClipMixer (WAV clips, looped voices, Master/Music/SFX buses)      |
|  Phase B: 32B AudioEvent/MusicalClock, PDC AudioGraph+Sidechain, Cytomic    |
|           ZDF SVF, VcaDynamics, ADAA Saturator, Delay/Chorus, SIMD8 Synth,  |
|           SIMD Radix2Fft, 0-lat PartitionedConvolver, 8/16-line FdnReverb   |
|  Phase C: Digital Waveguides, SIMD ModalSynth (16-64 modes), FOA Ambisonics |
|           + Binaural HRTF + 64B AcousticEnvProbe, CPU SIMD 2D Fdtd2DSolver  |
+-----------------------------------------------------------------------------+
             ^                                   ^
             |                                   |
deps/stolas/pal/ (stolas_os.c + stolas_jobs.c via thin adapter pal/phx_pal.h)
pal/ (phx_audio_io/backends/stream.c + phx_gpu.c + phx_vk.c + phx_vk_fdtd.c
      + phx_codecs*.c + phx_nvcodec.c)
  |
  v  [Single FFI boundary: src/phx_core/pal*.mojo]
+------------+
|  phx_core  |  Rational64 (Int128), VideoFormat (6 fields), AudioFormat,
+------------+  CoW BufferRef, GpuBufferRef, Frame, Packet, SideData, DLPack v1.0
   ^      ^                 ^
   |      +--------+        +-----------------------+
   |               |                                |
+----------+  +---------+                    +-----------+
|  phx_io  |  | phx_dsp |                    | phx_codec |
+----------+  +---------+                    +-----------+
 Y4M, WAV,     Int16/F32 SIMD YUV<->RGB,      BSD software codecs:
 IVF, MP4,     L1 strip fusion, AVX2 FIR,     AV1 (dav1d / SVT-AV1),
 CMAF, MKV/    raw RGBA/BGRA/NV12 ingest,     H.264 (OpenH264 + avcC),
 WebM (EBML),  linear Lanczos3 mipgen,        HEVC (hvcC), Opus (dOps),
 OBU, PNG,     CUDA/NVRTC + Vulkan SPIR-V     FLAC (libFLAC),
 .phxmip       GPU fused pipelines            runtime NVDEC / NVENC
   ^               ^                                ^
   |          +-----------+                         |
   |          | phx_graph |  Typed DAG IR, .phx & pipe parser, algebraic
   |          +-----------+  optimizer, Host/GPU domain checker, --explain
   |               ^                                |
   +-------+-------+--------------------------------+
           |
      +---------+
      | phx_cli |  devices, probe, validate, remux, transcode,
      +---------+  record, mipgen, acoustic-bake, run, graph, bench
```

## Core Design Pillars

### 1. Freestanding Zero-Heap Audio, DAW & Wave-Physics Layer (`src/phx_audio/`)

`phx_audio` has **zero internal dependencies**, uses only Mojo `std.math`/`std.atomic`/SIMD primitives, and never allocates heap memory or raises exceptions on RT paths (all persistent state resides in a caller-supplied 64B-aligned `AudioArena` sized via `*_required_bytes()`). Verified out-of-tree via `tests/test_external_consumer.py` using `mojo build --emit object` + `llvm-nm -u` asserting zero `KGEN_CompilerRT_AlignedAlloc`, `KGEN_CompilerRT_AlignedFree`, `malloc`, `free`, or `pthread_mutex`:

- **RT Core (`arena.mojo`, `ring.mojo`, `voices.mojo`, `engine.mojo`):** 64B-aligned bump allocator, planar SoA SIMD `AudioBlock` with branchless `NaN`/`Inf`/denormal guards, 64B cache-line separated lock-free SPSC rings (`AudioCmdRing`, `AudioMeterRing`, `AudioPcmRing` binary-compatible with C11 `PhxAudioSpscView`), 64–256-voice `VoicePool` (exact `sample_offset`, 4-point Hermite pitch resampling, 5 ms anti-click fades, priority stealing, lock-free streaming), and multibus `AudioEngine`.
- **Recorded Clips (`clips.mojo`):** `ClipMixer` decodes mono or stereo PCM16/F32 WAVs from memory into the caller's arena and plays them once or in a loop on Master, Music, SFX or further buses. Clips keep their own sample rate. Voices read them through the `PolyphaseResampler` filter bank with an integer cursor, so a loop neither drifts nor clicks at the seam. Bus gain and mute are ramped, and `bus_rms` reports each bus after its gain. A load or play that finds no room returns `PHX_AUD_ERR_FULL` or `PHX_AUD_ERR_OOM` and increments `dropped_clips` or `dropped_voices`; voices are never stolen. Control calls and `mix_block` run on one thread and the output is not limited. Use `AudioEngine` when commands come from another thread or a bus needs EQ, sends or the limiter.
- **Base DSP (`biquad.mojo`, `resampler.mojo`, `limiter.mojo`, `spatial.mojo`, `wav_mem.mojo`):** `Float64` RBJ biquads + single-pass BS.1770-4 LUFS + streaming `RealtimeLoudnessMeter`, 64-phase × 16-tap SIMD `PolyphaseResampler`, BS.1770-4 4x-oversampled lookahead `TruePeakLimiter`, `ConstantPowerPanner` + `DistanceOcclusionFilter`, and pure in-memory WAV PCM16/F32 codec.
- **DAW, Studio DSP & Convolution (`clock.mojo`, `graph.mojo`, `studio_dsp.mojo`, `synth.mojo`, `fft.mojo`, `convolver.mojo`, `reverb.mojo`):** 32-byte POD `AudioEvent` + sample-accurate `MusicalClock`, double-buffered atomic-swap `AudioGraph` with exact sample-level automatic **PDC** and sidechain routing, 7-mode Float64 **Cytomic ZDF SVF**, sidechain `VcaDynamics`, 1st-order **ADAA** saturator, Hermite/Thiran delay & quadrature Chorus/Flanger, W=8 SIMD `PolySynthSimd8` (PolyBLEP, mipmapped wavetables, 2-op FM/PM, SIMD ADSR/LFO/SVF), SIMD `Radix2Fft` (`< 1e-5` vs DFT), 0-latency uniform/non-uniform Overlap-Save `PartitionedConvolver`, and 8/16-line orthogonal Hadamard `FdnReverb`.
- **Wave Physics & 3D Acoustics (`physics_synth.mojo`, `ambisonics.mojo`, `fdtd.mojo`):** Plucked/bowed `WaveguideString` (Thiran tuning + all-pass stiffness dispersion), `WaveguideTube`, W=8 SIMD `ModalSynthSimd` (16–64 modes, Metal/Stone/Wood/Glass), 4-channel ACN/SN3D `FoaBus` (energy-invariant 3D listener rotation), Woodworth ITD + head-shadow/pinna `FoaBinauralDecoder`, exact 64-byte POD `AcousticEnvProbe` ray-tracing contract (`SpatialAcousticProcessor`), and CPU SIMD 2D `Fdtd2DSolver` with PML and CFL enforcement.

### 2. Shared Base PAL (`deps/stolas`) & Phoenix Domain PAL (`pal/`)

All OS, threading, audio hardware, codec, and GPU runtime calls route through strict C11 (`-std=c11 -Wall -Wextra -Werror`, verified under Clang ASan/UBSan + TSan) exposed exclusively through `src/phx_core/pal*.mojo`:

- **Base PAL via `deps/stolas` (`deps/stolas/pal/stolas_os.c`, `stolas_jobs.c` + adapter `pal/phx_pal.h`):** Aligned allocator, monotonic clock/CPU/RSS, lock-free work-stealing job pool, dedicated async stage threads, bounded MPMC ring queues, atomic refcounted CoW buffers, safe `mmap`/buffered file I/O, `EINTR`-aware stream pipe reader, async-signal-safe `SIGINT`/`SIGTERM` handlers, and official DLPack v1.0 descriptors.
- **Native Hardware Audio I/O (`pal/phx_audio_abi.h`, `pal/phx_audio_io.{h,c}`, `pal/phx_audio_backends.c`, `pal/phx_audio_stream.c`):** Strict `<= 4`-arg C11 ABI (`phoenix-audio.pc`), hardware **FTZ+DAZ** enabled on RT callbacks, 100% runtime `dlopen` for **Linux PipeWire 0.3** (quantum 64–256, duplex, MIDI port), **Linux ALSA** (`snd_pcm_mmap_*` + `SCHED_FIFO`), **Win32 WASAPI** (`IAudioClient3`/Exclusive + MMCSS `"Pro Audio"`), **macOS CoreAudio** (`AudioUnit` `DefaultOutput` via `AudioToolbox.framework`), **Android `AAudio`** (`libaaudio.so` low-latency float32 callback), deterministic **Null** backend, and background lock-free WAV file streamer into 64B SPSC rings.
- **GPU Compute & Hardware Video (`pal/phx_gpu.c`, `pal/phx_vk.c`, `pal/phx_vk_fdtd.c`, `pal/phx_codecs*.c`, `pal/phx_nvcodec.c`):** Runtime `dlopen` CUDA Driver + NVRTC JIT (`kDLCUDA` DLPack v1.0), cross-vendor **Vulkan 1.1+ Compute SPIR-V** for both video filters (`pal/phx_vk_spv.h`) and 2D/3D acoustic FDTD IR baking (`pal/shaders/fdtd_wave.comp` → `pal/phx_vk_fdtd_spv.h`), BSD software codecs (`dav1d`, `SVT-AV1`, `OpenH264`, `libopus`, `libFLAC`), and runtime `NVDEC`/`NVENC` zero-copy VRAM transcoding.

The hygiene gate limits handwritten files in `pal/` to 800 lines. `phx_audio_backends.c` includes one private header per platform backend and stays a single translation unit, because other projects compile it by name. `phx_gpu.c` and `phx_vk.c` do the same so that their state remains `static`. The codecs share no state, so AV1, H.264 and audio have separate sources. The packaged include directory leaves the private headers out.

A started audio stream survives the loss of its output device. The callback pauses, `phx_audio_stream_is_lost` returns 1, and the stream tries to open the device again every 100 ms with the sample rate and channel count it already had. On Linux, macOS and Android a separate thread does this, because a stream cannot be closed from its own callback and threads created by an ALSA plugin would inherit `SCHED_FIFO`. On Windows the WASAPI thread does it, and the audio engine converts if the new endpoint mixes in another format. PipeWire streams already move between sinks, so there it covers a restarted server. The [recovery test](../tests/test_audio_recovery.c) scripts these failures for ALSA and PipeWire.

A CPU strip dispatch may give work to a subset of the pool. Every live worker must finish observing that batch before the caller reuses the stack context or changes the thread limit. The [dispatch test](../tests/test_dispatch.c) alternates requests for 2, 8, 2, 4, 8 and 3 threads and checks each row exactly once.

### 3. Streaming Recording, Linear Mipmaps & Acoustic IR Baking (`src/phx_cli/`)

- **`phoenix record`:** Reads `RGBA8`/`BGRA8`/`RGB24`/`NV12` frames from `stdin` or named pipes in O(1) RAM, optionally muxes PCM → Opus, and finalizes Faststart MP4 cleanly on EOF/`SIGINT`/`SIGTERM`.
- **`phoenix mipgen`:** Pure-Mojo PNG codec + IEC 61966-2-1 linear-space Lanczos3/Bilinear mipchains, `--normal-map` renormalization, and 64B-aligned `.phxmip` output.
- **`phoenix acoustic-bake`:** Places room walls, interior diffraction obstacles, source, and receiver; solves 2D CPU SIMD or 2D/3D Vulkan Compute SPIR-V FDTD under strict CFL stability bounds; and exports normalized IEEE Float32 WAV IRs directly usable by `PartitionedConvolver`.
