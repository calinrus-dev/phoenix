# Contributing to Phoenix

## Engineering Rules

1. **Focused Pull Requests:** Keep each PR scoped to one clear change. Avoid speculative abstractions, dead branches, and formatting churn.
2. **Clean-Room Licensing:** Phoenix is dual-licensed under `MIT OR Apache-2.0`. Do not copy or translate LGPL/GPL code from FFmpeg or link `libav*`, `miniaudio`, `FMOD`, `Wwise`, or `JUCE`. Implement from public specifications (ITU-R BT.601/709/2020, ITU-R BS.1770-4, ISO/IEC 14496-12, Matroska/EBML, YUV4MPEG2, RIFF/WAV, IVF, PNG/RFC 1950–1951, DLPack v1.0).
3. **Architecture & Layering:** Preserve the unidirectional package DAG (`phx_audio` [0 deps, zero PAL/heap] + `phx_core` -> `{phx_io, phx_dsp, phx_codec}` -> `phx_graph` -> `phx_cli`), shared base PAL via `deps/stolas`, and the single C11 FFI boundary in `src/phx_core/pal*.mojo`.
4. **Documentation Parity (Mandatory):** Update `README.md`, `docs/ARCHITECTURE.md`, `docs/GPU_ARCHITECTURE.md`, `docs/PIPELINE_SPEC.md`, `docs/ROADMAP.md`, `AGENTS.md`, and `CONTRIBUTING.md` in the same PR whenever modules, CLI flags, codecs, GPU/audio backends, submodules, or verification gates change.
5. **No Unverified Performance Claims:** Any optimization PR must include before/after benchmark data with `MAE` / `PSNR` accuracy checks under both single-thread (`--threads 1`) and multi-thread execution.

## Required Checks

```bash
pixi run test
```

This runs all 14 verification gates:
1. `scripts/check_hygiene.py` checks the 800-line limit on Mojo sources and handwritten `pal/` files, strict unidirectional imports, the single FFI boundary, zero Python in `src/` and doc links.
2. `scripts/build.py --test-pal` compiles the C11 PAL with warnings as errors and runs ASan/UBSan checks. TSan covers the 1M-message SPSC audio ring and 600 strip dispatches with changing thread limits. On Linux both sanitizer builds also run the lost audio device test.
3. `scripts/check_standalone.py` — isolated compilation of all 6 standalone packages (`phx_audio`, `phx_core`, `phx_io`, `phx_dsp`, `phx_codec`, `phx_graph`) with only their allowed dependencies.
4. Full Mojo 1.2 test suite (`audio`, `clips`, `core`, `io`, `dsp`, `codec`, `graph`, `cli`), 198 container fuzz tests, 18 FFmpeg interop tests, and out-of-tree zero-PAL/zero-heap (`llvm-nm -u`) `phx_audio` consumer test compiled with `--Werror`.

## License

Unless explicitly stated otherwise, any contribution intentionally submitted for inclusion in Phoenix is dual-licensed under `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE)), without additional terms or conditions.
