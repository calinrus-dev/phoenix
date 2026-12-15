# Contributing to Phoenix

## Engineering Rules

1. **Focused Pull Requests:** Keep each PR scoped to one clear change. Avoid speculative abstractions, dead branches, and formatting churn.
2. **Clean-Room Licensing:** Phoenix is dual-licensed under `MIT OR Apache-2.0`. Do not copy or translate LGPL/GPL code from FFmpeg or other copyleft media suites. Implement from public specifications (ITU-R BT.601/709/2020, ITU-R BS.1770-4, ISO/IEC 14496-12, YUV4MPEG2, RIFF/WAV, IVF, DLPack v1.0).
3. **Architecture & Layering:** Preserve the unidirectional package DAG (`phx_core` -> `{phx_io, phx_dsp}` -> `phx_graph` -> `phx_cli`) and the single C11 FFI boundary in `src/phx_core/pal.mojo`.
4. **No Unverified Performance Claims:** Any optimization PR must include before/after benchmark data with `MAE` / `PSNR` accuracy checks under both single-thread (`--threads 1`) and multi-thread execution.

## Required Checks

```bash
pixi run test
```

This runs:
1. `scripts/check_hygiene.py` — file-size limits, strict unidirectional imports, single FFI boundary, zero Python in `src/`, valid doc links.
2. `scripts/build.py --test-pal` — strict C11 compilation (`-Wall -Wextra -Werror`) plus Clang ASan/UBSan stress tests for the atomic strip pool, `mmap`/pipe I/O, and 64B allocator.
3. `scripts/check_standalone.py` — isolated compilation of `phx_core`, `phx_io`, `phx_dsp`, and `phx_graph` with only their allowed dependencies.
4. Full Mojo 1.2 test suite (`core`, `io`, `dsp`, `graph`, `cli`) compiled with `--Werror`.

## License

Unless explicitly stated otherwise, any contribution intentionally submitted for inclusion in Phoenix is dual-licensed under `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE)), without additional terms or conditions.
