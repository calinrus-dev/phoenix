# Security Policy

## Reporting a Vulnerability

Media parsers and bitstream decoders process untrusted input by default. Please report suspected out-of-bounds reads/writes, integer overflows, parser crashes, or memory leaks privately via [GitHub Security Advisories](https://github.com/calinrus-dev/phoenix/security/advisories/new) rather than opening a public issue.

Include:
- Affected component (`pal/`, `phx_core`, `phx_io`, `phx_dsp`, `phx_graph`, or `phx_cli`)
- Minimal reproducing input or command
- Expected vs. observed behavior (sanitizer trace if available)

## Scope

Security gates run under Clang AddressSanitizer and UndefinedBehaviorSanitizer (`pal/` tests) and Mojo bounds-checked bitstream parsing (`phx_io`).
