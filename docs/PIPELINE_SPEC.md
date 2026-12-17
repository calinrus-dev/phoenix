# Phoenix Pipeline Specification (`.phx` & `--pipe`)

Phoenix replaces position-dependent CLI flags and untyped filtergraph strings with a single left-to-right typed pipeline grammar. Every stage validates input format, color metadata, and memory domain before a single pixel or sample is processed.

## 1. Inline CLI Pipelines (`-p` / `--pipe`)

Stages execute strictly left to right via the pipe operator `|>`:

```bash
phoenix run input.y4m -o output.y4m \
  -p "crop(x=160, y=90, w=1600, h=900) |> to_rgb(matrix=bt709, range=limited) |> grade(gain=1.15, bias=0.02, contrast=1.08, gamma=0.92) |> scale(960x540, filter=bilinear) |> to_yuv420(matrix=bt709, range=limited)"
```

Audio example:

```bash
phoenix run master.wav -o processed.wav \
  -p "gain(db=-1.5) |> eq_lowshelf(freq=120, gain_db=2.0, q=0.707) |> eq_peak(freq=1000, gain_db=-1.5, q=1.4) |> eq_highshelf(freq=8000, gain_db=1.5, q=0.707) |> width(amount=1.15) |> measure_lufs()"
```

## 2. Declarative `.phx` DAG Files

`.phx` files support named intermediate streams and multi-output fan-out without redundant decoding or copying:

```phx
in  src = file("input.y4m")
let rgb = src
  |> crop(x=160, y=90, w=1600, h=900)
  |> to_rgb(matrix=bt709, range=limited)
  |> grade(gain=1.1, contrast=1.05, gamma=0.95)

out hd  = rgb |> scale(1920x1080, filter=lanczos3) |> to_yuv420(matrix=bt709, range=limited) |> write("out_1080p.y4m")
out low = rgb |> scale(640x360, filter=bilinear)   |> to_yuv420(matrix=bt709, range=limited) |> write("preview.y4m")
```

## 3. Supported Pipeline Operations

*(In addition to declarative `-p`/`.phx` filter pipelines below, the CLI provides dedicated subcommands for streaming raw capture `phoenix record`, linear-space GPU texture mipmap generation `phoenix mipgen`, and 2D/3D CPU/Vulkan acoustic IR baking `phoenix acoustic-bake`.)*

### Video Operations
| Operation | Parameters | Domain / Format Contract | Optimization Behavior |
| :--- | :--- | :--- | :--- |
| `crop` | `x`, `y`, `w`, `h` | `YUV420p` (even `x, y, w, h` required for zero-copy fold), `RGB24`, `RGBA`, `RGBF32P` | Folded to zero-copy view offset |
| `to_rgb` | `matrix=bt601\|bt709\|bt2020`, `range=limited\|full` | `YUV420p` -> planar `RGBF32` (strip) or `RGB24`/`RGBA` | Fused into strip loader or `Int16` SIMD fast path |
| `grade` | `gain`, `bias`, `contrast`, `gamma` | `RGB` domain only (rejected on raw YUV!) | Adjacent linear terms collapse into 1 affine transform; `gamma` runs in fused strip pass |
| `clamp` | `min`, `max` | `RGB` domain | Algebraic barrier, stays inside same L1 strip |
| `scale` | `WxH` or `w=..., h=...`, `filter=bilinear\|lanczos3` | `RGB` or `YUV420p` | Separable sliding-window 8-line ring buffer (pixel-center mapped) |
| `to_yuv420` | `matrix=bt601\|bt709\|bt2020`, `range=limited\|full` | `RGB` -> `YUV420p` | Fused into strip store pass |
| `to_device` / `to_host` | `domain=gpu\|cpu` | Explicit memory-domain transfer node | Required whenever crossing `HostLinear` <-> `DeviceGPU` |

CPU video stages may change the thread limit between batches. Each output row must be processed exactly once, including when a small batch follows a larger one.

### Audio Operations
| Operation | Parameters | Precision Contract | Optimization Behavior |
| :--- | :--- | :--- | :--- |
| `gain` | `db` or `linear` | `Float32` / `PCM16` | Fused into single-pass L1 audio block |
| `eq_lowshelf` | `freq`, `gain_db`, `q` | `Float64` Transposed Direct Form II state | Fused into single-pass cascade |
| `eq_peak` | `freq`, `gain_db`, `q` | `Float64` Transposed Direct Form II state | Fused into single-pass cascade |
| `eq_highshelf` | `freq`, `gain_db`, `q` | `Float64` Transposed Direct Form II state | Fused into single-pass cascade |
| `width` | `amount` (`0.0`=mono, `1.0`=original, `>1.0`=wider) | Stereo Mid/Side matrix | Fused into single-pass L1 audio block |
| `measure_lufs` | *(none)* | ITU-R BS.1770-4 (`Float64` K-weighting, 400 ms / 75% overlap / `-70` & `-10` gates) | Zero-copy fused side-tap meter (no extra pass) |

## 4. Compile-Style Inspection (`--explain` / `phoenix graph`)

Running with `--explain` or `--dry-run` validates the graph and prints:
- Every node's resolved format, color matrix, range, and memory domain
- Every optimization pass applied (zero-copy crop views, affine matrix collapses, fused stages)
- Memory budget (`intermediate frame buffers: 0 B`, `L1 strip scratch/thread`, and sliding-window ring buffer size)
