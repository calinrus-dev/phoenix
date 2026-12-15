# GPU & Accelerator Architecture

Phoenix separates **device-agnostic pixel/DSP math** from **hardware execution schedules** and enforces **explicit memory domains** (`HostLinear`, `DeviceGPU`, `ExternalDMA`) at graph compile time.

## Explicit Memory-Domain Type Safety

`phx_graph` models every edge's `MemoryDomain` explicitly:

- Operations (`crop`, `to_rgb`, `grade`, `clamp`, `scale`, `to_yuv420`) execute on **either** `HostLinear` (CPU AVX2 SIMD) or `DeviceGPU` (CUDA/NVRTC GPU kernels).
- Ending a graph in `DeviceGPU` when writing to a host sink fails graph validation unless an explicit `to_host()` transfer is present. Phoenix never silently injects hidden `hwdownload` / `hwupload` PCIe transfers.
- Passing `--gpu` to `phoenix run` or `phoenix transcode` explicitly wraps the filter stage in `to_device() |> ... |> to_host()`.

## v0.3 Active CUDA Driver + NVRTC JIT Backend (`pal/phx_gpu.c` + `phx_dsp/gpu_pipeline.mojo`)

To keep default builds lightweight and portable across CPU-only hosts (such as CI runners) while unlocking full native GPU acceleration on NVIDIA workstations:

1. **Zero Link-Time GPU Dependency:** `pal/phx_gpu.c` dynamically loads `libcuda.so.1` and `libnvrtc.so` via `dlopen`. On CPU-only hosts, `phoenix devices` reports `GPU: none (CPU-only host)` with zero link or runtime errors.
2. **Primary Context & Zero-Copy `kDLCUDA` DLPack v1.0:** Uses `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent` (ABI-stable across CUDA 7–13+) so refcounted `GpuBufferRef` allocations export directly as **official `DLManagedTensorVersioned` v1.0 (`kDLCUDA`)** tensors consumable zero-copy by PyTorch, JAX, or MAX.
3. **NVRTC SM-Targeted JIT + FNV-1a Disk Cache:** Fused CUDA kernels (`phx_k_fused_noscale_rgb`, `phx_k_fused_noscale_yuv420`, `phx_k_h_yuv_scale`, `phx_k_v_scale_rgb`, `phx_k_v_scale_yuv420`) compile once for the detected compute capability (e.g. `compute_86` on RTX 3070 Ti) and cache compiled PTX in `/tmp/phoenix_ptx_sm<M><m>_<hash>.ptx` keyed by the kernel source hash.
4. **Verified Sub-LSB Accuracy:** On NVIDIA RTX 3070 Ti (SM 8.6), GPU fused `YUV420p -> Lanczos3 -> Affine Grade -> Gamma` matches the CPU AVX2 reference within **`MAE_rgb = 0.376 LSB`** and **`MAE_y = 0.061 LSB`**.

## Measured GPU Performance (RTX 3070 Ti Laptop GPU, 1080p 60 frames)

| Mode | Wall Time (60f 1080p) | Throughput | Speedup vs 20T CPU AVX2 (`137.75 ms`) |
| :--- | :---: | :---: | :---: |
| **VRAM-Resident Fused Grade + Gamma** | **5.61 ms** | **10,700 FPS** (`22.2 Gpix/s`) | **24.6x** |
| **VRAM-Resident Fused Lanczos3 + Grade + Gamma** | **19.70 ms** | **3,045 FPS** | **6.99x** |
| **PCIe Round-Trip (`H2D + Lanczos3 + Grade + D2H`)** | **45.27 ms** | **1,325 FPS** | **3.04x** |

*Note on short CLI clips:* Cold NVIDIA CUDA driver context initialization adds ~235 ms once per CLI process. GPU execution wins decisively on sustained multi-second/long-form streams, VRAM-resident AI preprocessing (`kDLCUDA` DLPack), and upcoming end-to-end hardware decode/encode pipelines.

## Next Accelerator Milestones (v0.4)

1. **Zero-Copy Hardware Codecs (NVDEC/NVENC + Vulkan Video `VK_KHR_video_*`):** Keep decoded surfaces in `DeviceGPU` / `ExternalDMA` VRAM straight through fused GPU filters into hardware encoders without touching PCIe.
2. **Vulkan Compute Cross-Vendor Backend:** Bring the same fused GPU pipeline to AMD, Intel Arc, and Apple Silicon GPUs under `MemoryDomain.DeviceGPU`.
