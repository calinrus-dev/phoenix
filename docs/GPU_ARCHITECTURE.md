# GPU & Accelerator Architecture

Phoenix separates **device-agnostic pixel/DSP math** from **hardware execution schedules**.

## Why v0.1 Defaults to Multi-Core CPU SIMD

PCIe transfer overhead makes naive GPU offloading slower than L1-fused CPU SIMD for file-to-file CLI workloads:

- A single 4K `YUV420p` frame (`12.4 MB`) uploaded to VRAM and downloaded as `RGBA` (`33.2 MB`) transfers `45.6 MB` over PCIe (~2.5–6 ms/frame), plus `150–400 ms` cold context initialization per CLI invocation.
- On an Intel Core i7-12700H (~50 GB/s DRAM bandwidth, 0 ms init), an L1-resident AVX2 strip-streaming pipeline processes the same 4K frame in ~1–2 ms with zero PCIe traffic.

GPU execution wins decisively when frames **stay VRAM-resident end-to-end**:
1. **Hardware Decode -> GPU Fused Compute -> Hardware Encode** (Vulkan Video `VK_KHR_video_decode_queue` / `VK_KHR_video_encode_queue`, or NVDEC -> CUDA/PTX -> NVENC).
2. **Hardware Decode -> GPU Fused Pre-Process -> Multimodal AI Inference** via zero-copy **DLPack v1.0** (`kDLCUDA`) directly into MAX / PyTorch / JAX tensors with zero CPU copies.

## Memory-Domain Type Safety (Active in v0.1)

`phx_graph` models every edge's `MemoryDomain` (`HostLinear`, `DeviceGPU`, `ExternalDMA`) explicitly:

- Connecting a `DeviceGPU` producer to a `HostLinear` consumer fails graph validation unless an explicit `to_host()` / `to_device()` transfer node is inserted.
- Phoenix never silently injects hidden `hwdownload` / `hwupload` PCIe round-trips.

## Shared Math + Optional `[feature.gpu]` (`max`) Roadmap

Standalone `mojo 1.2.0` (`std.mojoc`) keeps default builds small (~43 MB) and CI fast. GPU kernel dispatch (`max.gpu.host.DeviceContext`) is planned as an optional Pixi feature (`[feature.gpu]`) layered over the exact same `@always_inline` math routines in `src/phx_dsp/color_math.mojo`:

1. **v0.2 (`max` Compute Backend):** Optional `[feature.gpu]` compiling `phx_dsp` fused kernels to PTX/ROCm/Metal with 2D SIMT warps, shared-memory halo tiles for Lanczos3, and zero-copy `kDLCUDA` DLPack export.
2. **v0.3 (Vulkan Video + Vulkan Compute):** Cross-vendor zero-copy hardware decode/encode (`VK_KHR_video_*`) and DMA-Buf / `VkImage` import under `MemoryDomain.ExternalDMA`.
