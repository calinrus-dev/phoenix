# GPU & Accelerator Architecture

Phoenix separates **device-agnostic pixel/DSP math** from **hardware execution schedules** and enforces **explicit memory domains** (`HostLinear`, `DeviceGPU`, `ExternalDMA`) at graph compile time.

## Explicit Memory-Domain Type Safety

`phx_graph` models every edge's `MemoryDomain` explicitly:

- Operations (`crop`, `to_rgb`, `grade`, `clamp`, `scale`, `to_yuv420`) execute on **either** `HostLinear` (CPU AVX2 SIMD) or `DeviceGPU` (CUDA/NVRTC or portable Vulkan Compute SPIR-V).
- Ending a graph in `DeviceGPU` when writing to a host sink fails graph validation unless an explicit `to_host()` transfer is present. Phoenix never silently injects hidden PCIe transfers.
- Passing `--gpu` to `phoenix run` or `phoenix transcode` explicitly wraps the filter stage in `to_device() |> ... |> to_host()`.

The [Stolas worker barrier](ARCHITECTURE.md) covers CPU strip dispatches in `HostLinear`. A transition to `DeviceGPU` still requires an explicit transfer and device synchronization.

## Shipped Accelerator Backends (v0.4)

### 1. CUDA Driver + NVRTC JIT (`pal/phx_gpu.c` + `phx_dsp/gpu_pipeline.mojo`)

- **Zero Link-Time Dependency:** Dynamically loads `libcuda.so.1` and `libnvrtc.so` via `dlopen`. Degrades silently on CPU-only hosts.
- **Primary Context & `kDLCUDA` DLPack v1.0:** Retains the CUDA primary context so refcounted `GpuBufferRef` allocations export directly as official `DLManagedTensorVersioned` v1.0 (`kDLCUDA`) per-plane tensors.
- **SM-Targeted NVRTC JIT + FNV-1a Disk Cache:** Compiles fused YUV420p, NV12, and packed `RGBA8/BGRA8/RGB24 → NV12` kernels from `pal/phx_gpu_kernels.h` once per SM architecture and source hash (`/tmp/phoenix_ptx_sm<M><m>_<hash>.ptx`).
- **Verified Accuracy:** Matches CPU AVX2 reference within **`MAE_rgb = 0.376 LSB`** and **`MAE_y = 0.061 LSB`** on RTX 3070 Ti (SM 8.6).

### 2. Zero-Copy Hardware Video Codecs: NVDEC → CUDA NV12 → NVENC (`pal/phx_nvcodec.c` + `src/phx_codec/hw_codec.mojo`)

- Dynamically loads `libnvcuvid.so.1` and `libnvidia-encode.so.1` via `dlopen` using MIT-licensed NVIDIA Video Codec SDK 13.1 headers (`pal/third_party/nvidia/`), with zero `libav*` linkage and silent fallback on non-NVIDIA hosts.
- Decodes H.264 / HEVC / AV1 straight into NV12 CUDA VRAM (`cuvidMapVideoFrame64`), runs fused 2-pass Lanczos3 + 3×4 Affine Grade + Gamma directly from NVDEC VRAM into NVENC's registered CUDA NV12 input surface (`phx_gpu_exec_nv12_plan`), and encodes H.264 (`avcC`) or HEVC (`hvcC`) into Faststart MP4 or MKV with **zero host pixel copies**.
- Also accelerates `phoenix record --hw --gpu` via direct GPU `RGBA8/BGRA8/RGB24 → NV12` and pitched `NV12` ingest straight into NVENC VRAM.

### 3. Portable Cross-Vendor Vulkan 1.1+ Compute SPIR-V (`pal/phx_vk.c` + `pal/shaders/*.comp`)

- **Zero Link-Time & Zero-Header Dependency:** Defines the minimal `_Static_assert`-checked Vulkan 1.0/1.1 ABI in `pal/phx_vk_abi.h`, embeds precompiled SPIR-V 1.3 bytecode (`pal/phx_vk_spv.h`, generated from `pal/shaders/*.comp` via `scripts/compile_shaders.py`), and dynamically loads `libvulkan.so.1` / `libvulkan.1.dylib` via `dlopen`.
- **Portable Across NVIDIA, AMD, Intel Arc & Apple MoltenVK:** Uses standard packed `uint32` SSBO access without requiring `VK_KHR_8bit_storage`, executes compute shaders into `DEVICE_LOCAL` VRAM, and performs a single `vkCmdCopyBuffer` DMA transfer to `HOST_CACHED` readback staging.
- **`GpuPipelineRunner` Auto-Fallback:** Automatically falls back from CUDA to Vulkan Compute on non-NVIDIA GPUs.
- **Verified Accuracy:** Matches CPU AVX2 reference within **`MAE_y = 0.0604 LSB`** on RTX 3070 Ti (`Vulkan 1.4.357`).

### 4. Portable Vulkan 1.1+ Compute 2D/3D Acoustic FDTD Solver (`pal/phx_vk_fdtd.c` + `pal/shaders/fdtd_wave.comp`)

- **Zero-Header Cross-Vendor Wave Simulation:** Uses runtime `dlopen` Vulkan 1.1+ compute (`libvulkan.so.1` / `vulkan-1.dll` / macOS `libvulkan.1.dylib` + `libMoltenVK.dylib` with automatic `VK_KHR_portability_enumeration` & `VK_KHR_portability_subset` negotiation) with embedded SPIR-V (`pal/phx_vk_fdtd_spv.h`) to solve the discrete 2D/3D acoustic wave equation with absorbing PML boundaries, per-voxel material reflection/absorption, and strict CFL stability validation.
- **CPU/GPU Numerical Parity & Engine Integration:** Verified `< 1e-4` parity against CPU SIMD 2D `Fdtd2DSolver`, exposed both via `phoenix acoustic-bake --dims 2d|3d --gpu` (exporting Float32 WAV IRs for `PartitionedConvolver`) and directly as a C11 ABI (`pal/phx_vk_fdtd.h`, `<= 4` scalar args) for downstream game engines such as Malphas Engine.

## Measured GPU Performance (RTX 3070 Ti Laptop GPU)

| Mode / Backend | Workload | Wall Time | Throughput | Speedup vs Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **CUDA/NVRTC VRAM** | 1080p 60f Fused Grade + Gamma | **5.91 ms** | **10,146 FPS** | **23.7x** vs 20T CPU AVX2 |
| **CUDA/NVRTC VRAM** | 1080p 60f Fused Lanczos3 + Grade | **20.11 ms** | **2,983 FPS** | **6.97x** vs 20T CPU AVX2 |
| **CUDA/NVRTC PCIe RT** | 1080p 60f `H2D + Lanczos3 + Grade + D2H` | **46.00 ms** | **1,304 FPS** | **3.05x** vs 20T CPU AVX2 |
| **Vulkan SPIR-V VRAM** | 1080p 60f Fused Grade + Gamma | **11.04 ms** | **5,434 FPS** | **12.7x** vs 20T CPU AVX2 |
| **Vulkan SPIR-V VRAM** | 1080p 60f Fused Lanczos3 + Grade | **42.71 ms** | **1,405 FPS** | **3.28x** vs 20T CPU AVX2 |
| **Zero-Copy NVDEC+CUDA+NVENC** | 1080p 120f H.264→720p Lanczos3+Grade→H.264 MP4 | **647.6 ms** | **185 FPS** | **2.01x** vs `ffmpeg cuvid+zscale+nvenc` / **1.52x** vs `x264` |

## Remaining Accelerator Roadmap

- **Vulkan Video (`VK_KHR_video_decode_queue` / `VK_KHR_video_encode_queue`):** Cross-vendor zero-copy hardware video decode/encode on AMD, Intel, and NVIDIA sharing `VkImage` surfaces directly with `pal/phx_vk.c`.
- **Vulkan GPU Mipgen & BC7/KTX2 Compute Compression:** GPU-accelerated mipmap generation and BSD block texture compression.
