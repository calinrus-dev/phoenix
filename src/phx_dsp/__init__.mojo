"""Standalone Phoenix SIMD DSP Package (`phx_dsp`, depends only on `phx_core`)."""

from .audio_dsp import (
    AudioMetrics,
    BiquadCoeffs,
    ConstantPowerPanner,
    DistanceOcclusionFilter,
    FusedAudioPlan,
    MAX_BIQUADS,
    PolyphaseResampler,
    TruePeakLimiter,
    execute_fused_audio_f32,
    measure_true_peak_dbtp,
)
from .color_math import (
    AffineRgb3x4,
    ColorCoeffs,
    FixedYuvCoeffs,
    GAMMA_LUT_SIZE,
    GammaLut,
    mulhrs_i16,
    yuv_to_rgb_f64_ref,
    yuv_to_rgb_i16_simd,
)
from .gpu_pipeline import (
    GpuDeviceInfo,
    GpuPipelineRunner,
    GpuVideoFrame,
    VkDeviceInfo,
    execute_gpu_fused_vram,
    execute_gpu_nv12_vram,
    execute_vk_video_plan_host,
    gpu_init_device,
    gpu_sync_stream,
    probe_gpu_device,
    probe_vk_device,
)
from .mipgen import (
    MIP_FLAG_NORMAL_MAP,
    MIP_FLAG_PREMULT_ALPHA,
    MIP_FLAG_SRGB,
    MipChain,
    generate_mipchain_rgba8,
    linear_to_srgb_u8,
    srgb_u8_to_linear,
)
from .raw_ingest import (
    gpu_nv12_pack_pitch,
    gpu_packed_rgb_to_nv12,
    nv12_to_yuv420p,
    packed_rgb_to_yuv420p,
)
from .resampler import FILTER_BILINEAR, FILTER_LANCZOS3, ResamplePlan1D
from .strip_engine import (
    RING_SLOTS,
    STRIP_W,
    FusedVideoPlan,
    execute_fused_yuv420_pipeline,
    yuv420p_to_rgb24_fast,
)
