"""Standalone Phoenix SIMD DSP Package (`phx_dsp`, depends only on `phx_core`)."""

from .audio_dsp import (
    AudioMetrics,
    BiquadCoeffs,
    FusedAudioPlan,
    MAX_BIQUADS,
    execute_fused_audio_f32,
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
from .resampler import FILTER_BILINEAR, FILTER_LANCZOS3, ResamplePlan1D
from .strip_engine import (
    RING_SLOTS,
    STRIP_W,
    FusedVideoPlan,
    execute_fused_yuv420_pipeline,
    yuv420p_to_rgb24_fast,
)
