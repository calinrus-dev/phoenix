"""Re-export of freestanding `phx_audio` DSP primitives inside `phx_dsp` for compatibility."""

from phx_audio import (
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
