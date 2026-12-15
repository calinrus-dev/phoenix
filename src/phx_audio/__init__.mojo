"""Freestanding Phoenix Audio DSP Package (`phx_audio` — zero PAL, zero CUDA, zero OS I/O).

Compiles standalone via `mojo precompile --Werror` with only Mojo stdlib math/SIMD primitives.
"""

from .biquad import (
    AudioMetrics,
    BiquadCoeffs,
    FusedAudioPlan,
    MAX_BIQUADS,
    execute_fused_audio_f32,
)
from .limiter import (
    TP_OS_FACTOR,
    TP_PHASE_TAPS,
    TruePeakLimiter,
    measure_true_peak_dbtp,
)
from .resampler import (
    RESAMP_HALF,
    RESAMP_PHASES,
    RESAMP_TAPS,
    PolyphaseResampler,
)
from .spatial import ConstantPowerPanner, DistanceOcclusionFilter
from .wav_mem import (
    WAV_FORMAT_F32,
    WAV_FORMAT_PCM_S16,
    WAV_HEADER_SIZE,
    WavHeader,
    decode_wav_memory_to_f32,
    encode_wav_f32_to_memory,
    parse_wav_memory,
    wav_encoded_size,
    write_wav_header_memory,
)
