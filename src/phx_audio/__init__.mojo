"""Freestanding Zero-Heap Phoenix Audio DSP & RT Engine (`phx_audio` — zero PAL, zero CRT, zero OS I/O).

Compiles standalone with `mojo precompile --Werror` and imports cleanly into freestanding game
engines, audio DAWs, and RT callbacks without linking `libphoenix_pal.a`, CUDA, or OS allocators.
"""

from .arena import (
    AUDIO_ALIGN,
    AUDIO_SIMD_W,
    AudioArena,
    AudioBlock,
    MAX_BLOCK_CH,
    MAX_BLOCK_FRAMES,
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_EMPTY,
    PHX_AUD_ERR_FORMAT,
    PHX_AUD_ERR_FULL,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
    sanitize_f32_simd,
    sanitize_f64_scalar,
    zero_bytes,
)
from .biquad import (
    AudioMetrics,
    BiquadCoeffs,
    BiquadStereoState,
    FusedAudioPlan,
    MAX_BIQUADS,
    RealtimeLoudnessMeter,
    execute_fused_audio_f32,
)
from .engine import (
    AudioEngine,
    MAX_MIXER_BUSES,
    MAX_REGISTERED_CLIPS,
    MAX_REGISTERED_STREAMS,
    MixerBus,
)
from .limiter import (
    TP_OS_FACTOR,
    TP_PHASE_TAPS,
    TruePeakLimiter,
    measure_true_peak_dbtp,
)
from .resampler import (
    PolyphaseResampler,
    RESAMP_PHASES,
    RESAMP_TAPS,
)
from .ring import (
    AudioCmd,
    AudioCmdRing,
    AudioMeterRing,
    AudioMeterSnapshot,
    AudioPcmRing,
    CMD_BUS_SET_EQ_BAND,
    CMD_BUS_SET_GAIN_PAN,
    CMD_BUS_SET_MUTE_SOLO,
    CMD_BUS_SET_SEND,
    CMD_MASTER_CEILING,
    CMD_NOP,
    CMD_VOICE_PLAY_CLIP,
    CMD_VOICE_PLAY_STREAM,
    CMD_VOICE_SET_GAIN_PAN,
    CMD_VOICE_SET_PITCH,
    CMD_VOICE_STOP,
    SPSC_HEADER_BYTES,
)
from .spatial import ConstantPowerPanner, DistanceOcclusionFilter
from .voices import (
    AudioClipDesc,
    MAX_VOICES_CAP,
    VOICE_SRC_CLIP,
    VOICE_SRC_STREAM,
    VOICE_STATE_IDLE,
    VOICE_STATE_PLAYING,
    VOICE_STATE_RELEASING,
    VoicePool,
    VoiceSlot,
)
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
