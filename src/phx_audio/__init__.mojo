"""Freestanding Zero-Heap Phoenix Audio DSP, DAW, Wave Physics & 3D Acoustics (`phx_audio`).

Compiles standalone with `mojo precompile --Werror` and imports cleanly into freestanding game
engines, audio DAWs, and RT callbacks without linking `libphoenix_pal.a`, CUDA, or OS allocators.
"""

from .ambisonics import (
    AMBI_CH,
    AcousticEnvProbe,
    FoaBinauralDecoder,
    FoaBus,
    SpatialAcousticProcessor,
)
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
    span_imm,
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
from .clips import (
    BUS_MASTER,
    BUS_MUSIC,
    BUS_SFX,
    ClipBank,
    ClipId,
    ClipMixer,
    VoiceHandle,
    db_to_linear,
)
from .clock import (
    AudioEvent,
    BlockTransportSlice,
    EV_CC,
    EV_NOP,
    EV_NOTE_OFF,
    EV_NOTE_ON,
    EV_PARAM_RAMP,
    EV_PITCH_BEND,
    EV_TRANSPORT_PLAY,
    EV_TRANSPORT_SEEK,
    EV_TRANSPORT_STOP,
    EventBlockBuffer,
    MusicalClock,
)
from .convolver import PartitionedConvolver
from .engine import (
    AudioEngine,
    MAX_MIXER_BUSES,
    MAX_REGISTERED_CLIPS,
    MAX_REGISTERED_STREAMS,
    MixerBus,
)
from .fdtd import (
    FDTD_CFL_2D_MAX,
    FDTD_CFL_3D_MAX,
    FDTD_SPEED_OF_SOUND,
    Fdtd2DSolver,
    fdtd_cfl_number,
    fdtd_min_stable_dx,
)
from .fft import Radix2Fft
from .graph import (
    AudioGraph,
    EDGE_AUDIO,
    EDGE_SIDECHAIN,
    MAX_DAG_EDGES,
    MAX_DAG_NODES,
    NODE_DELAY_FIXED,
    NODE_DYNAMICS,
    NODE_GAIN,
    NODE_INPUT,
    NODE_MIX_SUM,
    NODE_OUTPUT,
    NODE_SATURATOR,
    NODE_SVF,
)
from .limiter import (
    TP_OS_FACTOR,
    TP_PHASE_TAPS,
    TruePeakLimiter,
    measure_true_peak_dbtp,
)
from .physics_synth import (
    MAT_GLASS,
    MAT_METAL,
    MAT_STONE,
    MAT_WOOD,
    ModalSynthSimd,
    WaveguideString,
    WaveguideTube,
)
from .resampler import (
    PolyphaseResampler,
    RESAMP_PHASES,
    RESAMP_TAPS,
)
from .reverb import FDN_MAX_LINES, FdnReverb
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
from .studio_dsp import (
    AdaaSaturator,
    CytomicSvf,
    DELAY_HERMITE,
    DELAY_THIRAN,
    DYN_COMPRESSOR,
    DYN_GATE,
    DYN_LIMITER,
    FractionalStereoDelay,
    SVF_BP,
    SVF_HIGH_SHELF,
    SVF_HP,
    SVF_LOW_SHELF,
    SVF_LP,
    SVF_NOTCH,
    SVF_PEAK,
    StereoChorusFlanger,
    VcaDynamics,
)
from .synth import (
    PolySynthSimd8,
    SYNTH_W,
    WAVE_SAW,
    WAVE_SINE,
    WAVE_SQUARE,
    WAVE_TRIANGLE,
    WAVE_WAVETABLE,
    WavetableBank,
)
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
