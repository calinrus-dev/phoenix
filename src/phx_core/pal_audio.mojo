"""Mojo FFI bindings for Phoenix Native Hardware Audio I/O PAL (`pal/phx_audio_abi.h`)."""

from std.benchmark import keep
from std.ffi import external_call

comptime PHX_AUDIO_BACKEND_AUTO: UInt32 = 0
comptime PHX_AUDIO_BACKEND_NULL: UInt32 = 1
comptime PHX_AUDIO_BACKEND_PIPEWIRE: UInt32 = 2
comptime PHX_AUDIO_BACKEND_ALSA: UInt32 = 3
comptime PHX_AUDIO_BACKEND_WASAPI: UInt32 = 4


@always_inline
def _optr(addr: Int) -> Pointer[NoneType, MutUntrackedOrigin]:
    return Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=addr)


def _read_cstr(base_addr: Int, offset: Int, max_len: Int) -> String:
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=base_addr + offset)
    var out = String("")
    for i in range(max_len):
        var b = p[unsafe_offset=i]
        if b == 0:
            break
        out += chr(Int(b))
    return out


struct AudioDeviceProbeResult(Copyable, Movable):
    """Parsed host audio backend & device discovery summary for `phoenix devices`."""

    var pipewire_available: Bool
    var alsa_available: Bool
    var wasapi_available: Bool
    var pipewire_version: String
    var device_ids: List[String]
    var device_names: List[String]
    var device_backends: List[UInt32]

    def __init__(out self):
        self.pipewire_available = False
        self.alsa_available = False
        self.wasapi_available = False
        self.pipewire_version = String("")
        self.device_ids = List[String]()
        self.device_names = List[String]()
        self.device_backends = List[UInt32]()

    def describe(self) -> String:
        var parts = String("")
        if self.pipewire_available:
            parts += "PipeWire " + self.pipewire_version + " (dlopen)"
        if self.alsa_available:
            if parts.byte_length() > 0:
                parts += ", "
            parts += "ALSA MMAP (dlopen)"
        if self.wasapi_available:
            if parts.byte_length() > 0:
                parts += ", "
            parts += "WASAPI IAudioClient3"
        if parts.byte_length() > 0:
            parts += ", "
        parts += "Null-Offline (" + String(len(self.device_ids)) + " devices)"
        return parts


def pal_audio_probe_devices() -> AudioDeviceProbeResult:
    """Queries C11 PAL audio backends (PipeWire / ALSA / WASAPI / Null) via runtime dlopen."""
    # PhxAudioDeviceList layout:
    #   +0: u32 pipewire_available, +4: u32 alsa_available, +8: u32 wasapi_available, +12: u32 device_count
    #   +16: char pipewire_version[48]
    #   +64: PhxAudioDeviceInfo devices[16] (each = 24B u32s + 96B id + 96B name = 216 bytes)
    comptime DEV_STRIDE: Int = 216
    comptime TOTAL_BYTES: Int = 64 + 16 * DEV_STRIDE + 64
    var buf = List[UInt8](length=TOTAL_BYTES, fill=0)
    var base = Int(buf.unsafe_ptr())
    var rc = external_call["phx_audio_probe_devices", Int32](_optr(base))
    var res = AudioDeviceProbeResult()
    if rc != 0:
        keep(buf)
        return res^

    var u32p = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=base)
    res.pipewire_available = u32p[unsafe_offset=0] != 0
    res.alsa_available = u32p[unsafe_offset=1] != 0
    res.wasapi_available = u32p[unsafe_offset=2] != 0
    var dev_cnt = Int(u32p[unsafe_offset=3])
    if dev_cnt > 16:
        dev_cnt = 16
    res.pipewire_version = _read_cstr(base, 16, 48)

    for i in range(dev_cnt):
        var off = 64 + i * DEV_STRIDE
        var du = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=base + off)
        res.device_backends.append(du[unsafe_offset=0])
        res.device_ids.append(_read_cstr(base, off + 24, 96))
        res.device_names.append(_read_cstr(base, off + 120, 96))

    keep(buf)
    return res^
