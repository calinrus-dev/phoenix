"""Typed video/audio format descriptors with complete 6-field colorimetry and memory domains."""

# Pixel Formats
comptime PIX_UNKNOWN: Int32 = 0
comptime PIX_YUV420P: Int32 = 1
comptime PIX_RGB24: Int32 = 2
comptime PIX_RGBA: Int32 = 3
comptime PIX_RGBF32P: Int32 = 4

# Color Matrices
comptime MATRIX_IDENTITY: Int32 = 0
comptime MATRIX_BT601: Int32 = 1
comptime MATRIX_BT709: Int32 = 2
comptime MATRIX_BT2020: Int32 = 3

# Color Transfer Characteristics
comptime TRANSFER_LINEAR: Int32 = 0
comptime TRANSFER_BT709: Int32 = 1
comptime TRANSFER_SRGB: Int32 = 2
comptime TRANSFER_PQ: Int32 = 3
comptime TRANSFER_HLG: Int32 = 4

# Color Primaries
comptime PRIMARIES_BT601_625: Int32 = 0
comptime PRIMARIES_BT709: Int32 = 1
comptime PRIMARIES_BT2020: Int32 = 2
comptime PRIMARIES_DISPLAY_P3: Int32 = 3

# Color Range (mandatory — prevents silent limited/full mismatch bugs)
comptime RANGE_LIMITED: Int32 = 0
comptime RANGE_FULL: Int32 = 1

# Chroma Sample Location
comptime CHROMA_LEFT: Int32 = 0
comptime CHROMA_CENTER: Int32 = 1
comptime CHROMA_TOP_LEFT: Int32 = 2

# Explicit Memory Domains (zero implicit Host <-> Device transfers)
comptime DOMAIN_HOST_LINEAR: Int32 = 0
comptime DOMAIN_DEVICE_GPU: Int32 = 1
comptime DOMAIN_EXTERNAL_DMA: Int32 = 2

# Audio Sample Formats
comptime SAMPLE_PCM_S16: Int32 = 1
comptime SAMPLE_F32_INTERLEAVED: Int32 = 2
comptime SAMPLE_F32_PLANAR: Int32 = 3


@always_inline
def align_up_64(v: Int) -> Int:
    return (v + 63) & ~63


@fieldwise_init
struct VideoFormat(Copyable, Movable, TrivialRegisterPassable):
    """Complete 6-field video colorimetry/sampling contract plus explicit MemoryDomain."""

    var pixel_format: Int32
    var color_matrix: Int32
    var color_transfer: Int32
    var color_primaries: Int32
    var color_range: Int32
    var chroma_location: Int32
    var domain: Int32

    @staticmethod
    @always_inline
    def yuv420p_bt709(
        color_range: Int32 = RANGE_LIMITED,
        chroma_location: Int32 = CHROMA_LEFT,
        domain: Int32 = DOMAIN_HOST_LINEAR,
    ) -> Self:
        return Self(
            PIX_YUV420P,
            MATRIX_BT709,
            TRANSFER_BT709,
            PRIMARIES_BT709,
            color_range,
            chroma_location,
            domain,
        )

    @staticmethod
    @always_inline
    def yuv420p_bt601(
        color_range: Int32 = RANGE_LIMITED,
        chroma_location: Int32 = CHROMA_LEFT,
        domain: Int32 = DOMAIN_HOST_LINEAR,
    ) -> Self:
        return Self(
            PIX_YUV420P,
            MATRIX_BT601,
            TRANSFER_BT709,
            PRIMARIES_BT601_625,
            color_range,
            chroma_location,
            domain,
        )

    @staticmethod
    @always_inline
    def rgb24_srgb(domain: Int32 = DOMAIN_HOST_LINEAR) -> Self:
        return Self(
            PIX_RGB24,
            MATRIX_IDENTITY,
            TRANSFER_SRGB,
            PRIMARIES_BT709,
            RANGE_FULL,
            CHROMA_CENTER,
            domain,
        )

    @staticmethod
    @always_inline
    def rgba_srgb(domain: Int32 = DOMAIN_HOST_LINEAR) -> Self:
        return Self(
            PIX_RGBA,
            MATRIX_IDENTITY,
            TRANSFER_SRGB,
            PRIMARIES_BT709,
            RANGE_FULL,
            CHROMA_CENTER,
            domain,
        )

    @staticmethod
    @always_inline
    def rgbf32p_linear(domain: Int32 = DOMAIN_HOST_LINEAR) -> Self:
        return Self(
            PIX_RGBF32P,
            MATRIX_IDENTITY,
            TRANSFER_LINEAR,
            PRIMARIES_BT709,
            RANGE_FULL,
            CHROMA_CENTER,
            domain,
        )

    @always_inline
    def is_rgb(self) -> Bool:
        return (
            self.pixel_format == PIX_RGB24
            or self.pixel_format == PIX_RGBA
            or self.pixel_format == PIX_RGBF32P
        )

    @always_inline
    def is_yuv(self) -> Bool:
        return self.pixel_format == PIX_YUV420P

    @always_inline
    def plane_count(self) -> Int:
        if self.pixel_format == PIX_YUV420P or self.pixel_format == PIX_RGBF32P:
            return 3
        if self.pixel_format == PIX_RGB24 or self.pixel_format == PIX_RGBA:
            return 1
        return 0

    def describe(self) -> String:
        return (
            pixel_format_name(self.pixel_format)
            + "/"
            + color_matrix_name(self.color_matrix)
            + "/"
            + color_range_name(self.color_range)
            + "/"
            + chroma_location_name(self.chroma_location)
            + "@"
            + domain_name(self.domain)
        )


@fieldwise_init
struct AudioFormat(Copyable, Movable, TrivialRegisterPassable):
    """Typed PCM/Float audio format with explicit MemoryDomain."""

    var sample_rate: Int
    var channels: Int
    var sample_format: Int32
    var domain: Int32

    @always_inline
    def bytes_per_sample(self) -> Int:
        if self.sample_format == SAMPLE_PCM_S16:
            return 2
        return 4

    def describe(self) -> String:
        return (
            sample_format_name(self.sample_format)
            + " "
            + String(self.sample_rate)
            + "Hz "
            + String(self.channels)
            + "ch@"
            + domain_name(self.domain)
        )


def pixel_format_name(fmt: Int32) -> String:
    if fmt == PIX_YUV420P:
        return "yuv420p"
    if fmt == PIX_RGB24:
        return "rgb24"
    if fmt == PIX_RGBA:
        return "rgba"
    if fmt == PIX_RGBF32P:
        return "rgbf32p"
    return "unknown"


def color_matrix_name(m: Int32) -> String:
    if m == MATRIX_BT601:
        return "bt601"
    if m == MATRIX_BT709:
        return "bt709"
    if m == MATRIX_BT2020:
        return "bt2020"
    return "identity"


def color_range_name(r: Int32) -> String:
    if r == RANGE_FULL:
        return "full"
    return "limited"


def chroma_location_name(c: Int32) -> String:
    if c == CHROMA_CENTER:
        return "center"
    if c == CHROMA_TOP_LEFT:
        return "topleft"
    return "left"


def domain_name(d: Int32) -> String:
    if d == DOMAIN_DEVICE_GPU:
        return "DeviceGPU"
    if d == DOMAIN_EXTERNAL_DMA:
        return "ExternalDMA"
    return "HostLinear"


def sample_format_name(s: Int32) -> String:
    if s == SAMPLE_PCM_S16:
        return "pcm_s16le"
    if s == SAMPLE_F32_INTERLEAVED:
        return "f32le"
    if s == SAMPLE_F32_PLANAR:
        return "f32p"
    return "unknown"
