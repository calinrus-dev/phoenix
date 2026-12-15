"""Zero-copy Hardware Video Codecs: NVDEC (VRAM NV12 output) and NVENC (VRAM NV12 input)."""

from std.benchmark import keep
from phx_core import (
    BufferRef,
    PHX_CODEC_AGAIN,
    PHX_CODEC_OK,
    PHX_HWCAP_NVDEC,
    PHX_HWCAP_NVENC,
    PHX_HW_CODEC_AV1,
    PHX_HW_CODEC_H264,
    PHX_HW_CODEC_HEVC,
    PIX_YUV420P,
    PKT_FLAG_KEYFRAME,
    PKT_FLAG_NONE,
    Packet,
    Rational64,
    VideoFrame,
    copy_bytes,
    pal_nvcodec_caps,
    pal_nvcodec_last_error,
    pal_nvdec_close,
    pal_nvdec_map_vram,
    pal_nvdec_open,
    pal_nvdec_send,
    pal_nvdec_unmap_vram,
    pal_nvenc_close,
    pal_nvenc_encode_host_yuv420,
    pal_nvenc_encode_vram,
    pal_nvenc_input_pitch,
    pal_nvenc_input_uv_dev,
    pal_nvenc_input_y_dev,
    pal_nvenc_open,
)


def has_nvdec() -> Bool:
    return (pal_nvcodec_caps() & PHX_HWCAP_NVDEC) != 0


def has_nvenc() -> Bool:
    return (pal_nvcodec_caps() & PHX_HWCAP_NVENC) != 0


@fieldwise_init
struct NvDecVramSurface(Copyable, Movable, TrivialRegisterPassable):
    """Borrowed NVDEC hardware NV12 surface in VRAM (must call dec.unmap_vram(surf))."""

    var y_dev_ptr: UInt64
    var uv_dev_ptr: UInt64
    var pitch: Int
    var width: Int
    var height: Int
    var pts: Int64


struct NvDecoder(Movable):
    """RAII NVIDIA NVDEC hardware video decoder outputting zero-copy VRAM NV12 surfaces."""

    var handle: Int

    def __init__(out self, codec_id: Int32 = PHX_HW_CODEC_H264) raises:
        var h = pal_nvdec_open(codec_id)
        if h == 0:
            raise Error("Failed to open NVDEC hardware decoder: " + pal_nvcodec_last_error())
        self.handle = h

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle

    def __deinit__(deinit self):
        pal_nvdec_close(self.handle)

    def send_packet(self, data_addr: Int, byte_len: Int, pts: Int64, eos: Bool = False) raises:
        var rc = pal_nvdec_send(
            self.handle, data_addr, UInt32(byte_len), pts, Int32(1 if eos else 0)
        )
        if rc != PHX_CODEC_OK:
            raise Error("NVDEC parse/decode failed: " + pal_nvcodec_last_error())

    def map_vram_frame(self) raises -> Optional[NvDecVramSurface]:
        var slots = List[Int64](length=5, fill=0)  # 40 bytes = sizeof(PhxNvDecFrame)
        var rc = pal_nvdec_map_vram(self.handle, Int(slots.unsafe_ptr()))
        if rc == PHX_CODEC_AGAIN:
            keep(slots)
            return None
        if rc != PHX_CODEC_OK:
            keep(slots)
            raise Error("NVDEC map VRAM frame failed: " + pal_nvcodec_last_error())
        var y_dev = UInt64(slots[0])
        var uv_dev = UInt64(slots[1])
        var p32 = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=Int(slots.unsafe_ptr()))
        var pitch = Int(p32[unsafe_offset=4])
        var w = Int(p32[unsafe_offset=5])
        var h = Int(p32[unsafe_offset=6])
        var pts = slots[4]
        keep(slots)
        return NvDecVramSurface(y_dev, uv_dev, pitch, w, h, pts)

    def unmap_vram_frame(self, surf: NvDecVramSurface):
        pal_nvdec_unmap_vram(self.handle, surf.y_dev_ptr)


struct NvEncoder(Movable):
    """RAII NVIDIA NVENC hardware encoder (H.264/HEVC) consuming zero-copy VRAM NV12 surfaces."""

    var handle: Int
    var codec_id: Int32
    var width: Int
    var height: Int
    var timebase: Rational64
    var group_id: UInt64
    var object_id: UInt64

    def __init__(
        out self,
        width: Int,
        height: Int,
        codec_id: Int32 = PHX_HW_CODEC_H264,
        fps_num: Int = 30,
        fps_den: Int = 1,
        bitrate_bps: Int = 4000000,
        keyint: Int = 60,
        preset: Int = 4,
    ) raises:
        var h = pal_nvenc_open(
            codec_id,
            Int32(width),
            Int32(height),
            Int32(fps_num),
            Int32(fps_den),
            Int32(bitrate_bps),
            Int32(keyint),
            Int32(preset),
        )
        if h == 0:
            raise Error("Failed to open NVENC hardware encoder: " + pal_nvcodec_last_error())
        self.handle = h
        self.codec_id = codec_id
        self.width = width
        self.height = height
        self.timebase = Rational64(Int64(fps_den), Int64(fps_num))
        self.group_id = 0
        self.object_id = 0

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.codec_id = move.codec_id
        self.width = move.width
        self.height = move.height
        self.timebase = move.timebase
        self.group_id = move.group_id
        self.object_id = move.object_id

    def __deinit__(deinit self):
        pal_nvenc_close(self.handle)

    @always_inline
    def input_y_dev(self) -> UInt64:
        return pal_nvenc_input_y_dev(self.handle)

    @always_inline
    def input_uv_dev(self) -> UInt64:
        return pal_nvenc_input_uv_dev(self.handle)

    @always_inline
    def input_pitch(self) -> Int:
        return Int(pal_nvenc_input_pitch(self.handle))

    def _unpack_pkt(mut self, ref slots: List[Int64]) raises -> Packet:
        var data_addr = Int(slots[0])
        var p32 = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=Int(slots.unsafe_ptr()))
        var sz = Int(p32[unsafe_offset=2])
        var pts = slots[2]
        var dts = slots[3]
        var is_kf = p32[unsafe_offset=8] != 0
        keep(slots)
        var buf = BufferRef(sz if sz > 0 else 1)
        if sz > 0 and data_addr != 0:
            copy_bytes(buf.data_addr(), data_addr, sz)
        var flags = PKT_FLAG_KEYFRAME if is_kf else PKT_FLAG_NONE
        var gid = self.group_id
        var oid = self.object_id
        if is_kf:
            self.group_id += 1
            self.object_id = 0
            gid = self.group_id
            oid = 0
        else:
            self.object_id += 1
        return Packet(
            buf^, sz, pts=pts, dts=dts, duration=1, timebase=self.timebase,
            stream_index=0, group_id=gid, object_id=oid, flags=flags,
        )

    def encode_vram_input(mut self, pts: Int64) raises -> Optional[Packet]:
        """Encodes whatever NV12 frame was written into input_y_dev()/input_uv_dev() in VRAM."""
        var slots = List[Int64](length=5, fill=0)
        var rc = pal_nvenc_encode_vram(self.handle, pts, Int(slots.unsafe_ptr()))
        if rc == PHX_CODEC_AGAIN:
            keep(slots)
            return None
        if rc != PHX_CODEC_OK:
            keep(slots)
            raise Error("NVENC VRAM encode failed: " + pal_nvcodec_last_error())
        return self._unpack_pkt(slots)

    def encode_host_frame(mut self, ref frame: VideoFrame, pts: Int64) raises -> Optional[Packet]:
        if frame.format.pixel_format != PIX_YUV420P:
            raise Error("NVENC host encode requires YUV420p input frame")
        var slots = List[Int64](length=5, fill=0)
        var rc = pal_nvenc_encode_host_yuv420(
            self.handle,
            frame.plane_addr(0), Int32(frame.p0.stride),
            frame.plane_addr(1), Int32(frame.p1.stride),
            frame.plane_addr(2), Int32(frame.p2.stride),
            pts, Int(slots.unsafe_ptr()),
        )
        keep(frame)
        if rc == PHX_CODEC_AGAIN:
            keep(slots)
            return None
        if rc != PHX_CODEC_OK:
            keep(slots)
            raise Error("NVENC host encode failed: " + pal_nvcodec_last_error())
        return self._unpack_pkt(slots)
