"""Zero-copy YUV4MPEG2 (.y4m) demuxer over mmap and buffered streaming muxer."""

from phx_core import (
    BufferedWriter,
    CHROMA_CENTER,
    CHROMA_LEFT,
    CHROMA_TOP_LEFT,
    MappedFile,
    PIX_YUV420P,
    RANGE_FULL,
    RANGE_LIMITED,
    Rational64,
    VideoFormat,
    VideoFrame,
)


@fieldwise_init
struct Y4mInfo(Copyable, Movable, TrivialRegisterPassable):
    var width: Int
    var height: Int
    var fps: Rational64
    var sar: Rational64
    var color_range: Int32
    var chroma_location: Int32
    var header_bytes: Int
    var frame_count: Int

    def video_format(self) -> VideoFormat:
        return VideoFormat.yuv420p_bt709(self.color_range, self.chroma_location)


@fieldwise_init
struct Y4mFrameView(Copyable, Movable, TrivialRegisterPassable):
    """Zero-copy direct view of a YUV420p frame inside an mmap-backed Y4M file."""

    var y_addr: Int
    var u_addr: Int
    var v_addr: Int
    var y_stride: Int
    var uv_stride: Int
    var width: Int
    var height: Int
    var frame_index: Int


def _parse_int_slice(ptr: Pointer[UInt8, ImmutAnyOrigin], start: Int, end: Int) raises -> Int:
    if start >= end:
        raise Error("Empty integer field in Y4M header")
    var val: Int = 0
    for i in range(start, end):
        var c = ptr[unsafe_offset=i]
        if c < 48 or c > 57:
            raise Error("Non-digit in Y4M numeric field")
        val = val * 10 + Int(c - 48)
    return val


def _parse_ratio_slice(
    ptr: Pointer[UInt8, ImmutAnyOrigin], start: Int, end: Int
) raises -> Rational64:
    var colon = -1
    for i in range(start, end):
        if ptr[unsafe_offset=i] == 58:  # ':'
            colon = i
            break
    if colon < 0:
        raise Error("Missing ':' in Y4M rational field")
    var num = _parse_int_slice(ptr, start, colon)
    var den = _parse_int_slice(ptr, colon + 1, end)
    return Rational64.normalized(Int64(num), Int64(den))


def _slice_equals(
    ptr: Pointer[UInt8, ImmutAnyOrigin], start: Int, end: Int, literal: String
) -> Bool:
    var bytes = literal.as_bytes()
    if end - start != len(bytes):
        return False
    for i in range(len(bytes)):
        if ptr[unsafe_offset=start + i] != bytes[i]:
            return False
    return True


def parse_y4m_header(data_addr: Int, size: Int) raises -> Y4mInfo:
    if size < 11:
        raise Error("File too small to be YUV4MPEG2")
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    if not _slice_equals(ptr, 0, 10, "YUV4MPEG2 "):
        raise Error("Invalid YUV4MPEG2 magic header")

    var nl = -1
    var scan_lim = size if size < 4096 else 4096
    for i in range(10, scan_lim):
        if ptr[unsafe_offset=i] == 10:  # '\n'
            nl = i
            break
    if nl < 0:
        raise Error("Unterminated YUV4MPEG2 header line")

    var width: Int = 0
    var height: Int = 0
    var fps = Rational64(30, 1)
    var sar = Rational64(1, 1)
    var color_range: Int32 = RANGE_LIMITED
    var chroma_loc: Int32 = CHROMA_LEFT

    var pos = 10
    while pos < nl:
        while pos < nl and ptr[unsafe_offset=pos] == 32:
            pos += 1
        if pos >= nl:
            break
        var tok_end = pos
        while tok_end < nl and ptr[unsafe_offset=tok_end] != 32:
            tok_end += 1

        var tag = ptr[unsafe_offset=pos]
        if tag == 87:  # 'W'
            width = _parse_int_slice(ptr, pos + 1, tok_end)
        elif tag == 72:  # 'H'
            height = _parse_int_slice(ptr, pos + 1, tok_end)
        elif tag == 70:  # 'F'
            fps = _parse_ratio_slice(ptr, pos + 1, tok_end)
        elif tag == 65:  # 'A'
            sar = _parse_ratio_slice(ptr, pos + 1, tok_end)
        elif tag == 67:  # 'C'
            if _slice_equals(ptr, pos + 1, tok_end, "420jpeg"):
                chroma_loc = CHROMA_CENTER
            elif _slice_equals(ptr, pos + 1, tok_end, "420paldv"):
                chroma_loc = CHROMA_TOP_LEFT
            elif _slice_equals(ptr, pos + 1, tok_end, "420") or _slice_equals(
                ptr, pos + 1, tok_end, "420mpeg2"
            ):
                chroma_loc = CHROMA_LEFT
            else:
                raise Error("Unsupported Y4M chroma format (v0.1 supports 420 variants)")
        elif tag == 88:  # 'X'
            if _slice_equals(ptr, pos, tok_end, "XCOLORRANGE=FULL"):
                color_range = RANGE_FULL
            elif _slice_equals(ptr, pos, tok_end, "XCOLORRANGE=LIMITED"):
                color_range = RANGE_LIMITED
        pos = tok_end

    if width <= 0 or height <= 0 or (width & 1) != 0 or (height & 1) != 0:
        raise Error("Invalid or odd Y4M frame dimensions")

    var header_bytes = nl + 1
    var payload_bytes = width * height + (width // 2) * (height // 2) * 2

    # Fast scan frame headers to count frames accurately (handles optional per-frame tags).
    var count: Int = 0
    var cur = header_bytes
    while cur + 6 <= size:
        if not _slice_equals(ptr, cur, cur + 5, "FRAME"):
            break
        var fnl = cur + 5
        while fnl < size and ptr[unsafe_offset=fnl] != 10:
            fnl += 1
        if fnl >= size:
            break
        var data_start = fnl + 1
        if data_start + payload_bytes > size:
            break
        count += 1
        cur = data_start + payload_bytes

    return Y4mInfo(
        width, height, fps, sar, color_range, chroma_loc, header_bytes, count
    )


struct Y4mReader(Movable):
    """Streaming zero-copy Y4M reader backed by MappedFile."""

    var file: MappedFile
    var info: Y4mInfo
    var cursor: Int
    var frame_idx: Int

    def __init__(out self, path: String) raises:
        var f = MappedFile(path)
        var info = parse_y4m_header(f.data_addr, f.size)
        self.file = f^
        self.info = info
        self.cursor = info.header_bytes
        self.frame_idx = 0

    def __init__(out self, *, deinit move: Self):
        self.file = move.file^
        self.info = move.info
        self.cursor = move.cursor
        self.frame_idx = move.frame_idx

    def reset(mut self):
        self.cursor = self.info.header_bytes
        self.frame_idx = 0

    def next_frame_view(mut self) -> Optional[Y4mFrameView]:
        var size = self.file.size
        if self.cursor + 6 > size:
            return None
        var ptr = self.file.ptr()
        if not _slice_equals(ptr, self.cursor, self.cursor + 5, "FRAME"):
            return None
        var fnl = self.cursor + 5
        while fnl < size and ptr[unsafe_offset=fnl] != 10:
            fnl += 1
        if fnl >= size:
            return None

        var y_off = fnl + 1
        var w = self.info.width
        var h = self.info.height
        var y_bytes = w * h
        var uv_w = w // 2
        var uv_h = h // 2
        var uv_bytes = uv_w * uv_h
        if y_off + y_bytes + 2 * uv_bytes > size:
            return None

        var view = Y4mFrameView(
            self.file.data_addr + y_off,
            self.file.data_addr + y_off + y_bytes,
            self.file.data_addr + y_off + y_bytes + uv_bytes,
            w,
            uv_w,
            w,
            h,
            self.frame_idx,
        )
        self.cursor = y_off + y_bytes + 2 * uv_bytes
        self.frame_idx += 1
        return view

    def next_frame_copy(mut self) raises -> Optional[VideoFrame]:
        var opt = self.next_frame_view()
        if not opt:
            return None
        var v = opt.value()
        var frame = VideoFrame(
            self.info.video_format(),
            v.width,
            v.height,
            Int64(v.frame_index),
            self.info.fps.inverted(),
            False,
        )
        _copy_plane_rows(frame.plane_addr(0), frame.p0.stride, v.y_addr, v.y_stride, v.width, v.height)
        _copy_plane_rows(
            frame.plane_addr(1), frame.p1.stride, v.u_addr, v.uv_stride, v.width // 2, v.height // 2
        )
        _copy_plane_rows(
            frame.plane_addr(2), frame.p2.stride, v.v_addr, v.uv_stride, v.width // 2, v.height // 2
        )
        return frame^


@always_inline
def _copy_plane_rows(
    dst_addr: Int,
    dst_stride: Int,
    src_addr: Int,
    src_stride: Int,
    width: Int,
    height: Int,
):
    var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst_addr)
    var src = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=src_addr)
    for y in range(height):
        var d_row = y * dst_stride
        var s_row = y * src_stride
        var x = 0
        while x + 32 <= width:
            var vec = src.unsafe_offset(s_row + x).unsafe_load[width=32]()
            dst.unsafe_offset(d_row + x).unsafe_store(vec)
            x += 32
        while x < width:
            dst[unsafe_offset=d_row + x] = src[unsafe_offset=s_row + x]
            x += 1


struct Y4mWriter(Movable):
    """Streaming 4 MiB buffered YUV4MPEG2 writer."""

    var writer: BufferedWriter
    var width: Int
    var height: Int

    def __init__(
        out self,
        path: String,
        width: Int,
        height: Int,
        fps: Rational64 = Rational64(30, 1),
        color_range: Int32 = RANGE_LIMITED,
        chroma_location: Int32 = CHROMA_LEFT,
    ) raises:
        if width <= 0 or height <= 0 or (width & 1) != 0 or (height & 1) != 0:
            raise Error("Y4mWriter requires positive even dimensions")
        var w = BufferedWriter(path)
        var chroma_tag = "C420mpeg2"
        if chroma_location == CHROMA_CENTER:
            chroma_tag = "C420jpeg"
        elif chroma_location == CHROMA_TOP_LEFT:
            chroma_tag = "C420paldv"
        var range_tag = "XCOLORRANGE=FULL" if color_range == RANGE_FULL else "XCOLORRANGE=LIMITED"
        var hdr = (
            "YUV4MPEG2 W"
            + String(width)
            + " H"
            + String(height)
            + " F"
            + String(fps.num)
            + ":"
            + String(fps.den)
            + " Ip A1:1 "
            + chroma_tag
            + " "
            + range_tag
            + "\n"
        )
        w.write_string(hdr)
        self.writer = w^
        self.width = width
        self.height = height

    def __init__(out self, *, deinit move: Self):
        self.writer = move.writer^
        self.width = move.width
        self.height = move.height

    def write_frame_planes(
        self,
        y_addr: Int,
        y_stride: Int,
        u_addr: Int,
        u_stride: Int,
        v_addr: Int,
        v_stride: Int,
    ) raises:
        self.writer.write_string("FRAME\n")
        if y_stride == self.width:
            self.writer.write_raw(y_addr, self.width * self.height)
        else:
            for row in range(self.height):
                self.writer.write_raw(y_addr + row * y_stride, self.width)

        var uv_w = self.width // 2
        var uv_h = self.height // 2
        if u_stride == uv_w:
            self.writer.write_raw(u_addr, uv_w * uv_h)
        else:
            for row in range(uv_h):
                self.writer.write_raw(u_addr + row * u_stride, uv_w)

        if v_stride == uv_w:
            self.writer.write_raw(v_addr, uv_w * uv_h)
        else:
            for row in range(uv_h):
                self.writer.write_raw(v_addr + row * v_stride, uv_w)

    def write_frame(self, ref frame: VideoFrame) raises:
        if frame.format.pixel_format != PIX_YUV420P:
            raise Error("Y4mWriter only accepts YUV420p frames")
        if frame.width != self.width or frame.height != self.height:
            raise Error("Y4mWriter frame dimension mismatch")
        self.write_frame_planes(
            frame.plane_addr(0),
            frame.p0.stride,
            frame.plane_addr(1),
            frame.p1.stride,
            frame.plane_addr(2),
            frame.p2.stride,
        )

    def close(mut self) raises:
        self.writer.close()
