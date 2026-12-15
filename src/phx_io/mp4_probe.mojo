"""Spec-accurate recursive ISOBMFF/MP4 Box Tree & Track/Codec/Timeline Probe (ISO/IEC 14496-12)."""

from phx_core import MappedFile
from .bitstream import rd_fourcc, rd_u32_be, rd_u64_be

comptime MAX_BOX_DEPTH: Int = 16


struct Mp4BoxEntry(Copyable, Movable):
    var kind: String
    var offset: Int
    var size: Int
    var depth: Int

    def __init__(out self, kind: String, offset: Int, size: Int, depth: Int):
        self.kind = kind
        self.offset = offset
        self.size = size
        self.depth = depth


struct Mp4TrackInfo(Copyable, Movable):
    var track_id: UInt32
    var handler: String
    var codec_fourcc: String
    var timescale: UInt32
    var duration: UInt64
    var width: Int
    var height: Int
    var sample_count: UInt64
    var keyframe_count: UInt64
    var total_bytes: UInt64
    var has_edit_list: Bool

    def __init__(out self):
        self.track_id = 0
        self.handler = "unkn"
        self.codec_fourcc = "unkn"
        self.timescale = 0
        self.duration = 0
        self.width = 0
        self.height = 0
        self.sample_count = 0
        self.keyframe_count = 0
        self.total_bytes = 0
        self.has_edit_list = False


struct Mp4ProbeResult(Movable):
    var major_brand: String
    var compatible_brands: List[String]
    var movie_timescale: UInt32
    var movie_duration: UInt64
    var is_fragmented: Bool
    var tracks: List[Mp4TrackInfo]
    var boxes: List[Mp4BoxEntry]

    def __init__(out self):
        self.major_brand = ""
        self.compatible_brands = List[String]()
        self.movie_timescale = 0
        self.movie_duration = 0
        self.is_fragmented = False
        self.tracks = List[Mp4TrackInfo]()
        self.boxes = List[Mp4BoxEntry]()

    def __init__(out self, *, deinit move: Self):
        self.major_brand = move.major_brand^
        self.compatible_brands = move.compatible_brands^
        self.movie_timescale = move.movie_timescale
        self.movie_duration = move.movie_duration
        self.is_fragmented = move.is_fragmented
        self.tracks = move.tracks^
        self.boxes = move.boxes^

    def duration_seconds(self) -> Float64:
        if self.movie_timescale == 0:
            return 0.0
        return Float64(self.movie_duration) / Float64(self.movie_timescale)


def _is_container_box(kind: String) -> Bool:
    return (
        kind == "moov"
        or kind == "trak"
        or kind == "mdia"
        or kind == "minf"
        or kind == "stbl"
        or kind == "edts"
        or kind == "moof"
        or kind == "traf"
        or kind == "mvex"
    )


def _parse_boxes_range(
    ptr: Pointer[UInt8, ImmutAnyOrigin],
    start: Int,
    end: Int,
    depth: Int,
    mut res: Mp4ProbeResult,
    track_idx: Int,
) raises:
    if depth > MAX_BOX_DEPTH:
        raise Error("MP4 box nesting exceeded maximum safe depth")

    var pos = start
    while pos + 8 <= end:
        var size32 = Int(rd_u32_be(ptr, pos))
        var kind = rd_fourcc(ptr, pos + 4)
        var hdr_len = 8
        var box_size = size32
        if size32 == 1:
            if pos + 16 > end:
                break
            box_size = Int(rd_u64_be(ptr, pos + 8))
            hdr_len = 16
        elif size32 == 0:
            box_size = end - pos

        if box_size < hdr_len or pos + box_size > end:
            break

        res.boxes.append(Mp4BoxEntry(kind, pos, box_size, depth))
        var body = pos + hdr_len
        var body_end = pos + box_size

        if kind == "ftyp" and body + 8 <= body_end:
            res.major_brand = rd_fourcc(ptr, body)
            var bpos = body + 8
            while bpos + 4 <= body_end:
                res.compatible_brands.append(rd_fourcc(ptr, bpos))
                bpos += 4
        elif kind == "mvhd" and body + 4 <= body_end:
            var ver = ptr[unsafe_offset=body]
            if ver == 0 and body + 20 <= body_end:
                res.movie_timescale = rd_u32_be(ptr, body + 12)
                res.movie_duration = UInt64(rd_u32_be(ptr, body + 16))
            elif ver == 1 and body + 32 <= body_end:
                res.movie_timescale = rd_u32_be(ptr, body + 20)
                res.movie_duration = rd_u64_be(ptr, body + 24)
        elif kind == "moof" or kind == "mvex":
            res.is_fragmented = True
        elif kind == "trak":
            res.tracks.append(Mp4TrackInfo())
            var next_idx = len(res.tracks) - 1
            _parse_boxes_range(ptr, body, body_end, depth + 1, res, next_idx)
            pos = body_end
            continue
        elif track_idx >= 0:
            if kind == "tkhd" and body + 4 <= body_end:
                var ver = ptr[unsafe_offset=body]
                if ver == 0 and body + 84 <= body_end:
                    res.tracks[track_idx].track_id = rd_u32_be(ptr, body + 12)
                    res.tracks[track_idx].width = Int(rd_u32_be(ptr, body + 76) >> 16)
                    res.tracks[track_idx].height = Int(rd_u32_be(ptr, body + 80) >> 16)
                elif ver == 1 and body + 96 <= body_end:
                    res.tracks[track_idx].track_id = rd_u32_be(ptr, body + 20)
                    res.tracks[track_idx].width = Int(rd_u32_be(ptr, body + 88) >> 16)
                    res.tracks[track_idx].height = Int(rd_u32_be(ptr, body + 92) >> 16)
            elif kind == "mdhd" and body + 4 <= body_end:
                var ver = ptr[unsafe_offset=body]
                if ver == 0 and body + 20 <= body_end:
                    res.tracks[track_idx].timescale = rd_u32_be(ptr, body + 12)
                    res.tracks[track_idx].duration = UInt64(rd_u32_be(ptr, body + 16))
                elif ver == 1 and body + 32 <= body_end:
                    res.tracks[track_idx].timescale = rd_u32_be(ptr, body + 20)
                    res.tracks[track_idx].duration = rd_u64_be(ptr, body + 24)
            elif kind == "hdlr" and body + 12 <= body_end:
                res.tracks[track_idx].handler = rd_fourcc(ptr, body + 8)
            elif kind == "stsd" and body + 16 <= body_end:
                var count = rd_u32_be(ptr, body + 4)
                if count > 0 and body + 16 <= body_end:
                    res.tracks[track_idx].codec_fourcc = rd_fourcc(ptr, body + 12)
            elif kind == "stts" and body + 8 <= body_end:
                var entries = Int(rd_u32_be(ptr, body + 4))
                var p = body + 8
                var total_s: UInt64 = 0
                for _ in range(entries):
                    if p + 8 > body_end:
                        break
                    total_s += UInt64(rd_u32_be(ptr, p))
                    p += 8
                res.tracks[track_idx].sample_count = total_s
            elif kind == "stsz" and body + 12 <= body_end:
                var fixed_sz = UInt64(rd_u32_be(ptr, body + 4))
                var count = Int(rd_u32_be(ptr, body + 8))
                if fixed_sz != 0:
                    res.tracks[track_idx].total_bytes = fixed_sz * UInt64(count)
                else:
                    var p = body + 12
                    var total_b: UInt64 = 0
                    for _ in range(count):
                        if p + 4 > body_end:
                            break
                        total_b += UInt64(rd_u32_be(ptr, p))
                        p += 4
                    res.tracks[track_idx].total_bytes = total_b
            elif kind == "stss" and body + 8 <= body_end:
                res.tracks[track_idx].keyframe_count = UInt64(rd_u32_be(ptr, body + 4))
            elif kind == "elst":
                res.tracks[track_idx].has_edit_list = True

        if _is_container_box(kind):
            _parse_boxes_range(ptr, body, body_end, depth + 1, res, track_idx)
        pos = body_end


def probe_mp4_buffer(data_addr: Int, size: Int) raises -> Mp4ProbeResult:
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    var res = Mp4ProbeResult()
    _parse_boxes_range(ptr, 0, size, 0, res, -1)
    if len(res.boxes) == 0:
        raise Error("No valid ISOBMFF/MP4 boxes found")
    return res^


def probe_mp4_file(path: String) raises -> Mp4ProbeResult:
    var f = MappedFile(path)
    return probe_mp4_buffer(f.data_addr, f.size)
