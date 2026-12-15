"""Clean-room hardened Matroska/WebM (EBML) demuxer and muxer (`phx_io.mkv`)."""

from std.benchmark import keep
from std.memory import bitcast
from phx_core import (
    BufferRef,
    BufferedWriter,
    MappedFile,
    PKT_FLAG_KEYFRAME,
    PKT_FLAG_NONE,
    Packet,
    Rational64,
    copy_bytes,
)
from .bitstream import BitWriter

# Standard Matroska / EBML Element IDs
comptime EBML_ID_HEADER: UInt32 = 0x1A45DFA3
comptime EBML_ID_DOCTYPE: UInt32 = 0x4282
comptime EBML_ID_SEGMENT: UInt32 = 0x18538067
comptime EBML_ID_INFO: UInt32 = 0x1549A966
comptime EBML_ID_TIMESTAMPSCALE: UInt32 = 0x2AD7B1
comptime EBML_ID_DURATION: UInt32 = 0x4489
comptime EBML_ID_MUXING_APP: UInt32 = 0x4D80
comptime EBML_ID_WRITING_APP: UInt32 = 0x5741
comptime EBML_ID_TRACKS: UInt32 = 0x1654AE6B
comptime EBML_ID_TRACK_ENTRY: UInt32 = 0xAE
comptime EBML_ID_TRACK_NUMBER: UInt32 = 0xD7
comptime EBML_ID_TRACK_UID: UInt32 = 0x73C5
comptime EBML_ID_TRACK_TYPE: UInt32 = 0x83
comptime EBML_ID_CODEC_ID: UInt32 = 0x86
comptime EBML_ID_CODEC_PRIVATE: UInt32 = 0x63A2
comptime EBML_ID_DEFAULT_DURATION: UInt32 = 0x23E383
comptime EBML_ID_VIDEO: UInt32 = 0xE0
comptime EBML_ID_PIXEL_WIDTH: UInt32 = 0xB0
comptime EBML_ID_PIXEL_HEIGHT: UInt32 = 0xBA
comptime EBML_ID_AUDIO: UInt32 = 0xE1
comptime EBML_ID_SAMPLING_FREQ: UInt32 = 0xB5
comptime EBML_ID_CHANNELS: UInt32 = 0x9F
comptime EBML_ID_CLUSTER: UInt32 = 0x1F43B675
comptime EBML_ID_CLUSTER_TS: UInt32 = 0xE7
comptime EBML_ID_SIMPLE_BLOCK: UInt32 = 0xA3
comptime EBML_ID_BLOCK_GROUP: UInt32 = 0xA0
comptime EBML_ID_BLOCK: UInt32 = 0xA1
comptime EBML_ID_BLOCK_DURATION: UInt32 = 0x9B

comptime MKV_MAX_SAMPLES: Int = 10_000_000


def _read_vint_id(ptr: Pointer[UInt8, ImmutAnyOrigin], pos: Int, end: Int) -> Tuple[UInt32, Int]:
    """Reads an EBML Element ID (1..4 bytes, keeping marker bit). Returns (id, next_pos) or (0, -1)."""
    if pos >= end:
        return (0, -1)
    var b0 = ptr[unsafe_offset=pos]
    if b0 == 0:
        return (0, -1)
    var length = 1
    var mask: UInt8 = 0x80
    while (b0 & mask) == 0 and length < 4:
        mask >>= 1
        length += 1
    if (b0 & mask) == 0 or pos + length > end:
        return (0, -1)
    var val: UInt32 = 0
    for i in range(length):
        val = (val << 8) | UInt32(ptr[unsafe_offset=pos + i])
    return (val, pos + length)


def _read_vint_size(
    ptr: Pointer[UInt8, ImmutAnyOrigin], pos: Int, end: Int
) -> Tuple[Int64, Int, Bool]:
    """Reads an EBML VINT data size (1..8 bytes). Returns (size, next_pos, is_unknown)."""
    if pos >= end:
        return (-1, -1, False)
    var b0 = ptr[unsafe_offset=pos]
    if b0 == 0:
        return (-1, -1, False)
    var length = 1
    var mask: UInt8 = 0x80
    while (b0 & mask) == 0 and length < 8:
        mask >>= 1
        length += 1
    if (b0 & mask) == 0 or pos + length > end:
        return (-1, -1, False)
    var val: UInt64 = UInt64(b0 & ~mask)
    var all_ones: UInt64 = UInt64(UInt8(~mask))
    for i in range(1, length):
        var bi = UInt64(ptr[unsafe_offset=pos + i])
        val = (val << 8) | bi
        all_ones = (all_ones << 8) | 0xFF
    if val == all_ones:
        return (-1, pos + length, True)
    if val > UInt64(0x3FFFFFFFFFFFFFFF):
        return (-1, -1, False)
    return (Int64(val), pos + length, False)


def _read_uint_be(ptr: Pointer[UInt8, ImmutAnyOrigin], pos: Int, length: Int) -> UInt64:
    var v: UInt64 = 0
    var n = length if length <= 8 else 8
    for i in range(n):
        v = (v << 8) | UInt64(ptr[unsafe_offset=pos + i])
    return v


def _read_float_be(ptr: Pointer[UInt8, ImmutAnyOrigin], pos: Int, length: Int) -> Float64:
    if length == 4:
        var u = UInt32(_read_uint_be(ptr, pos, 4))
        return Float64(bitcast[DType.float32](u))
    if length == 8:
        var u = _read_uint_be(ptr, pos, 8)
        return bitcast[DType.float64](u)
    return 0.0


def _read_ascii(ptr: Pointer[UInt8, ImmutAnyOrigin], pos: Int, length: Int) -> String:
    var out = String()
    for i in range(length):
        var b = ptr[unsafe_offset=pos + i]
        if b == 0:
            break
        out += chr(Int(b))
    return out


@fieldwise_init
struct MkvBlockRecord(Copyable, Movable, TrivialRegisterPassable):
    """One demuxed Matroska/WebM frame located inside the mmap file."""

    var file_offset: Int64
    var byte_size: Int32
    var pts_ms: Int64
    var is_keyframe: Bool
    var group_id: UInt64
    var object_id: UInt64


struct MkvTrack(Copyable, Movable):
    """Demuxed Matroska/WebM track descriptor and frame table."""

    var track_number: Int
    var track_type: Int  # 1=video, 2=audio
    var codec_id: String
    var codec_private: List[UInt8]
    var default_duration_ns: UInt64
    var width: Int
    var height: Int
    var sample_rate: Int
    var channels: Int
    var samples: List[MkvBlockRecord]

    def __init__(out self):
        self.track_number = 0
        self.track_type = 0
        self.codec_id = ""
        self.codec_private = List[UInt8]()
        self.default_duration_ns = 0
        self.width = 0
        self.height = 0
        self.sample_rate = 0
        self.channels = 0
        self.samples = List[MkvBlockRecord]()

    def fourcc(self) -> String:
        if self.codec_id == "V_AV1":
            return "av01"
        if self.codec_id == "V_MPEG4/ISO/AVC":
            return "avc1"
        if self.codec_id == "V_MPEGH/ISO/HEVC":
            return "hvc1"
        if self.codec_id == "V_VP9":
            return "vp09"
        if self.codec_id == "A_OPUS":
            return "Opus"
        if self.codec_id == "A_FLAC":
            return "fLaC"
        if self.codec_id.startswith("A_AAC"):
            return "mp4a"
        return self.codec_id


struct MkvDemuxer(Movable):
    """Hardened zero-copy mmap Matroska/WebM (EBML) demuxer with MoQ group/object mapping."""

    var file: MappedFile
    var doc_type: String
    var timestamp_scale_ns: UInt64
    var duration_ticks: Float64
    var tracks: List[MkvTrack]

    def __init__(out self, path: String) raises:
        self.file = MappedFile(path)
        self.doc_type = "matroska"
        self.timestamp_scale_ns = 1_000_000
        self.duration_ticks = 0.0
        self.tracks = List[MkvTrack]()
        self._parse_all()

    def _find_track_by_num(self, tnum: Int) -> Int:
        for i in range(len(self.tracks)):
            if self.tracks[i].track_number == tnum:
                return i
        return -1

    def _parse_all(mut self) raises:
        var ptr = self.file.ptr()
        var n = self.file.size
        if n < 12:
            raise Error("Invalid Matroska/WebM file: too short")
        var hdr_id = _read_vint_id(ptr, 0, n)
        if hdr_id[0] != EBML_ID_HEADER:
            raise Error("Not an EBML/Matroska file (missing 0x1A45DFA3 magic)")

        var pos = 0
        var total_samples = 0
        while pos < n:
            var id_r = _read_vint_id(ptr, pos, n)
            if id_r[1] < 0:
                break
            var elem_id = id_r[0]
            var sz_r = _read_vint_size(ptr, id_r[1], n)
            if sz_r[1] < 0:
                break
            var body = sz_r[1]
            var body_end = n if sz_r[2] else (body + Int(sz_r[0]))
            if body_end > n or body_end < body:
                body_end = n

            if elem_id == EBML_ID_HEADER:
                self._parse_ebml_header(ptr, body, body_end)
            elif elem_id == EBML_ID_SEGMENT:
                self._parse_segment(ptr, body, body_end, total_samples)
            pos = body_end

        # Assign MoQ (group_id, object_id) per track
        for ti in range(len(self.tracks)):
            var gid: UInt64 = 0
            var oid: UInt64 = 0
            for si in range(len(self.tracks[ti].samples)):
                if self.tracks[ti].samples[si].is_keyframe and si > 0:
                    gid += 1
                    oid = 0
                self.tracks[ti].samples[si].group_id = gid
                self.tracks[ti].samples[si].object_id = oid
                oid += 1

    def _parse_ebml_header(mut self, ptr: Pointer[UInt8, ImmutAnyOrigin], start: Int, end: Int):
        var pos = start
        while pos < end:
            var id_r = _read_vint_id(ptr, pos, end)
            if id_r[1] < 0:
                break
            var sz_r = _read_vint_size(ptr, id_r[1], end)
            if sz_r[1] < 0 or sz_r[2]:
                break
            var body = sz_r[1]
            var body_end = body + Int(sz_r[0])
            if body_end > end:
                break
            if id_r[0] == EBML_ID_DOCTYPE:
                self.doc_type = _read_ascii(ptr, body, body_end - body)
            pos = body_end

    def _parse_segment(
        mut self,
        ptr: Pointer[UInt8, ImmutAnyOrigin],
        start: Int,
        end: Int,
        mut total_samples: Int,
    ) raises:
        var pos = start
        while pos < end:
            var id_r = _read_vint_id(ptr, pos, end)
            if id_r[1] < 0:
                break
            var elem_id = id_r[0]
            var sz_r = _read_vint_size(ptr, id_r[1], end)
            if sz_r[1] < 0:
                break
            var body = sz_r[1]
            var body_end = end if sz_r[2] else (body + Int(sz_r[0]))
            if body_end > end or body_end < body:
                body_end = end

            if elem_id == EBML_ID_INFO:
                self._parse_info(ptr, body, body_end)
            elif elem_id == EBML_ID_TRACKS:
                self._parse_tracks(ptr, body, body_end)
            elif elem_id == EBML_ID_CLUSTER:
                self._parse_cluster(ptr, body, body_end, total_samples)
            pos = body_end

    def _parse_info(mut self, ptr: Pointer[UInt8, ImmutAnyOrigin], start: Int, end: Int):
        var pos = start
        while pos < end:
            var id_r = _read_vint_id(ptr, pos, end)
            if id_r[1] < 0:
                break
            var sz_r = _read_vint_size(ptr, id_r[1], end)
            if sz_r[1] < 0 or sz_r[2]:
                break
            var body = sz_r[1]
            var body_end = body + Int(sz_r[0])
            if body_end > end:
                break
            if id_r[0] == EBML_ID_TIMESTAMPSCALE:
                var ts = _read_uint_be(ptr, body, body_end - body)
                if ts > 0:
                    self.timestamp_scale_ns = ts
            elif id_r[0] == EBML_ID_DURATION:
                self.duration_ticks = _read_float_be(ptr, body, body_end - body)
            pos = body_end

    def _parse_tracks(mut self, ptr: Pointer[UInt8, ImmutAnyOrigin], start: Int, end: Int):
        var pos = start
        while pos < end:
            var id_r = _read_vint_id(ptr, pos, end)
            if id_r[1] < 0:
                break
            var sz_r = _read_vint_size(ptr, id_r[1], end)
            if sz_r[1] < 0 or sz_r[2]:
                break
            var body = sz_r[1]
            var body_end = body + Int(sz_r[0])
            if body_end > end:
                break
            if id_r[0] == EBML_ID_TRACK_ENTRY:
                var trk = MkvTrack()
                self._parse_track_entry(ptr, body, body_end, trk)
                if trk.track_number > 0:
                    self.tracks.append(trk^)
            pos = body_end

    def _parse_track_entry(
        self, ptr: Pointer[UInt8, ImmutAnyOrigin], start: Int, end: Int, mut trk: MkvTrack
    ):
        var pos = start
        while pos < end:
            var id_r = _read_vint_id(ptr, pos, end)
            if id_r[1] < 0:
                break
            var sz_r = _read_vint_size(ptr, id_r[1], end)
            if sz_r[1] < 0 or sz_r[2]:
                break
            var body = sz_r[1]
            var body_end = body + Int(sz_r[0])
            if body_end > end:
                break
            var eid = id_r[0]
            var blen = body_end - body
            if eid == EBML_ID_TRACK_NUMBER:
                trk.track_number = Int(_read_uint_be(ptr, body, blen))
            elif eid == EBML_ID_TRACK_TYPE:
                trk.track_type = Int(_read_uint_be(ptr, body, blen))
            elif eid == EBML_ID_CODEC_ID:
                trk.codec_id = _read_ascii(ptr, body, blen)
            elif eid == EBML_ID_DEFAULT_DURATION:
                trk.default_duration_ns = _read_uint_be(ptr, body, blen)
            elif eid == EBML_ID_CODEC_PRIVATE and blen > 0 and blen <= 1024 * 1024:
                trk.codec_private = List[UInt8](length=blen, fill=0)
                copy_bytes(Int(trk.codec_private.unsafe_ptr()), self.file.data_addr + body, blen)
            elif eid == EBML_ID_VIDEO:
                var vp = body
                while vp < body_end:
                    var vid = _read_vint_id(ptr, vp, body_end)
                    if vid[1] < 0:
                        break
                    var vsz = _read_vint_size(ptr, vid[1], body_end)
                    if vsz[1] < 0 or vsz[2]:
                        break
                    var vb = vsz[1]
                    var ve = vb + Int(vsz[0])
                    if ve > body_end:
                        break
                    if vid[0] == EBML_ID_PIXEL_WIDTH:
                        trk.width = Int(_read_uint_be(ptr, vb, ve - vb))
                    elif vid[0] == EBML_ID_PIXEL_HEIGHT:
                        trk.height = Int(_read_uint_be(ptr, vb, ve - vb))
                    vp = ve
            elif eid == EBML_ID_AUDIO:
                var ap = body
                while ap < body_end:
                    var aid = _read_vint_id(ptr, ap, body_end)
                    if aid[1] < 0:
                        break
                    var asz = _read_vint_size(ptr, aid[1], body_end)
                    if asz[1] < 0 or asz[2]:
                        break
                    var ab = asz[1]
                    var ae = ab + Int(asz[0])
                    if ae > body_end:
                        break
                    if aid[0] == EBML_ID_SAMPLING_FREQ:
                        trk.sample_rate = Int(_read_float_be(ptr, ab, ae - ab) + 0.5)
                    elif aid[0] == EBML_ID_CHANNELS:
                        trk.channels = Int(_read_uint_be(ptr, ab, ae - ab))
                    ap = ae
            pos = body_end

    def _add_block(
        mut self,
        ptr: Pointer[UInt8, ImmutAnyOrigin],
        body: Int,
        body_end: Int,
        cluster_ts: Int64,
        is_simple: Bool,
        mut total_samples: Int,
    ) raises:
        var tn_r = _read_vint_size(ptr, body, body_end)
        if tn_r[1] < 0 or tn_r[1] + 3 > body_end:
            return
        var tnum = Int(tn_r[0])
        var ti = self._find_track_by_num(tnum)
        if ti < 0:
            return
        var off = tn_r[1]
        var rel_u = (Int(ptr[unsafe_offset=off]) << 8) | Int(ptr[unsafe_offset=off + 1])
        var rel_ts = rel_u - 65536 if rel_u >= 32768 else rel_u
        var flags = ptr[unsafe_offset=off + 2]
        var is_key = ((flags & 0x80) != 0) if is_simple else (self.tracks[ti].track_type == 2)
        var payload_off = off + 3
        var payload_len = body_end - payload_off
        if payload_len <= 0:
            return
        total_samples += 1
        if total_samples > MKV_MAX_SAMPLES:
            raise Error("Matroska sample count exceeds safety cap")
        var ts_ms = (cluster_ts + Int64(rel_ts)) * Int64(self.timestamp_scale_ns) // 1_000_000
        self.tracks[ti].samples.append(
            MkvBlockRecord(Int64(payload_off), Int32(payload_len), ts_ms, is_key, 0, 0)
        )

    def _parse_cluster(
        mut self,
        ptr: Pointer[UInt8, ImmutAnyOrigin],
        start: Int,
        end: Int,
        mut total_samples: Int,
    ) raises:
        var cluster_ts: Int64 = 0
        var pos = start
        while pos < end:
            var id_r = _read_vint_id(ptr, pos, end)
            if id_r[1] < 0:
                break
            var eid = id_r[0]
            var sz_r = _read_vint_size(ptr, id_r[1], end)
            if sz_r[1] < 0 or sz_r[2]:
                break
            var body = sz_r[1]
            var body_end = body + Int(sz_r[0])
            if body_end > end:
                break
            if eid == EBML_ID_CLUSTER_TS:
                cluster_ts = Int64(_read_uint_be(ptr, body, body_end - body))
            elif eid == EBML_ID_SIMPLE_BLOCK:
                self._add_block(ptr, body, body_end, cluster_ts, True, total_samples)
            elif eid == EBML_ID_BLOCK_GROUP:
                var bp = body
                while bp < body_end:
                    var bid = _read_vint_id(ptr, bp, body_end)
                    if bid[1] < 0:
                        break
                    var bsz = _read_vint_size(ptr, bid[1], body_end)
                    if bsz[1] < 0 or bsz[2]:
                        break
                    var bb = bsz[1]
                    var be = bb + Int(bsz[0])
                    if be > body_end:
                        break
                    if bid[0] == EBML_ID_BLOCK:
                        self._add_block(ptr, bb, be, cluster_ts, False, total_samples)
                    bp = be
            pos = body_end

    def duration_seconds(self) -> Float64:
        if self.duration_ticks > 0.0:
            return self.duration_ticks * Float64(self.timestamp_scale_ns) / 1e9
        var max_ms: Int64 = 0
        for ti in range(len(self.tracks)):
            var ns = len(self.tracks[ti].samples)
            if ns > 0 and self.tracks[ti].samples[ns - 1].pts_ms > max_ms:
                max_ms = self.tracks[ti].samples[ns - 1].pts_ms
        return Float64(max_ms) / 1000.0

    def find_video_track(self) -> Int:
        for i in range(len(self.tracks)):
            if self.tracks[i].track_type == 1 and len(self.tracks[i].samples) > 0:
                return i
        return -1

    def find_audio_track(self) -> Int:
        for i in range(len(self.tracks)):
            if self.tracks[i].track_type == 2 and len(self.tracks[i].samples) > 0:
                return i
        return -1

    def sample_data_addr(self, track_idx: Int, sample_idx: Int) -> Int:
        return self.file.data_addr + Int(self.tracks[track_idx].samples[sample_idx].file_offset)

    def read_packet(self, track_idx: Int, sample_idx: Int) raises -> Packet:
        var s = self.tracks[track_idx].samples[sample_idx]
        var sz = Int(s.byte_size)
        var buf = BufferRef(sz if sz > 0 else 1, 64, False)
        if sz > 0:
            copy_bytes(buf.data_addr(), self.file.data_addr + Int(s.file_offset), sz)
        var flags = PKT_FLAG_KEYFRAME if s.is_keyframe else PKT_FLAG_NONE
        return Packet(
            buf^, sz, pts=s.pts_ms, dts=s.pts_ms, duration=0,
            timebase=Rational64(1, 1000), stream_index=Int32(track_idx),
            group_id=s.group_id, object_id=s.object_id, flags=flags,
        )


# ==================== Matroska / WebM Muxer ====================


def _write_id(mut bw: BitWriter, eid: UInt32):
    if eid >= 0x10000000:
        bw.write_u8(UInt8((eid >> 24) & 0xFF))
        bw.write_u8(UInt8((eid >> 16) & 0xFF))
        bw.write_u8(UInt8((eid >> 8) & 0xFF))
        bw.write_u8(UInt8(eid & 0xFF))
    elif eid >= 0x100000:
        bw.write_u8(UInt8((eid >> 16) & 0xFF))
        bw.write_u8(UInt8((eid >> 8) & 0xFF))
        bw.write_u8(UInt8(eid & 0xFF))
    elif eid >= 0x100:
        bw.write_u8(UInt8((eid >> 8) & 0xFF))
        bw.write_u8(UInt8(eid & 0xFF))
    else:
        bw.write_u8(UInt8(eid & 0xFF))


def _write_vint_val(mut bw: BitWriter, val: UInt64):
    if val < 127:
        bw.write_u8(UInt8(0x80 | val))
    elif val < 16383:
        bw.write_u8(UInt8(0x40 | ((val >> 8) & 0x3F)))
        bw.write_u8(UInt8(val & 0xFF))
    elif val < 2097151:
        bw.write_u8(UInt8(0x20 | ((val >> 16) & 0x1F)))
        bw.write_u8(UInt8((val >> 8) & 0xFF))
        bw.write_u8(UInt8(val & 0xFF))
    elif val < 268435455:
        bw.write_u8(UInt8(0x10 | ((val >> 24) & 0x0F)))
        bw.write_u8(UInt8((val >> 16) & 0xFF))
        bw.write_u8(UInt8((val >> 8) & 0xFF))
        bw.write_u8(UInt8(val & 0xFF))
    else:
        # 8-byte VINT
        bw.write_u8(0x01)
        bw.write_u8(UInt8((val >> 48) & 0xFF))
        bw.write_u8(UInt8((val >> 40) & 0xFF))
        bw.write_u8(UInt8((val >> 32) & 0xFF))
        bw.write_u8(UInt8((val >> 24) & 0xFF))
        bw.write_u8(UInt8((val >> 16) & 0xFF))
        bw.write_u8(UInt8((val >> 8) & 0xFF))
        bw.write_u8(UInt8(val & 0xFF))


def _write_elem_bytes(mut bw: BitWriter, eid: UInt32, ref data: List[UInt8]):
    _write_id(bw, eid)
    _write_vint_val(bw, UInt64(len(data)))
    for i in range(len(data)):
        bw.write_u8(data[i])


def _write_elem_str(mut bw: BitWriter, eid: UInt32, s: String):
    var b = s.as_bytes()
    _write_id(bw, eid)
    _write_vint_val(bw, UInt64(len(b)))
    for i in range(len(b)):
        bw.write_u8(b[i])
    keep(b)


def _write_elem_uint(mut bw: BitWriter, eid: UInt32, v: UInt64):
    _write_id(bw, eid)
    if v <= 0xFF:
        _write_vint_val(bw, 1)
        bw.write_u8(UInt8(v))
    elif v <= 0xFFFF:
        _write_vint_val(bw, 2)
        bw.write_u8(UInt8((v >> 8) & 0xFF))
        bw.write_u8(UInt8(v & 0xFF))
    elif v <= 0xFFFFFFFF:
        _write_vint_val(bw, 4)
        bw.write_u32_be(UInt32(v))
    else:
        _write_vint_val(bw, 8)
        bw.write_u64_be(v)


def _write_elem_f64(mut bw: BitWriter, eid: UInt32, v: Float64):
    _write_id(bw, eid)
    _write_vint_val(bw, 8)
    bw.write_u64_be(bitcast[DType.uint64](v))


struct MkvMuxTrack(Copyable, Movable):
    """Owned encoded track ready to be muxed into a Matroska (.mkv) or WebM (.webm) file."""

    var track_number: Int
    var track_type: Int  # 1=video, 2=audio
    var codec_id: String
    var codec_private: List[UInt8]
    var width: Int
    var height: Int
    var sample_rate: Int
    var channels: Int
    var pts_ms: List[Int64]
    var is_keyframe: List[Bool]
    var payloads: List[BufferRef]
    var byte_lens: List[Int]

    def __init__(
        out self,
        track_number: Int,
        track_type: Int,
        codec_id: String,
        var codec_private: List[UInt8],
        width: Int = 0,
        height: Int = 0,
        sample_rate: Int = 0,
        channels: Int = 0,
    ):
        self.track_number = track_number
        self.track_type = track_type
        self.codec_id = codec_id
        self.codec_private = codec_private^
        self.width = width
        self.height = height
        self.sample_rate = sample_rate
        self.channels = channels
        self.pts_ms = List[Int64]()
        self.is_keyframe = List[Bool]()
        self.payloads = List[BufferRef]()
        self.byte_lens = List[Int]()

    def append_frame(mut self, var payload: BufferRef, byte_len: Int, pts_ms: Int64, is_key: Bool):
        self.payloads.append(payload^)
        self.byte_lens.append(byte_len)
        self.pts_ms.append(pts_ms)
        self.is_keyframe.append(is_key)


def write_mkv_file(out_path: String, ref tracks: List[MkvMuxTrack], is_webm: Bool = False) raises -> Int:
    """Writes one or more tracks cleanly to a spec-valid Matroska (.mkv) or WebM (.webm) file."""
    if len(tracks) == 0:
        raise Error("Cannot write Matroska/WebM with zero tracks")

    var doc = String("webm") if is_webm else String("matroska")
    # 1) EBML Header
    var hdr_body = BitWriter(48)
    _write_elem_uint(hdr_body, 0x4286, 1)  # EBMLVersion
    _write_elem_uint(hdr_body, 0x42F7, 1)  # EBMLReadVersion
    _write_elem_uint(hdr_body, 0x42F2, 4)  # EBMLMaxIDLength
    _write_elem_uint(hdr_body, 0x42F3, 8)  # EBMLMaxSizeLength
    _write_elem_str(hdr_body, EBML_ID_DOCTYPE, doc)
    _write_elem_uint(hdr_body, 0x4287, 4)  # DocTypeVersion
    _write_elem_uint(hdr_body, 0x4285, 2)  # DocTypeReadVersion

    var ebml_hdr = BitWriter(64)
    _write_elem_bytes(ebml_hdr, EBML_ID_HEADER, hdr_body.buf)

    # 2) Compute max timestamp for Info.Duration
    var max_ms: Int64 = 0
    for ti in range(len(tracks)):
        var ns = len(tracks[ti].pts_ms)
        if ns > 0 and tracks[ti].pts_ms[ns - 1] > max_ms:
            max_ms = tracks[ti].pts_ms[ns - 1]
    var info_body = BitWriter(64)
    _write_elem_uint(info_body, EBML_ID_TIMESTAMPSCALE, 1_000_000)
    if max_ms > 0:
        _write_elem_f64(info_body, EBML_ID_DURATION, Float64(max_ms + 33))
    _write_elem_str(info_body, EBML_ID_MUXING_APP, "Phoenix 0.4")
    _write_elem_str(info_body, EBML_ID_WRITING_APP, "Phoenix 0.4")

    # 3) Tracks element
    var tracks_body = BitWriter(256)
    for ti in range(len(tracks)):
        var tb = BitWriter(128)
        _write_elem_uint(tb, EBML_ID_TRACK_NUMBER, UInt64(tracks[ti].track_number))
        _write_elem_uint(tb, EBML_ID_TRACK_UID, UInt64(tracks[ti].track_number))
        _write_elem_uint(tb, EBML_ID_TRACK_TYPE, UInt64(tracks[ti].track_type))
        _write_elem_str(tb, EBML_ID_CODEC_ID, tracks[ti].codec_id)
        if len(tracks[ti].codec_private) > 0:
            _write_elem_bytes(tb, EBML_ID_CODEC_PRIVATE, tracks[ti].codec_private)
        if tracks[ti].track_type == 1:
            var vb = BitWriter(32)
            _write_elem_uint(vb, EBML_ID_PIXEL_WIDTH, UInt64(tracks[ti].width))
            _write_elem_uint(vb, EBML_ID_PIXEL_HEIGHT, UInt64(tracks[ti].height))
            _write_elem_bytes(tb, EBML_ID_VIDEO, vb.buf)
        elif tracks[ti].track_type == 2:
            var ab = BitWriter(32)
            _write_elem_f64(ab, EBML_ID_SAMPLING_FREQ, Float64(tracks[ti].sample_rate))
            _write_elem_uint(ab, EBML_ID_CHANNELS, UInt64(tracks[ti].channels))
            _write_elem_bytes(tb, EBML_ID_AUDIO, ab.buf)
        _write_elem_bytes(tracks_body, EBML_ID_TRACK_ENTRY, tb.buf)

    # 4) Stream out EBML header + Unknown-Size Segment (spec-compliant streaming Matroska/WebM)
    var w = BufferedWriter(out_path)
    var hdr_bytes = ebml_hdr^.into_bytes()
    w.write_raw(Int(hdr_bytes.unsafe_ptr()), len(hdr_bytes))
    keep(hdr_bytes)

    var seg_prefix = BitWriter(384)
    _write_id(seg_prefix, EBML_ID_SEGMENT)
    # 8-byte unknown-size VINT: 0x01FFFFFFFFFFFFFF (standard streaming MKV/WebM)
    seg_prefix.write_u8(0x01)
    for _ in range(7):
        seg_prefix.write_u8(0xFF)
    _write_elem_bytes(seg_prefix, EBML_ID_INFO, info_body.buf)
    _write_elem_bytes(seg_prefix, EBML_ID_TRACKS, tracks_body.buf)
    var sp_bytes = seg_prefix^.into_bytes()
    w.write_raw(Int(sp_bytes.unsafe_ptr()), len(sp_bytes))
    keep(sp_bytes)

    # 5) Interleave tracks in timestamp order into Clusters (new cluster every 2s or on video keyframe)
    var cursors = List[Int](length=len(tracks), fill=0)
    var cluster_open = False
    var cluster_ts: Int64 = 0
    var total_written = 0

    while True:
        var best_ti = -1
        var best_ts: Int64 = 0x7FFFFFFFFFFFFFFF
        for ti in range(len(tracks)):
            var c = cursors[ti]
            if c < len(tracks[ti].pts_ms):
                var t = tracks[ti].pts_ms[c]
                if t < best_ts:
                    best_ts = t
                    best_ti = ti
        if best_ti < 0:
            break
        var idx = cursors[best_ti]
        cursors[best_ti] = idx + 1

        var is_key = tracks[best_ti].is_keyframe[idx]
        var rel = best_ts - cluster_ts
        var need_new_cluster = (
            (not cluster_open)
            or (tracks[best_ti].track_type == 1 and is_key and rel > 0)
            or rel < 0
            or rel > 2000
        )
        if need_new_cluster:
            cluster_open = True
            cluster_ts = best_ts
            rel = 0
            var chdr = BitWriter(32)
            _write_id(chdr, EBML_ID_CLUSTER)
            chdr.write_u8(0x01)
            for _ in range(7):
                chdr.write_u8(0xFF)
            _write_elem_uint(chdr, EBML_ID_CLUSTER_TS, UInt64(cluster_ts if cluster_ts > 0 else 0))
            var ch_bytes = chdr^.into_bytes()
            w.write_raw(Int(ch_bytes.unsafe_ptr()), len(ch_bytes))
            keep(ch_bytes)

        var plen = tracks[best_ti].byte_lens[idx]
        var tnum = tracks[best_ti].track_number
        var blk_hdr = BitWriter(20)
        _write_id(blk_hdr, EBML_ID_SIMPLE_BLOCK)
        var tnum_vint_len = 1 if tnum < 127 else 2
        _write_vint_val(blk_hdr, UInt64(tnum_vint_len + 3 + plen))
        _write_vint_val(blk_hdr, UInt64(tnum))
        var r16 = Int(rel) & 0xFFFF
        blk_hdr.write_u8(UInt8((r16 >> 8) & 0xFF))
        blk_hdr.write_u8(UInt8(r16 & 0xFF))
        blk_hdr.write_u8(UInt8(0x80) if is_key else UInt8(0x00))
        var bh_bytes = blk_hdr^.into_bytes()
        w.write_raw(Int(bh_bytes.unsafe_ptr()), len(bh_bytes))
        keep(bh_bytes)
        if plen > 0:
            w.write_raw(tracks[best_ti].payloads[idx].data_addr(), plen)
        total_written += 1

    keep(tracks)
    w.close()
    return total_written
