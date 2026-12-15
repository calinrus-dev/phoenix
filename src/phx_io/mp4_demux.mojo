"""Full hardened ISOBMFF/MP4 and fragmented CMAF demuxer producing MoQ-ready Packet timelines."""

from std.benchmark import keep
from phx_core import (
    BufferRef,
    MappedFile,
    PKT_FLAG_KEYFRAME,
    PKT_FLAG_NONE,
    Packet,
    Rational64,
)
from .bitstream import rd_fourcc, rd_u16_be, rd_u32_be, rd_u64_be

comptime MAX_MP4_DEPTH: Int = 16
comptime MAX_MP4_SAMPLES_PER_TRACK: Int = 10_000_000
comptime MAX_MP4_BOXES: Int = 262_144


@fieldwise_init
struct Mp4SampleRecord(Copyable, Movable, TrivialRegisterPassable):
    """One indexed coded sample in an MP4/CMAF track with exact file offset and MoQ GOP framing."""

    var file_offset: Int64
    var byte_size: Int32
    var dts: Int64
    var pts: Int64
    var duration: Int32
    var is_keyframe: Bool
    var group_id: UInt64
    var object_id: UInt64


struct Mp4DemuxTrack(Copyable, Movable):
    var track_id: UInt32
    var handler: String
    var codec_fourcc: String
    var timescale: UInt32
    var duration: UInt64
    var width: Int
    var height: Int
    var audio_channels: Int
    var audio_sample_rate: Int
    var edit_media_time: Int64
    var stsd_entry_bytes: List[UInt8]
    var samples: List[Mp4SampleRecord]

    # CMAF mvex/trex defaults
    var trex_default_duration: UInt32
    var trex_default_size: UInt32
    var trex_default_flags: UInt32

    # Internal parsing scratch cleared after track sample table build
    var _stts_counts: List[UInt32]
    var _stts_deltas: List[UInt32]
    var _ctts_counts: List[UInt32]
    var _ctts_offsets: List[Int32]
    var _stsc_first: List[UInt32]
    var _stsc_per_chunk: List[UInt32]
    var _stsz_fixed: UInt32
    var _stsz_count: Int
    var _stsz_sizes: List[UInt32]
    var _chunk_offsets: List[Int64]
    var _sync_samples: List[UInt32]
    var _has_stss: Bool

    def __init__(out self):
        self.track_id = 0
        self.handler = "unkn"
        self.codec_fourcc = "unkn"
        self.timescale = 0
        self.duration = 0
        self.width = 0
        self.height = 0
        self.audio_channels = 0
        self.audio_sample_rate = 0
        self.edit_media_time = 0
        self.stsd_entry_bytes = List[UInt8]()
        self.samples = List[Mp4SampleRecord]()
        self.trex_default_duration = 0
        self.trex_default_size = 0
        self.trex_default_flags = 0
        self._stts_counts = List[UInt32]()
        self._stts_deltas = List[UInt32]()
        self._ctts_counts = List[UInt32]()
        self._ctts_offsets = List[Int32]()
        self._stsc_first = List[UInt32]()
        self._stsc_per_chunk = List[UInt32]()
        self._stsz_fixed = 0
        self._stsz_count = 0
        self._stsz_sizes = List[UInt32]()
        self._chunk_offsets = List[Int64]()
        self._sync_samples = List[UInt32]()
        self._has_stss = False

    def keyframe_count(self) -> Int:
        var k = 0
        for i in range(len(self.samples)):
            if self.samples[i].is_keyframe:
                k += 1
        return k

    def total_payload_bytes(self) -> Int64:
        var s: Int64 = 0
        for i in range(len(self.samples)):
            s += Int64(self.samples[i].byte_size)
        return s


struct Mp4Demuxer(Movable):
    """Zero-copy mmap-backed ISOBMFF/MP4 + fragmented CMAF demuxer."""

    var file: MappedFile
    var major_brand: String
    var movie_timescale: UInt32
    var movie_duration: UInt64
    var is_fragmented: Bool
    var box_count: Int
    var tracks: List[Mp4DemuxTrack]

    def __init__(out self, path: String) raises:
        var f = MappedFile(path)
        if f.size < 8:
            raise Error("File too small to be a valid ISOBMFF/MP4 container")
        self.file = f^
        self.major_brand = ""
        self.movie_timescale = 0
        self.movie_duration = 0
        self.is_fragmented = False
        self.box_count = 0
        self.tracks = List[Mp4DemuxTrack]()
        self._parse_all()

    def __init__(out self, *, deinit move: Self):
        self.file = move.file^
        self.major_brand = move.major_brand^
        self.movie_timescale = move.movie_timescale
        self.movie_duration = move.movie_duration
        self.is_fragmented = move.is_fragmented
        self.box_count = move.box_count
        self.tracks = move.tracks^

    def _find_track_by_id(self, tid: UInt32) -> Int:
        for i in range(len(self.tracks)):
            if self.tracks[i].track_id == tid:
                return i
        return -1

    def _parse_all(mut self) raises:
        var ptr = self.file.ptr()
        var size = self.file.size
        self._walk_boxes(ptr, 0, size, 0, -1, 0)
        if self.box_count == 0 or len(self.tracks) == 0:
            raise Error("MP4 container contains no valid tracks")
        # Finalize standard moov sample tables (fragmented moof samples are appended during walk).
        for ti in range(len(self.tracks)):
            if self.tracks[ti]._stsz_count > 0:
                self._materialize_moov_samples(ti, Int64(size))
            self._assign_moq_groups(ti)
            # Release scratch tables immediately after indexing.
            self.tracks[ti]._stts_counts = List[UInt32]()
            self.tracks[ti]._stts_deltas = List[UInt32]()
            self.tracks[ti]._ctts_counts = List[UInt32]()
            self.tracks[ti]._ctts_offsets = List[Int32]()
            self.tracks[ti]._stsc_first = List[UInt32]()
            self.tracks[ti]._stsc_per_chunk = List[UInt32]()
            self.tracks[ti]._stsz_sizes = List[UInt32]()
            self.tracks[ti]._chunk_offsets = List[Int64]()
            self.tracks[ti]._sync_samples = List[UInt32]()

    def _walk_boxes(
        mut self,
        ptr: Pointer[UInt8, ImmutAnyOrigin],
        start: Int,
        end: Int,
        depth: Int,
        track_idx: Int,
        moof_offset: Int64,
    ) raises:
        if depth > MAX_MP4_DEPTH:
            raise Error("MP4 box nesting exceeded safe depth limit (16)")

        var pos = start
        while pos + 8 <= end:
            if self.box_count >= MAX_MP4_BOXES:
                raise Error("MP4 box count exceeded safe limit")
            var size32 = rd_u32_be(ptr, pos)
            var kind = rd_fourcc(ptr, pos + 4)
            var hdr_len = 8
            var box_size: Int64 = Int64(size32)
            if size32 == 1:
                if pos + 16 > end:
                    raise Error("Truncated 64-bit MP4 box header")
                var s64 = rd_u64_be(ptr, pos + 8)
                if s64 > UInt64(end - pos):
                    raise Error("MP4 64-bit box size exceeds file bounds")
                box_size = Int64(s64)
                hdr_len = 16
            elif size32 == 0:
                box_size = Int64(end - pos)

            if box_size < Int64(hdr_len):
                raise Error("Corrupt MP4 box size smaller than header")
            if box_size > Int64(end - pos):
                raise Error("Truncated MP4 box extends past container end")

            self.box_count += 1
            var body = pos + hdr_len
            var body_end = pos + Int(box_size)

            if kind == "ftyp" and body + 8 <= body_end:
                self.major_brand = rd_fourcc(ptr, body)
            elif kind == "mvhd" and body + 4 <= body_end:
                var ver = ptr[unsafe_offset=body]
                if ver == 0 and body + 20 <= body_end:
                    self.movie_timescale = rd_u32_be(ptr, body + 12)
                    self.movie_duration = UInt64(rd_u32_be(ptr, body + 16))
                elif ver == 1 and body + 32 <= body_end:
                    self.movie_timescale = rd_u32_be(ptr, body + 20)
                    self.movie_duration = rd_u64_be(ptr, body + 24)
            elif kind == "trak":
                self.tracks.append(Mp4DemuxTrack())
                var next_ti = len(self.tracks) - 1
                self._walk_boxes(ptr, body, body_end, depth + 1, next_ti, moof_offset)
                pos = body_end
                continue
            elif kind == "trex" and body + 24 <= body_end:
                var tid = rd_u32_be(ptr, body + 4)
                var ti = self._find_track_by_id(tid)
                if ti >= 0:
                    self.tracks[ti].trex_default_duration = rd_u32_be(ptr, body + 12)
                    self.tracks[ti].trex_default_size = rd_u32_be(ptr, body + 16)
                    self.tracks[ti].trex_default_flags = rd_u32_be(ptr, body + 20)
            elif kind == "moof":
                self.is_fragmented = True
                self._parse_moof(ptr, body, body_end, Int64(pos))
                pos = body_end
                continue
            elif track_idx >= 0:
                self._parse_track_leaf(ptr, kind, body, body_end, track_idx)

            if (
                kind == "moov"
                or kind == "mdia"
                or kind == "minf"
                or kind == "stbl"
                or kind == "edts"
                or kind == "mvex"
            ):
                self._walk_boxes(ptr, body, body_end, depth + 1, track_idx, moof_offset)
            pos = body_end

    def _parse_track_leaf(
        mut self,
        ptr: Pointer[UInt8, ImmutAnyOrigin],
        kind: String,
        body: Int,
        body_end: Int,
        ti: Int,
    ) raises:
        if kind == "tkhd" and body + 4 <= body_end:
            var ver = ptr[unsafe_offset=body]
            if ver == 0 and body + 84 <= body_end:
                self.tracks[ti].track_id = rd_u32_be(ptr, body + 12)
                self.tracks[ti].width = Int(rd_u32_be(ptr, body + 76) >> 16)
                self.tracks[ti].height = Int(rd_u32_be(ptr, body + 80) >> 16)
            elif ver == 1 and body + 96 <= body_end:
                self.tracks[ti].track_id = rd_u32_be(ptr, body + 20)
                self.tracks[ti].width = Int(rd_u32_be(ptr, body + 88) >> 16)
                self.tracks[ti].height = Int(rd_u32_be(ptr, body + 92) >> 16)
        elif kind == "mdhd" and body + 4 <= body_end:
            var ver = ptr[unsafe_offset=body]
            if ver == 0 and body + 20 <= body_end:
                self.tracks[ti].timescale = rd_u32_be(ptr, body + 12)
                self.tracks[ti].duration = UInt64(rd_u32_be(ptr, body + 16))
            elif ver == 1 and body + 32 <= body_end:
                self.tracks[ti].timescale = rd_u32_be(ptr, body + 20)
                self.tracks[ti].duration = rd_u64_be(ptr, body + 24)
        elif kind == "hdlr" and body + 12 <= body_end:
            self.tracks[ti].handler = rd_fourcc(ptr, body + 8)
        elif kind == "elst" and body + 8 <= body_end:
            var ver = ptr[unsafe_offset=body]
            var cnt = Int(rd_u32_be(ptr, body + 4))
            if cnt > 0:
                if ver == 0 and body + 20 <= body_end:
                    var mt = Int32(rd_u32_be(ptr, body + 12))
                    if mt > 0:
                        self.tracks[ti].edit_media_time = Int64(mt)
                elif ver == 1 and body + 28 <= body_end:
                    var mt = Int64(rd_u64_be(ptr, body + 16))
                    if mt > 0:
                        self.tracks[ti].edit_media_time = mt
        elif kind == "stsd" and body + 16 <= body_end:
            var count = rd_u32_be(ptr, body + 4)
            if count > 0:
                var esz = Int(rd_u32_be(ptr, body + 8))
                if esz >= 8 and body + 8 + esz <= body_end:
                    self.tracks[ti].codec_fourcc = rd_fourcc(ptr, body + 12)
                    self.tracks[ti].stsd_entry_bytes = List[UInt8](capacity=esz)
                    for k in range(esz):
                        self.tracks[ti].stsd_entry_bytes.append(ptr[unsafe_offset=body + 8 + k])
                    # Visual sample entry width/height at +32/+34; audio ch/sr at +24/+32.
                    if esz >= 36 and self.tracks[ti].handler == "vide":
                        var w = Int(rd_u16_be(ptr, body + 8 + 32))
                        var h = Int(rd_u16_be(ptr, body + 8 + 34))
                        if w > 0 and h > 0:
                            self.tracks[ti].width = w
                            self.tracks[ti].height = h
                    elif esz >= 36 and self.tracks[ti].handler == "soun":
                        self.tracks[ti].audio_channels = Int(rd_u16_be(ptr, body + 8 + 24))
                        self.tracks[ti].audio_sample_rate = Int(rd_u32_be(ptr, body + 8 + 32) >> 16)
        elif kind == "stts" and body + 8 <= body_end:
            var n = Int(rd_u32_be(ptr, body + 4))
            if n < 0 or n > MAX_MP4_SAMPLES_PER_TRACK or body + 8 + n * 8 > body_end:
                raise Error("Corrupt or oversized MP4 stts table")
            var p = body + 8
            for _ in range(n):
                self.tracks[ti]._stts_counts.append(rd_u32_be(ptr, p))
                self.tracks[ti]._stts_deltas.append(rd_u32_be(ptr, p + 4))
                p += 8
        elif kind == "ctts" and body + 8 <= body_end:
            var ver = ptr[unsafe_offset=body]
            var n = Int(rd_u32_be(ptr, body + 4))
            if n < 0 or n > MAX_MP4_SAMPLES_PER_TRACK or body + 8 + n * 8 > body_end:
                raise Error("Corrupt or oversized MP4 ctts table")
            var p = body + 8
            for _ in range(n):
                self.tracks[ti]._ctts_counts.append(rd_u32_be(ptr, p))
                var raw_off = rd_u32_be(ptr, p + 4)
                if ver == 0:
                    self.tracks[ti]._ctts_offsets.append(Int32(raw_off))
                else:
                    self.tracks[ti]._ctts_offsets.append(Int32(raw_off))
                p += 8
        elif kind == "stsc" and body + 8 <= body_end:
            var n = Int(rd_u32_be(ptr, body + 4))
            if n < 0 or n > MAX_MP4_SAMPLES_PER_TRACK or body + 8 + n * 12 > body_end:
                raise Error("Corrupt or oversized MP4 stsc table")
            var p = body + 8
            for _ in range(n):
                self.tracks[ti]._stsc_first.append(rd_u32_be(ptr, p))
                self.tracks[ti]._stsc_per_chunk.append(rd_u32_be(ptr, p + 4))
                p += 12
        elif kind == "stsz" and body + 12 <= body_end:
            var fixed = rd_u32_be(ptr, body + 4)
            var cnt = Int(rd_u32_be(ptr, body + 8))
            if cnt < 0 or cnt > MAX_MP4_SAMPLES_PER_TRACK:
                raise Error("MP4 stsz sample_count exceeds safe bound (OOM guard)")
            self.tracks[ti]._stsz_fixed = fixed
            self.tracks[ti]._stsz_count = cnt
            if fixed == 0:
                if body + 12 + cnt * 4 > body_end:
                    raise Error("Truncated MP4 stsz table")
                var p = body + 12
                for _ in range(cnt):
                    self.tracks[ti]._stsz_sizes.append(rd_u32_be(ptr, p))
                    p += 4
        elif kind == "stco" and body + 8 <= body_end:
            var n = Int(rd_u32_be(ptr, body + 4))
            if n < 0 or n > MAX_MP4_SAMPLES_PER_TRACK or body + 8 + n * 4 > body_end:
                raise Error("Corrupt or truncated MP4 stco table")
            var p = body + 8
            for _ in range(n):
                self.tracks[ti]._chunk_offsets.append(Int64(rd_u32_be(ptr, p)))
                p += 4
        elif kind == "co64" and body + 8 <= body_end:
            var n = Int(rd_u32_be(ptr, body + 4))
            if n < 0 or n > MAX_MP4_SAMPLES_PER_TRACK or body + 8 + n * 8 > body_end:
                raise Error("Corrupt or truncated MP4 co64 table")
            var p = body + 8
            for _ in range(n):
                self.tracks[ti]._chunk_offsets.append(Int64(rd_u64_be(ptr, p)))
                p += 8
        elif kind == "stss" and body + 8 <= body_end:
            var n = Int(rd_u32_be(ptr, body + 4))
            if n < 0 or n > MAX_MP4_SAMPLES_PER_TRACK or body + 8 + n * 4 > body_end:
                raise Error("Corrupt or truncated MP4 stss table")
            self.tracks[ti]._has_stss = True
            var p = body + 8
            for _ in range(n):
                self.tracks[ti]._sync_samples.append(rd_u32_be(ptr, p))
                p += 4

    def _materialize_moov_samples(mut self, ti: Int, file_size: Int64) raises:
        var cnt = self.tracks[ti]._stsz_count
        var n_chunks = len(self.tracks[ti]._chunk_offsets)
        var n_stsc = len(self.tracks[ti]._stsc_first)
        if cnt <= 0 or n_chunks == 0 or n_stsc == 0:
            return

        # Precompute per-sample offsets from stsc + stco/co64 + stsz.
        var sample_offsets = List[Int64](capacity=cnt)
        var sample_sizes = List[Int32](capacity=cnt)
        var s_idx = 0
        for stsc_i in range(n_stsc):
            var first_chunk = Int(self.tracks[ti]._stsc_first[stsc_i]) - 1
            var last_chunk = (
                Int(self.tracks[ti]._stsc_first[stsc_i + 1]) - 1
                if stsc_i + 1 < n_stsc
                else n_chunks
            )
            if first_chunk < 0 or first_chunk >= n_chunks:
                raise Error("MP4 stsc chunk index out of bounds")
            if last_chunk > n_chunks:
                last_chunk = n_chunks
            var spc = Int(self.tracks[ti]._stsc_per_chunk[stsc_i])
            if spc <= 0:
                raise Error("MP4 stsc samples_per_chunk must be positive")
            for ch in range(first_chunk, last_chunk):
                var off = self.tracks[ti]._chunk_offsets[ch]
                for _ in range(spc):
                    if s_idx >= cnt:
                        break
                    var sz = Int64(
                        self.tracks[ti]._stsz_fixed
                        if self.tracks[ti]._stsz_fixed != 0
                        else self.tracks[ti]._stsz_sizes[s_idx]
                    )
                    if off < 0 or sz < 0 or off + sz > file_size:
                        raise Error("MP4 sample payload exceeds file bounds")
                    sample_offsets.append(off)
                    sample_sizes.append(Int32(sz))
                    off += sz
                    s_idx += 1
                if s_idx >= cnt:
                    break
            if s_idx >= cnt:
                break

        var actual_cnt = len(sample_offsets)
        # Build DTS & duration from stts.
        var dts_list = List[Int64](capacity=actual_cnt)
        var dur_list = List[Int32](capacity=actual_cnt)
        var cur_dts: Int64 = 0
        for i in range(len(self.tracks[ti]._stts_counts)):
            var c = Int(self.tracks[ti]._stts_counts[i])
            var d = Int64(self.tracks[ti]._stts_deltas[i])
            for _ in range(c):
                if len(dts_list) >= actual_cnt:
                    break
                dts_list.append(cur_dts)
                dur_list.append(Int32(d))
                cur_dts += d
        while len(dts_list) < actual_cnt:
            dts_list.append(cur_dts)
            dur_list.append(0)

        # Build CTTS offsets (composition time = PTS - DTS).
        var ctts_list = List[Int64](length=actual_cnt, fill=0)
        var c_pos = 0
        for i in range(len(self.tracks[ti]._ctts_counts)):
            var c = Int(self.tracks[ti]._ctts_counts[i])
            var off_v = Int64(self.tracks[ti]._ctts_offsets[i])
            for _ in range(c):
                if c_pos >= actual_cnt:
                    break
                ctts_list[c_pos] = off_v
                c_pos += 1

        # Build keyframe flags from stss (1-based sample numbers).
        var key_flags = List[Bool](length=actual_cnt, fill=not self.tracks[ti]._has_stss)
        if self.tracks[ti]._has_stss:
            for i in range(len(self.tracks[ti]._sync_samples)):
                var k1 = Int(self.tracks[ti]._sync_samples[i]) - 1
                if k1 >= 0 and k1 < actual_cnt:
                    key_flags[k1] = True

        self.tracks[ti].samples = List[Mp4SampleRecord](capacity=actual_cnt)
        for i in range(actual_cnt):
            var dts = dts_list[i]
            var pts = dts + ctts_list[i]
            self.tracks[ti].samples.append(
                Mp4SampleRecord(
                    sample_offsets[i],
                    sample_sizes[i],
                    dts,
                    pts,
                    dur_list[i],
                    key_flags[i],
                    0,
                    0,
                )
            )

    def _parse_moof(
        mut self,
        ptr: Pointer[UInt8, ImmutAnyOrigin],
        start: Int,
        end: Int,
        moof_pos: Int64,
    ) raises:
        """Parses CMAF moof -> traf (tfhd, tfdt, trun) fragmented sample runs."""
        var pos = start
        while pos + 8 <= end:
            var sz = Int(rd_u32_be(ptr, pos))
            var kind = rd_fourcc(ptr, pos + 4)
            if sz < 8 or pos + sz > end:
                raise Error("Truncated box inside moof")
            if kind == "traf":
                self._parse_traf(ptr, pos + 8, pos + sz, moof_pos)
            pos += sz

    def _parse_traf(
        mut self,
        ptr: Pointer[UInt8, ImmutAnyOrigin],
        start: Int,
        end: Int,
        moof_pos: Int64,
    ) raises:
        var ti: Int = -1
        var base_offset: Int64 = moof_pos
        var def_dur: UInt32 = 0
        var def_sz: UInt32 = 0
        var def_flags: UInt32 = 0
        var cur_dts: Int64 = 0
        var has_tfdt = False
        var file_size = Int64(self.file.size)

        var pos = start
        while pos + 8 <= end:
            var sz = Int(rd_u32_be(ptr, pos))
            var kind = rd_fourcc(ptr, pos + 4)
            if sz < 8 or pos + sz > end:
                raise Error("Truncated box inside traf")
            var b = pos + 8
            var bend = pos + sz

            if kind == "tfhd" and b + 8 <= bend:
                var flags = rd_u32_be(ptr, b) & 0x00FFFFFF
                var tid = rd_u32_be(ptr, b + 4)
                ti = self._find_track_by_id(tid)
                if ti >= 0:
                    def_dur = self.tracks[ti].trex_default_duration
                    def_sz = self.tracks[ti].trex_default_size
                    def_flags = self.tracks[ti].trex_default_flags
                var p = b + 8
                if (flags & 0x000001) != 0 and p + 8 <= bend:
                    base_offset = Int64(rd_u64_be(ptr, p))
                    p += 8
                if (flags & 0x000002) != 0 and p + 4 <= bend:
                    p += 4  # sample_description_index
                if (flags & 0x000008) != 0 and p + 4 <= bend:
                    def_dur = rd_u32_be(ptr, p)
                    p += 4
                if (flags & 0x000010) != 0 and p + 4 <= bend:
                    def_sz = rd_u32_be(ptr, p)
                    p += 4
                if (flags & 0x000020) != 0 and p + 4 <= bend:
                    def_flags = rd_u32_be(ptr, p)
                    p += 4
            elif kind == "tfdt" and b + 8 <= bend:
                var ver = ptr[unsafe_offset=b]
                if ver == 1 and b + 12 <= bend:
                    cur_dts = Int64(rd_u64_be(ptr, b + 4))
                else:
                    cur_dts = Int64(rd_u32_be(ptr, b + 4))
                has_tfdt = True
            elif kind == "trun" and ti >= 0 and b + 8 <= bend:
                var ver = ptr[unsafe_offset=b]
                var flags = rd_u32_be(ptr, b) & 0x00FFFFFF
                var scnt = Int(rd_u32_be(ptr, b + 4))
                if scnt < 0 or len(self.tracks[ti].samples) + scnt > MAX_MP4_SAMPLES_PER_TRACK:
                    raise Error("CMAF trun sample count exceeds safe bound")
                var p = b + 8
                var data_off: Int64 = base_offset
                if (flags & 0x000001) != 0 and p + 4 <= bend:
                    data_off = base_offset + Int64(Int32(rd_u32_be(ptr, p)))
                    p += 4
                var first_flags: UInt32 = def_flags
                var has_first_flags = (flags & 0x000004) != 0
                if has_first_flags and p + 4 <= bend:
                    first_flags = rd_u32_be(ptr, p)
                    p += 4

                if not has_tfdt and len(self.tracks[ti].samples) > 0:
                    var prev = self.tracks[ti].samples[len(self.tracks[ti].samples) - 1]
                    cur_dts = prev.dts + Int64(prev.duration)

                var has_dur = (flags & 0x000100) != 0
                var has_sz = (flags & 0x000200) != 0
                var has_fl = (flags & 0x000400) != 0
                var has_cto = (flags & 0x000800) != 0

                for i in range(scnt):
                    var s_dur = def_dur
                    var s_sz = def_sz
                    var s_fl = first_flags if (i == 0 and has_first_flags) else def_flags
                    var s_cto: Int64 = 0
                    if has_dur and p + 4 <= bend:
                        s_dur = rd_u32_be(ptr, p)
                        p += 4
                    if has_sz and p + 4 <= bend:
                        s_sz = rd_u32_be(ptr, p)
                        p += 4
                    if has_fl and p + 4 <= bend:
                        s_fl = rd_u32_be(ptr, p)
                        p += 4
                    if has_cto and p + 4 <= bend:
                        var raw_cto = rd_u32_be(ptr, p)
                        s_cto = Int64(Int32(raw_cto)) if ver == 1 else Int64(raw_cto)
                        p += 4

                    if data_off < 0 or data_off + Int64(s_sz) > file_size:
                        raise Error("CMAF trun sample payload exceeds file bounds")

                    # ISO 14496-12 sample_is_non_sync_sample = bit 16 (0x00010000).
                    var is_key = (
                        True
                        if self.tracks[ti].handler == "soun"
                        else ((s_fl & 0x00010000) == 0)
                    )
                    self.tracks[ti].samples.append(
                        Mp4SampleRecord(
                            data_off,
                            Int32(s_sz),
                            cur_dts,
                            cur_dts + s_cto,
                            Int32(s_dur),
                            is_key,
                            0,
                            0,
                        )
                    )
                    data_off += Int64(s_sz)
                    cur_dts += Int64(s_dur)

            pos += sz

    def _assign_moq_groups(mut self, ti: Int):
        """Maps GOP keyframes cleanly onto MoQ (group_id, object_id) streams."""
        var gid: UInt64 = 0
        var oid: UInt64 = 0
        for i in range(len(self.tracks[ti].samples)):
            if self.tracks[ti].samples[i].is_keyframe and i > 0:
                gid += 1
                oid = 0
            self.tracks[ti].samples[i].group_id = gid
            self.tracks[ti].samples[i].object_id = oid
            oid += 1

    def read_packet(self, track_idx: Int, sample_idx: Int) raises -> Packet:
        if track_idx < 0 or track_idx >= len(self.tracks):
            raise Error("MP4 track index out of range")
        var n = len(self.tracks[track_idx].samples)
        if sample_idx < 0 or sample_idx >= n:
            raise Error("MP4 sample index out of range")

        var s = self.tracks[track_idx].samples[sample_idx]
        var sz = Int(s.byte_size)
        var buf = BufferRef(sz, 64, False)
        var dst = buf.write_ptr()
        var src = Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=self.file.data_addr + Int(s.file_offset)
        )
        for i in range(sz):
            dst[unsafe_offset=i] = src[unsafe_offset=i]

        var ts = Int64(self.tracks[track_idx].timescale)
        var tb = Rational64(1, ts if ts > 0 else 90000)
        var flags = PKT_FLAG_KEYFRAME if s.is_keyframe else PKT_FLAG_NONE
        return Packet(
            buf^,
            sz,
            pts=s.pts,
            dts=s.dts,
            duration=Int64(s.duration),
            timebase=tb,
            stream_index=Int32(track_idx),
            group_id=s.group_id,
            object_id=s.object_id,
            flags=flags,
        )

    def sample_data_addr(self, track_idx: Int, sample_idx: Int) -> Int:
        """Zero-copy direct mmap pointer for lossless remuxing without packet allocation."""
        return self.file.data_addr + Int(self.tracks[track_idx].samples[sample_idx].file_offset)

    def find_video_track(self) -> Int:
        for i in range(len(self.tracks)):
            if self.tracks[i].handler == "vide" and len(self.tracks[i].samples) > 0:
                return i
        return -1

    def find_audio_track(self) -> Int:
        for i in range(len(self.tracks)):
            if self.tracks[i].handler == "soun" and len(self.tracks[i].samples) > 0:
                return i
        return -1
