"""Faststart ISOBMFF/MP4 muxer & lossless remuxer (MP4->MP4 faststart/trim, MP4->IVF, IVF->MP4)."""

from std.benchmark import keep
from phx_core import BufferRef, BufferedWriter, Rational64
from .bitstream import BitWriter
from .ivf import IvfReader, IvfWriter
from .mp4_demux import Mp4Demuxer, Mp4SampleRecord
from .obu import build_av1c_payload, parse_obu_packet


def _append_bytes(mut dst: BitWriter, ref src: List[UInt8]):
    for i in range(len(src)):
        dst.write_u8(src[i])


def _wrap_box(kind: String, ref body: List[UInt8]) -> List[UInt8]:
    var bw = BitWriter(8 + len(body))
    bw.write_u32_be(UInt32(8 + len(body)))
    bw.write_ascii(kind)
    _append_bytes(bw, body)
    return bw^.into_bytes()


def _wrap_full_box(kind: String, version: UInt8, flags: UInt32, ref body: List[UInt8]) -> List[UInt8]:
    var bw = BitWriter(12 + len(body))
    bw.write_u32_be(UInt32(12 + len(body)))
    bw.write_ascii(kind)
    bw.write_u32_be((UInt32(version) << 24) | (flags & 0x00FFFFFF))
    _append_bytes(bw, body)
    return bw^.into_bytes()


struct _MuxTrackData(Copyable, Movable):
    var track_id: UInt32
    var handler: String
    var codec_fourcc: String
    var timescale: UInt32
    var width: Int
    var height: Int
    var stsd_entry: List[UInt8]
    var samples: List[Mp4SampleRecord]
    var payload_addrs: List[Int]

    def __init__(
        out self,
        track_id: UInt32,
        handler: String,
        codec_fourcc: String,
        timescale: UInt32,
        width: Int,
        height: Int,
        var stsd_entry: List[UInt8],
    ):
        self.track_id = track_id
        self.handler = handler
        self.codec_fourcc = codec_fourcc
        self.timescale = timescale
        self.width = width
        self.height = height
        self.stsd_entry = stsd_entry^
        self.samples = List[Mp4SampleRecord]()
        self.payload_addrs = List[Int]()

    def total_duration(self) -> UInt64:
        var d: UInt64 = 0
        for i in range(len(self.samples)):
            var dur = self.samples[i].duration
            if dur > 0:
                d += UInt64(dur)
        return d

    def total_bytes(self) -> Int64:
        var b: Int64 = 0
        for i in range(len(self.samples)):
            b += Int64(self.samples[i].byte_size)
        return b


def _build_trak_box(ref trk: _MuxTrackData, mvhd_timescale: UInt32, chunk_offset: Int64, use_co64: Bool) -> List[UInt8]:
    var n = len(trk.samples)
    var mdia_dur = trk.total_duration()
    var tkhd_dur = (
        (mdia_dur * UInt64(mvhd_timescale)) // UInt64(trk.timescale)
        if trk.timescale > 0
        else mdia_dur
    )

    # tkhd (version 0, flags=3: enabled + in_movie)
    var tkhd_body = BitWriter(80)
    tkhd_body.write_u32_be(0)  # creation
    tkhd_body.write_u32_be(0)  # modification
    tkhd_body.write_u32_be(trk.track_id)
    tkhd_body.write_u32_be(0)  # reserved
    tkhd_body.write_u32_be(UInt32(tkhd_dur))
    tkhd_body.write_u32_be(0)  # reserved
    tkhd_body.write_u32_be(0)  # reserved
    tkhd_body.write_u32_be(0)  # layer + alternate_group
    var vol: UInt32 = 0x01000000 if trk.handler == "soun" else 0
    tkhd_body.write_u32_be(vol)  # volume + reserved
    # Unity 3x3 matrix (36 bytes)
    tkhd_body.write_u32_be(0x00010000)
    tkhd_body.write_u32_be(0)
    tkhd_body.write_u32_be(0)
    tkhd_body.write_u32_be(0)
    tkhd_body.write_u32_be(0x00010000)
    tkhd_body.write_u32_be(0)
    tkhd_body.write_u32_be(0)
    tkhd_body.write_u32_be(0)
    tkhd_body.write_u32_be(0x40000000)
    tkhd_body.write_u32_be(UInt32(trk.width) << 16)
    tkhd_body.write_u32_be(UInt32(trk.height) << 16)
    var tkhd = _wrap_full_box("tkhd", 0, 3, tkhd_body.buf)

    # mdhd (version 0)
    var mdhd_body = BitWriter(24)
    mdhd_body.write_u32_be(0)
    mdhd_body.write_u32_be(0)
    mdhd_body.write_u32_be(trk.timescale)
    mdhd_body.write_u32_be(UInt32(mdia_dur))
    mdhd_body.write_u32_be(0x55C40000)  # 'und' language + pre_defined
    var mdhd = _wrap_full_box("mdhd", 0, 0, mdhd_body.buf)

    # hdlr
    var hdlr_body = BitWriter(32)
    hdlr_body.write_u32_be(0)  # pre_defined
    hdlr_body.write_ascii(trk.handler)
    hdlr_body.write_u32_be(0)
    hdlr_body.write_u32_be(0)
    hdlr_body.write_u32_be(0)
    hdlr_body.write_ascii("Phoenix Media")
    hdlr_body.write_u8(0)
    var hdlr = _wrap_full_box("hdlr", 0, 0, hdlr_body.buf)

    # vmhd / smhd
    var media_hdr: List[UInt8]
    if trk.handler == "soun":
        var sm = BitWriter(4)
        sm.write_u32_be(0)
        media_hdr = _wrap_full_box("smhd", 0, 0, sm.buf)
    else:
        var vm = BitWriter(8)
        vm.write_u32_be(0)
        vm.write_u32_be(0)
        media_hdr = _wrap_full_box("vmhd", 0, 1, vm.buf)

    # dinf -> dref -> url (self-contained flag=1)
    var url_box = _wrap_full_box("url ", 0, 1, List[UInt8]())
    var dref_body = BitWriter(4 + len(url_box))
    dref_body.write_u32_be(1)
    _append_bytes(dref_body, url_box)
    var dref = _wrap_full_box("dref", 0, 0, dref_body.buf)
    var dinf = _wrap_box("dinf", dref)

    # stsd
    var stsd_body = BitWriter(4 + len(trk.stsd_entry))
    stsd_body.write_u32_be(1)
    _append_bytes(stsd_body, trk.stsd_entry)
    var stsd = _wrap_full_box("stsd", 0, 0, stsd_body.buf)

    # stts (RLE compressed)
    var stts_cnts = List[UInt32]()
    var stts_dels = List[UInt32]()
    for i in range(n):
        var d = UInt32(trk.samples[i].duration)
        if len(stts_dels) > 0 and stts_dels[len(stts_dels) - 1] == d:
            stts_cnts[len(stts_cnts) - 1] += 1
        else:
            stts_cnts.append(1)
            stts_dels.append(d)
    var stts_body = BitWriter(4 + len(stts_cnts) * 8)
    stts_body.write_u32_be(UInt32(len(stts_cnts)))
    for i in range(len(stts_cnts)):
        stts_body.write_u32_be(stts_cnts[i])
        stts_body.write_u32_be(stts_dels[i])
    var stts = _wrap_full_box("stts", 0, 0, stts_body.buf)

    # ctts (only emit if any sample has pts != dts)
    var need_ctts = False
    var has_neg_ctts = False
    for i in range(n):
        var diff = trk.samples[i].pts - trk.samples[i].dts
        if diff != 0:
            need_ctts = True
            if diff < 0:
                has_neg_ctts = True
    var ctts = List[UInt8]()
    if need_ctts:
        var cc = List[UInt32]()
        var co = List[Int32]()
        for i in range(n):
            var diff = Int32(trk.samples[i].pts - trk.samples[i].dts)
            if len(co) > 0 and co[len(co) - 1] == diff:
                cc[len(cc) - 1] += 1
            else:
                cc.append(1)
                co.append(diff)
        var ctts_body = BitWriter(4 + len(cc) * 8)
        ctts_body.write_u32_be(UInt32(len(cc)))
        for i in range(len(cc)):
            ctts_body.write_u32_be(cc[i])
            ctts_body.write_u32_be(UInt32(co[i]))
        var ver: UInt8 = 1 if has_neg_ctts else 0
        ctts = _wrap_full_box("ctts", ver, 0, ctts_body.buf)

    # stss (only for video when not all samples are keyframes)
    var stss = List[UInt8]()
    if trk.handler == "vide":
        var keys = List[UInt32]()
        for i in range(n):
            if trk.samples[i].is_keyframe:
                keys.append(UInt32(i + 1))
        if len(keys) > 0 and len(keys) < n:
            var stss_body = BitWriter(4 + len(keys) * 4)
            stss_body.write_u32_be(UInt32(len(keys)))
            for i in range(len(keys)):
                stss_body.write_u32_be(keys[i])
            stss = _wrap_full_box("stss", 0, 0, stss_body.buf)

    # stsc (1 single contiguous chunk per track -> optimal sequential read!)
    var stsc_body = BitWriter(16)
    stsc_body.write_u32_be(1)
    stsc_body.write_u32_be(1)  # first_chunk
    stsc_body.write_u32_be(UInt32(n))  # samples_per_chunk
    stsc_body.write_u32_be(1)  # sample_description_index
    var stsc = _wrap_full_box("stsc", 0, 0, stsc_body.buf)

    # stsz
    var stsz_body = BitWriter(8 + n * 4)
    stsz_body.write_u32_be(0)
    stsz_body.write_u32_be(UInt32(n))
    for i in range(n):
        stsz_body.write_u32_be(UInt32(trk.samples[i].byte_size))
    var stsz = _wrap_full_box("stsz", 0, 0, stsz_body.buf)

    # stco or co64
    var stco: List[UInt8]
    if use_co64:
        var co_body = BitWriter(12)
        co_body.write_u32_be(1)
        co_body.write_u32_be(UInt32((UInt64(chunk_offset) >> 32) & 0xFFFFFFFF))
        co_body.write_u32_be(UInt32(UInt64(chunk_offset) & 0xFFFFFFFF))
        stco = _wrap_full_box("co64", 0, 0, co_body.buf)
    else:
        var co_body = BitWriter(8)
        co_body.write_u32_be(1)
        co_body.write_u32_be(UInt32(chunk_offset))
        stco = _wrap_full_box("stco", 0, 0, co_body.buf)

    var stbl_body = BitWriter(len(stsd) + len(stts) + len(ctts) + len(stss) + len(stsc) + len(stsz) + len(stco))
    _append_bytes(stbl_body, stsd)
    _append_bytes(stbl_body, stts)
    if len(ctts) > 0:
        _append_bytes(stbl_body, ctts)
    if len(stss) > 0:
        _append_bytes(stbl_body, stss)
    _append_bytes(stbl_body, stsc)
    _append_bytes(stbl_body, stsz)
    _append_bytes(stbl_body, stco)
    var stbl = _wrap_box("stbl", stbl_body.buf)

    var minf_body = BitWriter(len(media_hdr) + len(dinf) + len(stbl))
    _append_bytes(minf_body, media_hdr)
    _append_bytes(minf_body, dinf)
    _append_bytes(minf_body, stbl)
    var minf = _wrap_box("minf", minf_body.buf)

    var mdia_body = BitWriter(len(mdhd) + len(hdlr) + len(minf))
    _append_bytes(mdia_body, mdhd)
    _append_bytes(mdia_body, hdlr)
    _append_bytes(mdia_body, minf)
    var mdia = _wrap_box("mdia", mdia_body.buf)

    var trak_body = BitWriter(len(tkhd) + len(mdia))
    _append_bytes(trak_body, tkhd)
    _append_bytes(trak_body, mdia)
    return _wrap_box("trak", trak_body.buf)


def _build_moov_box(
    ref tracks: List[_MuxTrackData],
    mvhd_timescale: UInt32,
    ref chunk_offsets: List[Int64],
    use_co64: Bool,
) -> List[UInt8]:
    var max_dur: UInt64 = 0
    var max_tid: UInt32 = 0
    for i in range(len(tracks)):
        var d = tracks[i].total_duration()
        var scaled = (
            (d * UInt64(mvhd_timescale)) // UInt64(tracks[i].timescale)
            if tracks[i].timescale > 0
            else d
        )
        if scaled > max_dur:
            max_dur = scaled
        if tracks[i].track_id > max_tid:
            max_tid = tracks[i].track_id

    # mvhd (version 0)
    var mvhd_body = BitWriter(96)
    mvhd_body.write_u32_be(0)  # creation
    mvhd_body.write_u32_be(0)  # modification
    mvhd_body.write_u32_be(mvhd_timescale)
    mvhd_body.write_u32_be(UInt32(max_dur))
    mvhd_body.write_u32_be(0x00010000)  # rate = 1.0
    mvhd_body.write_u32_be(0x01000000)  # volume = 1.0 + reserved
    mvhd_body.write_u32_be(0)
    mvhd_body.write_u32_be(0)
    # Unity matrix
    mvhd_body.write_u32_be(0x00010000)
    mvhd_body.write_u32_be(0)
    mvhd_body.write_u32_be(0)
    mvhd_body.write_u32_be(0)
    mvhd_body.write_u32_be(0x00010000)
    mvhd_body.write_u32_be(0)
    mvhd_body.write_u32_be(0)
    mvhd_body.write_u32_be(0)
    mvhd_body.write_u32_be(0x40000000)
    for _ in range(6):
        mvhd_body.write_u32_be(0)  # pre_defined
    mvhd_body.write_u32_be(max_tid + 1)
    var mvhd = _wrap_full_box("mvhd", 0, 0, mvhd_body.buf)

    var moov_body = BitWriter(len(mvhd) + 256)
    _append_bytes(moov_body, mvhd)
    for i in range(len(tracks)):
        var tb = _build_trak_box(tracks[i], mvhd_timescale, chunk_offsets[i], use_co64)
        _append_bytes(moov_body, tb)
    return _wrap_box("moov", moov_body.buf)


def _write_faststart_mp4(path: String, ref tracks: List[_MuxTrackData], major_brand: String) raises:
    """Writes a web-ready Faststart MP4 (ftyp -> moov -> mdat) in one single output pass."""
    var ftyp_body = BitWriter(16)
    ftyp_body.write_ascii(major_brand if major_brand.byte_length() == 4 else "isom")
    ftyp_body.write_u32_be(512)
    ftyp_body.write_ascii("isom")
    ftyp_body.write_ascii("iso2")
    ftyp_body.write_ascii("mp41")
    var ftyp = _wrap_box("ftyp", ftyp_body.buf)

    var mvhd_ts: UInt32 = 1000
    var total_mdat_payload: Int64 = 0
    for i in range(len(tracks)):
        total_mdat_payload += tracks[i].total_bytes()

    var dummy_offs = List[Int64](length=len(tracks), fill=0)
    var probe_moov = _build_moov_box(tracks, mvhd_ts, dummy_offs, False)
    var mdat_hdr_size: Int64 = 16 if (total_mdat_payload + 8) > 0xFFFFFFFF else 8
    var mdat_data_start = Int64(len(ftyp)) + Int64(len(probe_moov)) + mdat_hdr_size
    var use_co64 = (mdat_data_start + total_mdat_payload) > 0xFFFFFFFF
    if use_co64:
        probe_moov = _build_moov_box(tracks, mvhd_ts, dummy_offs, True)
        mdat_data_start = Int64(len(ftyp)) + Int64(len(probe_moov)) + mdat_hdr_size

    var real_offs = List[Int64](capacity=len(tracks))
    var cur = mdat_data_start
    for i in range(len(tracks)):
        real_offs.append(cur)
        cur += tracks[i].total_bytes()

    var moov = _build_moov_box(tracks, mvhd_ts, real_offs, use_co64)

    var w = BufferedWriter(path)
    w.write_raw(Int(ftyp.unsafe_ptr()), len(ftyp))
    keep(ftyp)
    w.write_raw(Int(moov.unsafe_ptr()), len(moov))
    keep(moov)

    var mdat_hdr = BitWriter(16)
    if mdat_hdr_size == 16:
        mdat_hdr.write_u32_be(1)
        mdat_hdr.write_ascii("mdat")
        var full_sz = UInt64(total_mdat_payload + 16)
        mdat_hdr.write_u32_be(UInt32((full_sz >> 32) & 0xFFFFFFFF))
        mdat_hdr.write_u32_be(UInt32(full_sz & 0xFFFFFFFF))
    else:
        mdat_hdr.write_u32_be(UInt32(total_mdat_payload + 8))
        mdat_hdr.write_ascii("mdat")
    w.write_raw(mdat_hdr.data_addr(), mdat_hdr.byte_len())
    keep(mdat_hdr)

    for ti in range(len(tracks)):
        for si in range(len(tracks[ti].samples)):
            var sz = Int(tracks[ti].samples[si].byte_size)
            if sz > 0:
                w.write_raw(tracks[ti].payload_addrs[si], sz)
    w.close()


def remux_mp4_to_mp4(
    in_path: String,
    out_path: String,
    select_track_id: Int = 0,
    trim_start_s: Float64 = -1.0,
    trim_end_s: Float64 = -1.0,
) raises -> Tuple[Int, Int]:
    """Lossless zero-transcode MP4/CMAF -> Faststart MP4 remux with optional keyframe-aligned trim.

    Returns (tracks_written, total_samples_written).
    """
    var demux = Mp4Demuxer(in_path)

    # If trimming and a video track exists, snap start time back to the nearest video keyframe!
    var eff_start_s = trim_start_s
    if trim_start_s > 0.0:
        for ti in range(len(demux.tracks)):
            if demux.tracks[ti].handler == "vide" and demux.tracks[ti].timescale > 0:
                var ts = Float64(demux.tracks[ti].timescale)
                var target_dts = Int64(trim_start_s * ts)
                var snap_dts: Int64 = 0
                for si in range(len(demux.tracks[ti].samples)):
                    var s = demux.tracks[ti].samples[si]
                    if s.is_keyframe and s.dts <= target_dts:
                        snap_dts = s.dts
                eff_start_s = Float64(snap_dts) / ts
                break

    var out_tracks = List[_MuxTrackData]()
    var total_samples = 0

    for ti in range(len(demux.tracks)):
        var tid = demux.tracks[ti].track_id
        if select_track_id > 0 and Int(tid) != select_track_id:
            continue
        if len(demux.tracks[ti].samples) == 0 or len(demux.tracks[ti].stsd_entry_bytes) == 0:
            continue
        var mt = _MuxTrackData(
            tid,
            demux.tracks[ti].handler,
            demux.tracks[ti].codec_fourcc,
            demux.tracks[ti].timescale if demux.tracks[ti].timescale > 0 else 90000,
            demux.tracks[ti].width,
            demux.tracks[ti].height,
            demux.tracks[ti].stsd_entry_bytes.copy(),
        )
        var ts = Float64(mt.timescale)
        var start_ticks: Int64 = Int64(eff_start_s * ts) if eff_start_s > 0.0 else -1
        var end_ticks: Int64 = Int64(trim_end_s * ts) if trim_end_s > 0.0 else -1

        var base_dts: Int64 = 0
        var have_base = False
        for si in range(len(demux.tracks[ti].samples)):
            var s = demux.tracks[ti].samples[si]
            if start_ticks >= 0 and s.dts < start_ticks:
                continue
            if end_ticks >= 0 and s.dts >= end_ticks:
                break
            if not have_base:
                base_dts = s.dts
                have_base = True
            var shifted = Mp4SampleRecord(
                s.file_offset,
                s.byte_size,
                s.dts - base_dts,
                s.pts - base_dts,
                s.duration,
                s.is_keyframe,
                s.group_id,
                s.object_id,
            )
            mt.samples.append(shifted)
            mt.payload_addrs.append(demux.sample_data_addr(ti, si))
            total_samples += 1
        if len(mt.samples) > 0:
            out_tracks.append(mt^)

    if len(out_tracks) == 0:
        raise Error("No samples matched the requested track/trim range")

    _write_faststart_mp4(out_path, out_tracks, demux.major_brand)
    keep(demux)
    return (len(out_tracks), total_samples)


def remux_mp4_to_ivf(in_path: String, out_path: String) raises -> Int:
    """Extracts an AV1/AV2/VP9/VP8 video track from MP4/CMAF losslessly into IVF."""
    var demux = Mp4Demuxer(in_path)
    var v_idx = -1
    for ti in range(len(demux.tracks)):
        if demux.tracks[ti].handler == "vide" and len(demux.tracks[ti].samples) > 0:
            v_idx = ti
            break
    if v_idx < 0:
        raise Error("No video track found in MP4 for IVF extraction")

    var cc = demux.tracks[v_idx].codec_fourcc
    var ivf_fourcc: String
    if cc == "av01":
        ivf_fourcc = "AV01"
    elif cc == "av02":
        ivf_fourcc = "AV02"
    elif cc == "vp09":
        ivf_fourcc = "VP90"
    elif cc == "vp08":
        ivf_fourcc = "VP80"
    else:
        raise Error("IVF container only supports AV1/AV2/VP9/VP8 codecs (found: " + cc + ")")

    var ts = Int64(demux.tracks[v_idx].timescale)
    var tb = Rational64(1, ts if ts > 0 else 30)
    var n = len(demux.tracks[v_idx].samples)
    var w = IvfWriter(
        out_path,
        ivf_fourcc,
        demux.tracks[v_idx].width,
        demux.tracks[v_idx].height,
        tb,
        n,
    )
    for si in range(n):
        var pkt = demux.read_packet(v_idx, si)
        w.write_packet(pkt)
    w.close()
    keep(demux)
    return n


def remux_ivf_to_mp4(in_path: String, out_path: String) raises -> Int:
    """Wraps an AV1/AV2/VP9 IVF elementary stream into a spec-valid Faststart MP4."""
    var reader = IvfReader(in_path)
    var cc = reader.info.fourcc
    var mp4_fourcc: String
    if cc == "AV01":
        mp4_fourcc = "av01"
    elif cc == "AV02":
        mp4_fourcc = "av02"
    elif cc == "VP90":
        mp4_fourcc = "vp09"
    else:
        raise Error("Unsupported IVF FourCC for MP4 muxing: " + cc)

    var pkts = List[BufferRef]()
    var pkt_lens = List[Int]()
    var pkt_pts = List[Int64]()
    var pkt_keys = List[Bool]()
    var av1c_bytes = List[UInt8]()

    while True:
        var opt = reader.next_packet()
        if not opt:
            break
        var pkt = opt.take()
        var is_key = pkt.is_keyframe()
        if mp4_fourcc == "av01" or mp4_fourcc == "av02":
            try:
                var sum = parse_obu_packet(pkt.data_addr(), pkt.byte_len)
                is_key = sum.is_keyframe
                if len(av1c_bytes) == 0 and sum.seq_header.valid:
                    av1c_bytes = build_av1c_payload(sum.seq_header, pkt.data_addr())
            except:
                pass
        pkt_lens.append(pkt.byte_len)
        pkt_pts.append(pkt.pts)
        pkt_keys.append(is_key)
        pkts.append(pkt.payload.copy())

    var n = len(pkts)
    if n == 0:
        raise Error("IVF file contains zero frames")

    # Construct ISO/IEC 14496-12 VisualSampleEntry (78 bytes header + optional av1C child box).
    var av1c_box = List[UInt8]()
    if mp4_fourcc == "av01":
        if len(av1c_bytes) == 0:
            av1c_bytes = List[UInt8](length=4, fill=0)
            av1c_bytes[0] = 0x81
            av1c_bytes[1] = 0x08
            av1c_bytes[2] = 0x0C
            av1c_bytes[3] = 0x00
        av1c_box = _wrap_box("av1C", av1c_bytes)

    var entry_sz = 86 + len(av1c_box)
    var stsd = BitWriter(entry_sz)
    stsd.write_u32_be(UInt32(entry_sz))
    stsd.write_ascii(mp4_fourcc)
    for _ in range(6):
        stsd.write_u8(0)
    stsd.write_u16_le(0x0100)  # data_reference_index = 1 (big-endian 0x0001)
    for _ in range(16):
        stsd.write_u8(0)  # pre_defined + reserved
    stsd.write_u8(UInt8((reader.info.width >> 8) & 0xFF))
    stsd.write_u8(UInt8(reader.info.width & 0xFF))
    stsd.write_u8(UInt8((reader.info.height >> 8) & 0xFF))
    stsd.write_u8(UInt8(reader.info.height & 0xFF))
    stsd.write_u32_be(0x00480000)  # horizresolution 72 dpi
    stsd.write_u32_be(0x00480000)  # vertresolution 72 dpi
    stsd.write_u32_be(0)  # reserved
    stsd.write_u8(0)
    stsd.write_u8(1)  # frame_count = 1
    for _ in range(32):
        stsd.write_u8(0)  # compressorname
    stsd.write_u8(0)
    stsd.write_u8(24)  # depth = 24
    stsd.write_u8(0xFF)
    stsd.write_u8(0xFF)  # pre_defined = -1
    if len(av1c_box) > 0:
        _append_bytes(stsd, av1c_box)

    var ts = UInt32(reader.info.timebase.den if reader.info.timebase.den > 0 else 30)
    var step = Int32(reader.info.timebase.num if reader.info.timebase.num > 0 else 1)
    var mt = _MuxTrackData(
        1, "vide", mp4_fourcc, ts, reader.info.width, reader.info.height, stsd^.into_bytes()
    )
    for i in range(n):
        var dur = (
            Int32(pkt_pts[i + 1] - pkt_pts[i])
            if (i + 1 < n and pkt_pts[i + 1] > pkt_pts[i])
            else step
        )
        var dts = Int64(i) * Int64(step)
        mt.samples.append(
            Mp4SampleRecord(0, Int32(pkt_lens[i]), dts, dts, dur, pkt_keys[i], 0, 0)
        )
        mt.payload_addrs.append(pkts[i].data_addr())

    var tracks = List[_MuxTrackData]()
    tracks.append(mt^)
    _write_faststart_mp4(out_path, tracks, "isom")
    keep(pkts)
    return n


def build_visual_stsd_entry(
    fourcc: String,
    width: Int,
    height: Int,
    config_box_kind: String,
    ref config_payload: List[UInt8],
) -> List[UInt8]:
    """Builds an ISO/IEC 14496-12 VisualSampleEntry (`av01`+`av1C` or `avc1`+`avcC`)."""
    var cfg_box = List[UInt8]()
    if config_box_kind.byte_length() == 4 and len(config_payload) > 0:
        cfg_box = _wrap_box(config_box_kind, config_payload)
    var entry_sz = 86 + len(cfg_box)
    var stsd = BitWriter(entry_sz)
    stsd.write_u32_be(UInt32(entry_sz))
    stsd.write_ascii(fourcc)
    for _ in range(6):
        stsd.write_u8(0)
    stsd.write_u8(0)
    stsd.write_u8(1)  # data_reference_index = 1
    for _ in range(16):
        stsd.write_u8(0)
    stsd.write_u8(UInt8((width >> 8) & 0xFF))
    stsd.write_u8(UInt8(width & 0xFF))
    stsd.write_u8(UInt8((height >> 8) & 0xFF))
    stsd.write_u8(UInt8(height & 0xFF))
    stsd.write_u32_be(0x00480000)  # 72 dpi
    stsd.write_u32_be(0x00480000)
    stsd.write_u32_be(0)
    stsd.write_u8(0)
    stsd.write_u8(1)  # frame_count = 1
    for _ in range(32):
        stsd.write_u8(0)
    stsd.write_u8(0)
    stsd.write_u8(24)  # depth = 24
    stsd.write_u8(0xFF)
    stsd.write_u8(0xFF)
    if len(cfg_box) > 0:
        _append_bytes(stsd, cfg_box)
    return stsd^.into_bytes()


def build_audio_stsd_entry(
    fourcc: String,
    sample_rate: Int,
    channels: Int,
    config_box_kind: String,
    ref config_payload: List[UInt8],
) -> List[UInt8]:
    """Builds an ISO/IEC 14496-12 AudioSampleEntry (e.g., `Opus` + `dOps`)."""
    var cfg_box = List[UInt8]()
    if config_box_kind.byte_length() == 4 and len(config_payload) > 0:
        cfg_box = _wrap_box(config_box_kind, config_payload)
    var entry_sz = 36 + len(cfg_box)
    var stsd = BitWriter(entry_sz)
    stsd.write_u32_be(UInt32(entry_sz))
    stsd.write_ascii(fourcc)
    for _ in range(6):
        stsd.write_u8(0)
    stsd.write_u8(0)
    stsd.write_u8(1)  # data_reference_index = 1
    stsd.write_u32_be(0)
    stsd.write_u32_be(0)
    stsd.write_u8(UInt8((channels >> 8) & 0xFF))
    stsd.write_u8(UInt8(channels & 0xFF))
    stsd.write_u8(0)
    stsd.write_u8(16)  # sampleSize = 16
    stsd.write_u32_be(0)  # pre_defined + reserved
    stsd.write_u32_be(UInt32(sample_rate) << 16)  # 16.16 fixed-point sample rate
    if len(cfg_box) > 0:
        _append_bytes(stsd, cfg_box)
    return stsd^.into_bytes()


struct Mp4EncodedTrack(Copyable, Movable):
    """Owned encoded track (packets + sample timing + stsd) ready for Faststart MP4 muxing."""

    var handler: String
    var codec_fourcc: String
    var timescale: UInt32
    var width: Int
    var height: Int
    var stsd_entry: List[UInt8]
    var samples: List[Mp4SampleRecord]
    var payloads: List[BufferRef]
    var payload_offsets: List[Int]

    def __init__(
        out self,
        handler: String,
        codec_fourcc: String,
        timescale: UInt32,
        width: Int,
        height: Int,
        var stsd_entry: List[UInt8],
    ):
        self.handler = handler
        self.codec_fourcc = codec_fourcc
        self.timescale = timescale
        self.width = width
        self.height = height
        self.stsd_entry = stsd_entry^
        self.samples = List[Mp4SampleRecord]()
        self.payloads = List[BufferRef]()
        self.payload_offsets = List[Int]()

    def append_sample(
        mut self,
        var payload: BufferRef,
        byte_len: Int,
        dts: Int64,
        pts: Int64,
        duration: Int32,
        is_keyframe: Bool,
        byte_offset: Int = 0,
    ):
        self.samples.append(
            Mp4SampleRecord(0, Int32(byte_len), dts, pts, duration, is_keyframe, 0, 0)
        )
        self.payloads.append(payload^)
        self.payload_offsets.append(byte_offset)


def write_encoded_faststart_mp4(
    out_path: String,
    ref encoded_tracks: List[Mp4EncodedTrack],
    major_brand: String = "isom",
) raises -> Int:
    """Writes one or more newly encoded or copied tracks into a single-pass Faststart MP4."""
    if len(encoded_tracks) == 0:
        raise Error("Cannot write MP4 with zero tracks")
    var mux_tracks = List[_MuxTrackData]()
    var total_samples = 0
    for ti in range(len(encoded_tracks)):
        var mt = _MuxTrackData(
            UInt32(ti + 1),
            encoded_tracks[ti].handler,
            encoded_tracks[ti].codec_fourcc,
            encoded_tracks[ti].timescale,
            encoded_tracks[ti].width,
            encoded_tracks[ti].height,
            encoded_tracks[ti].stsd_entry.copy(),
        )
        var ns = len(encoded_tracks[ti].samples)
        for si in range(ns):
            mt.samples.append(encoded_tracks[ti].samples[si])
            mt.payload_addrs.append(
                encoded_tracks[ti].payloads[si].data_addr()
                + encoded_tracks[ti].payload_offsets[si]
            )
            total_samples += 1
        mux_tracks.append(mt^)
    _write_faststart_mp4(out_path, mux_tracks, major_brand)
    keep(encoded_tracks)
    return total_samples
