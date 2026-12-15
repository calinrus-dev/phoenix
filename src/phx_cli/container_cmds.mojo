"""CLI container commands: lossless `phoenix remux` and deep `phoenix validate`."""

from std.benchmark import keep
from phx_codec import decode_flac_file
from phx_core import MappedFile, pal_peak_rss_kb, pal_time_ns
from phx_io import (
    IvfReader,
    MkvDemuxer,
    MkvMuxTrack,
    Mp4Demuxer,
    Mp4EncodedTrack,
    Y4mReader,
    build_audio_stsd_entry,
    build_visual_stsd_entry,
    parse_obu_packet,
    parse_wav_header,
    rd_fourcc,
    remux_ivf_to_mp4,
    remux_mp4_to_ivf,
    remux_mp4_to_mp4,
    write_encoded_faststart_mp4,
    write_mkv_file,
)


def _starts_with(ptr: Pointer[UInt8, ImmutAnyOrigin], size: Int, lit: String) -> Bool:
    var b = lit.as_bytes()
    if size < len(b):
        return False
    for i in range(len(b)):
        if ptr[unsafe_offset=i] != b[i]:
            return False
    return True


def _detect_magic(ptr: Pointer[UInt8, ImmutAnyOrigin], size: Int) -> String:
    if _starts_with(ptr, size, "YUV4MPEG2 "):
        return "y4m"
    if size >= 4 and ptr[unsafe_offset=0] == 0x1A and ptr[unsafe_offset=1] == 0x45 and ptr[unsafe_offset=2] == 0xDF and ptr[unsafe_offset=3] == 0xA3:
        return "mkv"
    if _starts_with(ptr, size, "fLaC"):
        return "flac"
    if size >= 12 and rd_fourcc(ptr, 0) == "RIFF" and rd_fourcc(ptr, 8) == "WAVE":
        return "wav"
    if size >= 32 and rd_fourcc(ptr, 0) == "DKIF":
        return "ivf"
    if size >= 12:
        var b4 = rd_fourcc(ptr, 4)
        if b4 == "ftyp" or b4 == "moov" or b4 == "mdat" or b4 == "free" or b4 == "wide":
            return "mp4"
    return "unknown"


def _find_child_box_payload(ref stsd: List[UInt8], fourcc: String) -> List[UInt8]:
    var n = len(stsd)
    var fb = fourcc.as_bytes()
    var i = 0
    while i + 8 <= n:
        if (
            stsd[i + 4] == fb[0]
            and stsd[i + 5] == fb[1]
            and stsd[i + 6] == fb[2]
            and stsd[i + 7] == fb[3]
        ):
            var sz = (
                (Int(stsd[i]) << 24)
                | (Int(stsd[i + 1]) << 16)
                | (Int(stsd[i + 2]) << 8)
                | Int(stsd[i + 3])
            )
            if sz > 8 and i + sz <= n:
                var out = List[UInt8](capacity=sz - 8)
                for k in range(sz - 8):
                    out.append(stsd[i + 8 + k])
                keep(fb)
                return out^
        i += 1
    keep(fb)
    return List[UInt8]()


def _dops_to_opus_head(ref dops: List[UInt8], sr: Int, ch: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=19)
    var sig = String("OpusHead").as_bytes()
    for i in range(8):
        out.append(sig[i])
    keep(sig)
    out.append(1)  # version
    var channels = Int(dops[1]) if len(dops) >= 11 else ch
    var pre_skip = ((Int(dops[2]) << 8) | Int(dops[3])) if len(dops) >= 11 else 312
    var rate = sr if sr > 0 else 48000
    out.append(UInt8(channels & 0xFF))
    out.append(UInt8(pre_skip & 0xFF))
    out.append(UInt8((pre_skip >> 8) & 0xFF))
    out.append(UInt8(rate & 0xFF))
    out.append(UInt8((rate >> 8) & 0xFF))
    out.append(UInt8((rate >> 16) & 0xFF))
    out.append(UInt8((rate >> 24) & 0xFF))
    out.append(0)
    out.append(0)
    out.append(0)
    return out^


def _opus_head_to_dops(ref oh: List[UInt8], sr: Int, ch: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=11)
    out.append(0)  # version 0
    var channels = Int(oh[9]) if len(oh) >= 19 else ch
    var pre_skip = (Int(oh[10]) | (Int(oh[11]) << 8)) if len(oh) >= 19 else 312
    var rate = sr if sr > 0 else 48000
    out.append(UInt8(channels & 0xFF))
    out.append(UInt8((pre_skip >> 8) & 0xFF))
    out.append(UInt8(pre_skip & 0xFF))
    out.append(UInt8((rate >> 24) & 0xFF))
    out.append(UInt8((rate >> 16) & 0xFF))
    out.append(UInt8((rate >> 8) & 0xFF))
    out.append(UInt8(rate & 0xFF))
    out.append(0)
    out.append(0)
    out.append(0)
    return out^


def _remux_mp4_to_mkv(in_path: String, out_path: String, is_webm: Bool) raises -> Tuple[Int, Int]:
    var dm = Mp4Demuxer(in_path)
    var tracks = List[MkvMuxTrack]()
    var tnum = 1
    for ti in range(len(dm.tracks)):
        var cc = dm.tracks[ti].codec_fourcc
        var cid: String
        var cp: List[UInt8]
        var ttype = 1 if dm.tracks[ti].handler == "vide" else (2 if dm.tracks[ti].handler == "soun" else 0)
        if ttype == 0 or len(dm.tracks[ti].samples) == 0:
            continue
        if cc == "av01":
            cid = "V_AV1"
            cp = _find_child_box_payload(dm.tracks[ti].stsd_entry_bytes, "av1C")
        elif cc == "avc1" or cc == "avc3":
            cid = "V_MPEG4/ISO/AVC"
            cp = _find_child_box_payload(dm.tracks[ti].stsd_entry_bytes, "avcC")
        elif cc == "hvc1" or cc == "hev1":
            cid = "V_MPEGH/ISO/HEVC"
            cp = _find_child_box_payload(dm.tracks[ti].stsd_entry_bytes, "hvcC")
        elif cc == "Opus":
            cid = "A_OPUS"
            var dops = _find_child_box_payload(dm.tracks[ti].stsd_entry_bytes, "dOps")
            cp = _dops_to_opus_head(dops, dm.tracks[ti].audio_sample_rate, dm.tracks[ti].audio_channels)
        else:
            continue
        var mt = MkvMuxTrack(
            tnum, ttype, cid, cp^,
            dm.tracks[ti].width, dm.tracks[ti].height,
            dm.tracks[ti].audio_sample_rate if dm.tracks[ti].audio_sample_rate > 0 else Int(dm.tracks[ti].timescale),
            dm.tracks[ti].audio_channels if dm.tracks[ti].audio_channels > 0 else 2,
        )
        var ts = Int64(dm.tracks[ti].timescale if dm.tracks[ti].timescale > 0 else 1000)
        for si in range(len(dm.tracks[ti].samples)):
            var srec = dm.tracks[ti].samples[si]
            var pkt = dm.read_packet(ti, si)
            var pts_ms = (srec.pts * 1000) // ts
            mt.append_frame(pkt.payload.copy(), pkt.byte_len, pts_ms, srec.is_keyframe)
        tracks.append(mt^)
        tnum += 1
    keep(dm)
    var written = write_mkv_file(out_path, tracks, is_webm=is_webm)
    return (len(tracks), written)


def _remux_mkv_to_mp4(in_path: String, out_path: String) raises -> Tuple[Int, Int]:
    var dm = MkvDemuxer(in_path)
    var out_tracks = List[Mp4EncodedTrack]()
    for ti in range(len(dm.tracks)):
        var cid = dm.tracks[ti].codec_id
        var ns = len(dm.tracks[ti].samples)
        if ns == 0:
            continue
        var handler: String
        var fourcc: String
        var stsd: List[UInt8]
        var ts: UInt32 = 1000
        if cid == "V_AV1":
            handler = "vide"
            fourcc = "av01"
            stsd = build_visual_stsd_entry("av01", dm.tracks[ti].width, dm.tracks[ti].height, "av1C", dm.tracks[ti].codec_private)
        elif cid == "V_MPEG4/ISO/AVC":
            handler = "vide"
            fourcc = "avc1"
            stsd = build_visual_stsd_entry("avc1", dm.tracks[ti].width, dm.tracks[ti].height, "avcC", dm.tracks[ti].codec_private)
        elif cid == "V_MPEGH/ISO/HEVC":
            handler = "vide"
            fourcc = "hvc1"
            stsd = build_visual_stsd_entry("hvc1", dm.tracks[ti].width, dm.tracks[ti].height, "hvcC", dm.tracks[ti].codec_private)
        elif cid == "A_OPUS":
            handler = "soun"
            fourcc = "Opus"
            var sr = dm.tracks[ti].sample_rate if dm.tracks[ti].sample_rate > 0 else 48000
            var ch = dm.tracks[ti].channels if dm.tracks[ti].channels > 0 else 2
            var dops = _opus_head_to_dops(dm.tracks[ti].codec_private, sr, ch)
            stsd = build_audio_stsd_entry("Opus", sr, ch, "dOps", dops)
        else:
            continue
        var trk = Mp4EncodedTrack(handler, fourcc, ts, dm.tracks[ti].width, dm.tracks[ti].height, stsd^)
        # Infer monotonic frame duration for B-frame-safe DTS + ctts (pts - dts) preservation.
        var min_pts = dm.tracks[ti].samples[0].pts_ms
        var max_pts = min_pts
        var is_mono = True
        for si in range(ns):
            var p = dm.tracks[ti].samples[si].pts_ms
            if p < min_pts: min_pts = p
            if p > max_pts: max_pts = p
            if si > 0 and p <= dm.tracks[ti].samples[si - 1].pts_ms:
                is_mono = False
        var def_step = Int64(dm.tracks[ti].default_duration_ns // 1_000_000)
        if def_step <= 0:
            def_step = (max_pts - min_pts) // Int64(ns - 1) if (ns > 1 and max_pts > min_pts) else 33
        if def_step <= 0:
            def_step = 33
        for si in range(ns):
            var s = dm.tracks[ti].samples[si]
            var dts: Int64
            var dur: Int32
            if is_mono:
                dts = s.pts_ms
                dur = Int32(dm.tracks[ti].samples[si + 1].pts_ms - s.pts_ms) if (si + 1 < ns and dm.tracks[ti].samples[si + 1].pts_ms > s.pts_ms) else Int32(def_step)
            else:
                dts = min_pts + Int64(si) * def_step
                dur = Int32(def_step)
            var pkt = dm.read_packet(ti, si)
            trk.append_sample(pkt.payload.copy(), pkt.byte_len, dts, s.pts_ms, dur, s.is_keyframe)
        out_tracks.append(trk^)
    keep(dm)
    var written = write_encoded_faststart_mp4(out_path, out_tracks)
    return (len(out_tracks), written)


def cmd_probe_extra(path: String, kind: String, as_json: Bool, file_size: Int) raises:
    """Probes Matroska/WebM (.mkv/.webm) and native FLAC (.flac) files."""
    if kind == "mkv":
        var dm = MkvDemuxer(path)
        var dur = dm.duration_seconds()
        if as_json:
            var out = (
                '{"container":"' + dm.doc_type
                + '","duration_s":' + String(dur)
                + ',"bytes":' + String(file_size)
                + ',"tracks":['
            )
            for i in range(len(dm.tracks)):
                if i > 0:
                    out += ","
                out += (
                    '{"id":' + String(dm.tracks[i].track_number)
                    + ',"codec":"' + dm.tracks[i].codec_id
                    + '","fourcc":"' + dm.tracks[i].fourcc()
                    + '","width":' + String(dm.tracks[i].width)
                    + ',"height":' + String(dm.tracks[i].height)
                    + ',"samples":' + String(len(dm.tracks[i].samples))
                    + "}"
                )
            out += "]}"
            print(out)
        else:
            print("Container:   " + dm.doc_type + " (EBML)")
            print("Duration:    " + String(dur) + " s")
            print("File Size:   " + String(file_size) + " bytes")
            for i in range(len(dm.tracks)):
                print(
                    "  Track #" + String(dm.tracks[i].track_number)
                    + " codec=" + dm.tracks[i].codec_id
                    + " (" + dm.tracks[i].fourcc() + ")"
                    + " " + String(dm.tracks[i].width) + "x" + String(dm.tracks[i].height)
                    + " samples=" + String(len(dm.tracks[i].samples))
                )
        keep(dm)
        return
    if kind == "flac":
        var af = decode_flac_file(path)
        var dur = Float64(af.num_samples) / Float64(af.format.sample_rate)
        if as_json:
            print(
                '{"container":"flac","sample_rate":' + String(af.format.sample_rate)
                + ',"channels":' + String(af.format.channels)
                + ',"samples":' + String(af.num_samples)
                + ',"duration_s":' + String(dur)
                + ',"bytes":' + String(file_size) + "}"
            )
        else:
            print("Container:   Native FLAC (.flac)")
            print("Audio:       lossless, " + String(af.format.sample_rate) + " Hz, " + String(af.format.channels) + " ch")
            print("Duration:    " + String(dur) + " s (" + String(af.num_samples) + " samples)")
            print("File Size:   " + String(file_size) + " bytes")
        return
    raise Error("Unrecognized media container format: " + path)


def _parse_trim_range(spec: String) raises -> Tuple[Float64, Float64]:
    var parts = spec.split("..")
    if len(parts) != 2:
        raise Error("Invalid --trim range '" + spec + "' (expected START..END in seconds, e.g. 0.5..2.0)")
    var s0 = String(parts[0].strip())
    var s1 = String(parts[1].strip())
    var start_s: Float64 = Float64(s0) if s0.byte_length() > 0 else -1.0
    var end_s: Float64 = Float64(s1) if s1.byte_length() > 0 else -1.0
    if start_s >= 0.0 and end_s >= 0.0 and end_s <= start_s:
        raise Error("--trim end time must be greater than start time")
    return (start_s, end_s)


def cmd_remux(
    in_path: String,
    out_path: String,
    select_track_id: Int,
    trim_spec: String,
) raises:
    if out_path.byte_length() == 0:
        raise Error("phoenix remux requires -o <output>")

    var f = MappedFile(in_path)
    var in_kind = _detect_magic(f.ptr(), f.size)
    keep(f)

    var out_lower = out_path.lower()
    var out_is_ivf = out_lower.endswith(".ivf")
    var out_is_mkv = out_lower.endswith(".mkv")
    var out_is_webm = out_lower.endswith(".webm")
    var out_is_mp4 = (
        out_lower.endswith(".mp4")
        or out_lower.endswith(".m4v")
        or out_lower.endswith(".mov")
        or out_lower.endswith(".m4a")
    )

    var trim_start: Float64 = -1.0
    var trim_end: Float64 = -1.0
    if trim_spec.byte_length() > 0:
        var tr = _parse_trim_range(trim_spec)
        trim_start = tr[0]
        trim_end = tr[1]

    var t0 = pal_time_ns()
    if in_kind == "mp4" and out_is_mp4:
        var res = remux_mp4_to_mp4(in_path, out_path, select_track_id, trim_start, trim_end)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE remux | mp4->mp4(faststart) tracks="
            + String(res[0])
            + " samples="
            + String(res[1])
            + " time_ms="
            + String(dt_ms)
            + " peak_rss_kb="
            + String(pal_peak_rss_kb())
        )
        return

    if in_kind == "mp4" and out_is_ivf:
        var n = remux_mp4_to_ivf(in_path, out_path)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE remux | mp4->ivf frames="
            + String(n)
            + " time_ms="
            + String(dt_ms)
            + " peak_rss_kb="
            + String(pal_peak_rss_kb())
        )
        return

    if in_kind == "ivf" and out_is_mp4:
        var n = remux_ivf_to_mp4(in_path, out_path)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE remux | ivf->mp4(faststart) frames="
            + String(n)
            + " time_ms="
            + String(dt_ms)
            + " peak_rss_kb="
            + String(pal_peak_rss_kb())
        )
        return

    if in_kind == "mp4" and (out_is_mkv or out_is_webm):
        var res = _remux_mp4_to_mkv(in_path, out_path, out_is_webm)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE remux | mp4->" + ("webm" if out_is_webm else "mkv")
            + " tracks=" + String(res[0])
            + " samples=" + String(res[1])
            + " time_ms=" + String(dt_ms)
            + " peak_rss_kb=" + String(pal_peak_rss_kb())
        )
        return

    if in_kind == "mkv" and out_is_mp4:
        var res = _remux_mkv_to_mp4(in_path, out_path)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE remux | mkv->mp4(faststart) tracks=" + String(res[0])
            + " samples=" + String(res[1])
            + " time_ms=" + String(dt_ms)
            + " peak_rss_kb=" + String(pal_peak_rss_kb())
        )
        return

    raise Error(
        "Unsupported remux route: input='"
        + in_kind
        + "' -> output='"
        + out_path
        + "' (supported: mp4->mp4, mp4->ivf, ivf->mp4, mp4<->mkv/webm)"
    )


def cmd_validate(path: String) raises:
    """Performs deep container, sample-table, and bitstream integrity verification."""
    var t0 = pal_time_ns()
    var f = MappedFile(path)
    var kind = _detect_magic(f.ptr(), f.size)
    var file_size = f.size

    if kind == "mp4":
        keep(f)
        var demux = Mp4Demuxer(path)
        var total_samples = 0
        var total_keys = 0
        var total_obu_units = 0
        var av1_seq_seen = False

        for ti in range(len(demux.tracks)):
            var n = len(demux.tracks[ti].samples)
            total_samples += n
            var prev_dts: Int64 = -9223372036854775807
            var is_av = (
                demux.tracks[ti].codec_fourcc == "av01"
                or demux.tracks[ti].codec_fourcc == "av02"
            )
            for si in range(n):
                var s = demux.tracks[ti].samples[si]
                if s.dts < prev_dts:
                    raise Error("Non-monotonic DTS detected in track #" + String(demux.tracks[ti].track_id))
                prev_dts = s.dts
                if s.is_keyframe:
                    total_keys += 1
                if is_av and s.byte_size > 0:
                    var sum = parse_obu_packet(demux.sample_data_addr(ti, si), Int(s.byte_size))
                    keep(demux)
                    total_obu_units += len(sum.units)
                    if sum.seq_header.valid:
                        av1_seq_seen = True

        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        var extra = ""
        if total_obu_units > 0:
            extra = " obu_units=" + String(total_obu_units) + " av_seq_hdr=" + ("yes" if av1_seq_seen else "no")
        print(
            "VALID mp4 | brand="
            + demux.major_brand
            + " fragmented="
            + ("yes" if demux.is_fragmented else "no")
            + " boxes="
            + String(demux.box_count)
            + " tracks="
            + String(len(demux.tracks))
            + " samples="
            + String(total_samples)
            + " keyframes="
            + String(total_keys)
            + extra
            + " bytes="
            + String(file_size)
            + " time_ms="
            + String(dt_ms)
        )
        return

    if kind == "ivf":
        keep(f)
        var rd = IvfReader(path)
        var frames = 0
        var keys = 0
        var obus = 0
        var is_av = rd.info.fourcc == "AV01" or rd.info.fourcc == "AV02"
        while True:
            var opt = rd.next_packet()
            if not opt:
                break
            var pkt = opt.take()
            frames += 1
            if is_av and pkt.byte_len > 0:
                var sum = parse_obu_packet(pkt.data_addr(), pkt.byte_len)
                keep(pkt)
                obus += len(sum.units)
                if sum.is_keyframe:
                    keys += 1
            elif pkt.is_keyframe():
                keys += 1
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "VALID ivf | codec="
            + rd.info.fourcc
            + " "
            + String(rd.info.width)
            + "x"
            + String(rd.info.height)
            + " frames="
            + String(frames)
            + " keyframes="
            + String(keys)
            + " obu_units="
            + String(obus)
            + " time_ms="
            + String(dt_ms)
        )
        return

    if kind == "y4m":
        keep(f)
        var rd = Y4mReader(path)
        var count = 0
        while True:
            var opt = rd.next_frame_view()
            if not opt:
                break
            count += 1
        if count == 0:
            raise Error("Y4M file contains zero complete frames")
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "VALID y4m | "
            + String(rd.info.width)
            + "x"
            + String(rd.info.height)
            + " frames="
            + String(count)
            + " bytes="
            + String(file_size)
            + " time_ms="
            + String(dt_ms)
        )
        return

    if kind == "wav":
        var info = parse_wav_header(f.data_addr, f.size)
        keep(f)
        if info.num_frames <= 0:
            raise Error("WAV file contains zero audio frames")
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "VALID wav | "
            + String(info.sample_rate)
            + "Hz "
            + String(info.channels)
            + "ch frames="
            + String(info.num_frames)
            + " bytes="
            + String(file_size)
            + " time_ms="
            + String(dt_ms)
        )
        return

    if kind == "mkv":
        keep(f)
        var dm = MkvDemuxer(path)
        var total_samples = 0
        var total_keys = 0
        for ti in range(len(dm.tracks)):
            var n = len(dm.tracks[ti].samples)
            total_samples += n
            for si in range(n):
                if dm.tracks[ti].samples[si].is_keyframe:
                    total_keys += 1
        if len(dm.tracks) == 0 or total_samples == 0:
            raise Error("Matroska/WebM file contains zero valid tracks or samples")
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "VALID " + dm.doc_type
            + " | tracks=" + String(len(dm.tracks))
            + " samples=" + String(total_samples)
            + " keyframes=" + String(total_keys)
            + " bytes=" + String(file_size)
            + " time_ms=" + String(dt_ms)
        )
        keep(dm)
        return

    if kind == "flac":
        keep(f)
        var af = decode_flac_file(path)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "VALID flac | " + String(af.format.sample_rate) + "Hz "
            + String(af.format.channels) + "ch samples=" + String(af.num_samples)
            + " bytes=" + String(file_size)
            + " time_ms=" + String(dt_ms)
        )
        return

    keep(f)
    raise Error("Unrecognized or corrupt media file: " + path)
