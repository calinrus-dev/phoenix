"""CLI container commands: lossless `phoenix remux` and deep `phoenix validate`."""

from std.benchmark import keep
from phx_core import MappedFile, pal_peak_rss_kb, pal_time_ns
from phx_io import (
    IvfReader,
    Mp4Demuxer,
    Y4mReader,
    parse_obu_packet,
    parse_wav_header,
    rd_fourcc,
    remux_ivf_to_mp4,
    remux_mp4_to_ivf,
    remux_mp4_to_mp4,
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
    if size >= 12 and rd_fourcc(ptr, 0) == "RIFF" and rd_fourcc(ptr, 8) == "WAVE":
        return "wav"
    if size >= 32 and rd_fourcc(ptr, 0) == "DKIF":
        return "ivf"
    if size >= 12:
        var b4 = rd_fourcc(ptr, 4)
        if b4 == "ftyp" or b4 == "moov" or b4 == "mdat" or b4 == "free" or b4 == "wide":
            return "mp4"
    return "unknown"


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

    raise Error(
        "Unsupported remux route: input='"
        + in_kind
        + "' -> output='"
        + out_path
        + "' (supported: mp4->mp4, mp4->ivf, ivf->mp4)"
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

    keep(f)
    raise Error("Unrecognized or corrupt media file: " + path)
