"""Audio transcoding routes: WAV <-> FLAC (libFLAC), WAV/FLAC <-> Opus MP4 (libopus)."""

from std.benchmark import keep
from phx_codec import (
    OpusDecoder,
    OpusEncoder,
    decode_flac_file,
    encode_flac_file,
)
from phx_core import (
    AudioFormat,
    AudioFrame,
    DOMAIN_HOST_LINEAR,
    Packet,
    SAMPLE_F32_INTERLEAVED,
    copy_bytes,
    pal_time_ns,
)
from phx_io import (
    Mp4Demuxer,
    Mp4EncodedTrack,
    WavReader,
    build_audio_stsd_entry,
    write_encoded_faststart_mp4,
    write_wav_file,
)


def _load_audio_input(in_path: String, in_kind: String) raises -> AudioFrame:
    if in_kind == "wav":
        var rd = WavReader(in_path)
        var fr = rd.read_all_f32_interleaved()
        keep(rd)
        return fr^
    if in_kind == "flac":
        return decode_flac_file(in_path)
    if in_kind == "mp4":
        var demux = Mp4Demuxer(in_path)
        var a_idx = demux.find_audio_track()
        if a_idx < 0:
            raise Error("Input MP4 contains no audio track: " + in_path)
        var cc = demux.tracks[a_idx].codec_fourcc
        if cc != "Opus":
            raise Error("Unsupported MP4 audio codec for software decode: '" + cc + "' (supported: Opus)")
        var sr = demux.tracks[a_idx].audio_sample_rate
        if sr != 48000 and sr != 24000 and sr != 16000 and sr != 12000 and sr != 8000:
            sr = Int(demux.tracks[a_idx].timescale)
        if sr != 48000 and sr != 24000 and sr != 16000 and sr != 12000 and sr != 8000:
            sr = 48000
        var ch = demux.tracks[a_idx].audio_channels if demux.tracks[a_idx].audio_channels > 0 else 2
        var dec = OpusDecoder(sr, ch)
        var ns = len(demux.tracks[a_idx].samples)
        var pcm_all = List[Float32](capacity=ns * (sr // 50) * ch)
        for si in range(ns):
            var pkt = demux.read_packet(a_idx, si)
            var af = dec.decode_packet(pkt.data_addr(), pkt.byte_len, pkt.pts)
            keep(pkt)
            var fp = af.f32_ptr()
            for k in range(af.num_samples * ch):
                pcm_all.append(fp[unsafe_offset=k])
            keep(af)
        keep(demux)
        var total = len(pcm_all) // ch
        var fmt = AudioFormat(sr, ch, SAMPLE_F32_INTERLEAVED, DOMAIN_HOST_LINEAR)
        var out_af = AudioFrame(fmt, total if total > 0 else 1)
        if total > 0:
            copy_bytes(out_af.storage.data_addr(), Int(pcm_all.unsafe_ptr()), total * ch * 4)
        keep(pcm_all)
        return out_af^
    raise Error("Unsupported audio input format: " + in_kind)


def transcode_audio_route(
    in_path: String,
    in_kind: String,
    out_path: String,
    abitrate_bps: Int,
) raises:
    """Transcodes between WAV, native FLAC (libFLAC), and Opus Faststart MP4 (libopus)."""
    var t0 = pal_time_ns()
    var frame = _load_audio_input(in_path, in_kind)
    var sr = frame.format.sample_rate
    var ch = frame.format.channels

    if out_path.endswith(".flac"):
        encode_flac_file(out_path, frame, bits_per_sample=24, compression_level=5)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE transcode | " + in_kind + "->flac(24-bit lossless) samples="
            + String(frame.num_samples) + " sr=" + String(sr) + " ch=" + String(ch)
            + " time_ms=" + String(dt_ms)
        )
        return

    if out_path.endswith(".wav"):
        write_wav_file(
            out_path, sr, ch, SAMPLE_F32_INTERLEAVED,
            frame.storage.data_addr(), frame.num_samples * ch * 4,
        )
        keep(frame)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE transcode | " + in_kind + "->wav samples="
            + String(frame.num_samples) + " sr=" + String(sr) + " ch=" + String(ch)
            + " time_ms=" + String(dt_ms)
        )
        return

    if out_path.endswith(".mp4"):
        if sr != 48000 and sr != 24000 and sr != 16000 and sr != 12000 and sr != 8000:
            raise Error("Opus encoder requires 48000/24000/16000/12000/8000 Hz input, got " + String(sr))
        var enc = OpusEncoder(sr, ch, abitrate_bps)
        var dops = enc.dops_payload()
        var stsd = build_audio_stsd_entry("Opus", sr, ch, "dOps", dops)
        var trk = Mp4EncodedTrack("soun", "Opus", UInt32(sr), 0, 0, stsd^)
        var frame_sz = sr // 50
        var pos = 0
        var pad_buf = List[Float32](length=frame_sz * ch, fill=0.0)
        var src_p = frame.f32_ptr()
        while pos < frame.num_samples:
            var rem = frame.num_samples - pos
            var pkt: Packet
            if rem >= frame_sz:
                pkt = enc.encode_frame_f32(
                    frame.storage.data_addr() + pos * ch * 4, frame_sz, Int64(pos)
                )
            else:
                for k in range(frame_sz * ch):
                    pad_buf[k] = src_p[unsafe_offset=pos * ch + k] if k < rem * ch else Float32(0.0)
                pkt = enc.encode_frame_f32(Int(pad_buf.unsafe_ptr()), frame_sz, Int64(pos))
                keep(pad_buf)
            trk.append_sample(
                pkt.payload.copy(), pkt.byte_len, Int64(pos), Int64(pos), Int32(frame_sz), True
            )
            pos += frame_sz
        keep(frame)
        var tracks = List[Mp4EncodedTrack]()
        tracks.append(trk^)
        var npkts = write_encoded_faststart_mp4(out_path, tracks)
        var dt_ms = Float64(pal_time_ns() - t0) / 1e6
        print(
            "DONE transcode | " + in_kind + "->mp4(Opus faststart) packets="
            + String(npkts) + " sr=" + String(sr) + " ch=" + String(ch)
            + " time_ms=" + String(dt_ms)
        )
        return

    raise Error("Unsupported audio transcode output: " + out_path)
