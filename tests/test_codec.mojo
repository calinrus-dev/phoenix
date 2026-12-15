"""Standalone unit tests for `phx_codec`: AV1 (SVT-AV1 + dav1d), H.264 (OpenH264 + AVCC), Opus."""

from std.benchmark import keep
from std.math import log10, sin
from phx_codec import (
    Av1Decoder,
    Av1Encoder,
    H264Decoder,
    H264Encoder,
    NvDecoder,
    NvEncoder,
    OpusDecoder,
    OpusEncoder,
    annexb_to_avcc,
    avcc_sample_to_annexb,
    build_avcc_payload,
    codec_caps_summary,
    decode_flac_file,
    encode_flac_file,
    has_dav1d,
    has_flac,
    has_nvdec,
    has_nvenc,
    has_openh264,
    has_opus,
    has_svtav1,
    parse_avcc_payload,
)
from phx_core import (
    AudioFormat,
    AudioFrame,
    DOMAIN_HOST_LINEAR,
    PHX_HW_CODEC_H264,
    Packet,
    SAMPLE_F32_INTERLEAVED,
    VideoFormat,
    VideoFrame,
    pal_gpu_shutdown,
)


def _make_pattern_frame(w: Int, h: Int, idx: Int) raises -> VideoFrame:
    var fmt = VideoFormat.yuv420p_bt709()
    var f = VideoFrame(fmt, w, h, pts=Int64(idx))
    var py = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=f.plane_addr(0))
    var pu = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=f.plane_addr(1))
    var pv = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=f.plane_addr(2))
    for y in range(h):
        for x in range(w):
            var luma = 32 + (((x + idx * 5) * 180) // w + (y * 60) // h) % 190
            py[unsafe_offset=y * f.p0.stride + x] = UInt8(luma)
    var cw = w // 2
    var ch = h // 2
    for y in range(ch):
        for x in range(cw):
            pu[unsafe_offset=y * f.p1.stride + x] = UInt8(96 + ((x + idx * 3) % 64))
            pv[unsafe_offset=y * f.p2.stride + x] = UInt8(96 + ((y + idx * 2) % 64))
    keep(f)
    return f^


def _luma_psnr(ref a: VideoFrame, ref b: VideoFrame) -> Float64:
    var pa = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=a.plane_addr(0))
    var pb = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=b.plane_addr(0))
    var mse: Float64 = 0.0
    var n = a.width * a.height
    for y in range(a.height):
        for x in range(a.width):
            var d = Float64(Int(pa[unsafe_offset=y * a.p0.stride + x]) - Int(pb[unsafe_offset=y * b.p0.stride + x]))
            mse += d * d
    keep(a)
    keep(b)
    mse /= Float64(n)
    if mse < 1e-9:
        return 99.0
    return 10.0 * log10((255.0 * 255.0) / mse)


def test_av1_roundtrip() raises:
    if not (has_svtav1() and has_dav1d()):
        return
    var w = 160
    var h = 96
    var enc = Av1Encoder(w, h, fps_num=30, fps_den=1, preset=10, crf=28, keyint=30, threads=2)
    var hdr = enc.stream_header()
    if len(hdr) < 4:
        raise Error("SVT-AV1 stream header unexpectedly short")

    var src_frames = List[VideoFrame]()
    var pkts = List[Packet]()
    for i in range(6):
        var f = _make_pattern_frame(w, h, i)
        enc.send_frame(f, Int64(i))
        src_frames.append(f^)
        while True:
            var opt = enc.receive_packet(draining=False)
            if not opt:
                break
            pkts.append(opt.take())
    enc.flush()
    while True:
        var opt = enc.receive_packet(draining=True)
        if not opt:
            break
        pkts.append(opt.take())

    if len(pkts) != 6:
        raise Error("Expected 6 AV1 packets, got " + String(len(pkts)))
    if not pkts[0].is_keyframe():
        raise Error("First AV1 packet must be keyframe")

    var dec = Av1Decoder(threads=2)
    var dec_frames = List[VideoFrame]()
    for i in range(len(pkts)):
        while True:
            var consumed = dec.send_packet(pkts[i].data_addr(), pkts[i].byte_len, pkts[i].pts)
            keep(pkts[i])
            while True:
                var fopt = dec.receive_frame()
                if not fopt:
                    break
                dec_frames.append(fopt.take())
            if consumed:
                break
    # Drain remaining buffered frames
    while True:
        var fopt = dec.receive_frame()
        if not fopt:
            break
        dec_frames.append(fopt.take())

    if len(dec_frames) != 6:
        raise Error("Expected 6 decoded AV1 frames, got " + String(len(dec_frames)))
    var psnr = _luma_psnr(src_frames[0], dec_frames[0])
    if psnr < 32.0:
        raise Error("AV1 roundtrip PSNR too low: " + String(psnr))


def test_h264_roundtrip_and_avcc() raises:
    if not has_openh264():
        return
    var w = 160
    var h = 96
    var enc = H264Encoder(w, h, fps_num=30, fps_den=1, bitrate_bps=800000, keyint=30, threads=2)
    var dec = H264Decoder(threads=2)

    var src0 = _make_pattern_frame(w, h, 0)
    var sps = List[UInt8]()
    var pps = List[UInt8]()
    var avcc_samples = List[List[UInt8]]()
    var keyframes = 0

    for i in range(6):
        var f = _make_pattern_frame(w, h, i)
        var popt = enc.encode_frame(f, Int64(i))
        if not popt:
            raise Error("OpenH264 produced no packet for frame " + String(i))
        var pkt = popt.take()
        if pkt.is_keyframe():
            keyframes += 1
        var conv = annexb_to_avcc(pkt.data_addr(), pkt.byte_len)
        keep(pkt)
        if len(conv.sps_nal) > 0 and len(sps) == 0:
            sps = conv.sps_nal.copy()
        if len(conv.pps_nal) > 0 and len(pps) == 0:
            pps = conv.pps_nal.copy()
        avcc_samples.append(conv^.take_sample())

    if keyframes < 1 or len(sps) == 0 or len(pps) == 0:
        raise Error("OpenH264 missing IDR or SPS/PPS")

    var avcc_payload = build_avcc_payload(sps, pps)
    var parsed_cfg = parse_avcc_payload(avcc_payload)
    if parsed_cfg.nal_length_size != 4 or len(parsed_cfg.annexb_param_sets) == 0:
        raise Error("Failed avcC roundtrip parse")

    var dec_frames = List[VideoFrame]()
    for i in range(len(avcc_samples)):
        var annexb = avcc_sample_to_annexb(
            Int(avcc_samples[i].unsafe_ptr()),
            len(avcc_samples[i]),
            parsed_cfg.nal_length_size,
            parsed_cfg.annexb_param_sets,
            i == 0,
        )
        keep(avcc_samples[i])
        var fopt = dec.decode_annexb(Int(annexb.unsafe_ptr()), len(annexb), Int64(i))
        keep(annexb)
        if fopt:
            dec_frames.append(fopt.take())
    while True:
        var fopt = dec.flush()
        if not fopt:
            break
        dec_frames.append(fopt.take())

    if len(dec_frames) < 4:
        raise Error("H.264 decoder returned too few frames: " + String(len(dec_frames)))
    var psnr = _luma_psnr(src0, dec_frames[0])
    if psnr < 30.0:
        raise Error("H.264 roundtrip PSNR too low: " + String(psnr))


def test_opus_roundtrip() raises:
    if not has_opus():
        return
    var sr = 48000
    var ch = 2
    var frame_sz = 960  # 20ms at 48kHz
    var enc = OpusEncoder(sr, ch, bitrate_bps=128000)
    var dops = enc.dops_payload()
    if len(dops) != 11:
        raise Error("Expected 11-byte dOps payload")
    var dec = OpusDecoder(sr, ch)

    var pcm = List[Float32](length=frame_sz * ch, fill=0.0)
    var total_decoded = 0
    var peak: Float32 = 0.0
    for blk in range(10):
        for i in range(frame_sz):
            var t = Float64(blk * frame_sz + i) / Float64(sr)
            var s = Float32(0.5 * sin(2.0 * 3.141592653589793 * 440.0 * t))
            pcm[i * 2] = s
            pcm[i * 2 + 1] = s
        var pkt = enc.encode_frame_f32(Int(pcm.unsafe_ptr()), frame_sz, Int64(blk * frame_sz))
        keep(pcm)
        if pkt.byte_len <= 0:
            raise Error("Empty Opus packet")
        var out = dec.decode_packet(pkt.data_addr(), pkt.byte_len, pkt.pts)
        keep(pkt)
        total_decoded += out.num_samples
        var op = out.f32_ptr()
        for i in range(out.num_samples * ch):
            var v = op[unsafe_offset=i]
            if v < 0.0:
                v = -v
            if v > peak:
                peak = v
        keep(out)

    if total_decoded != 10 * frame_sz or peak < 0.25:
        raise Error("Opus roundtrip audio energy check failed")


def test_flac_lossless_roundtrip() raises:
    if not has_flac():
        return
    var sr = 48000
    var ch = 2
    var n = 4800
    var fmt = AudioFormat(sr, ch, SAMPLE_F32_INTERLEAVED, DOMAIN_HOST_LINEAR)
    var src = AudioFrame(fmt, n)
    var p = src.f32_ptr()
    for i in range(n):
        var t = Float64(i) / Float64(sr)
        p[unsafe_offset=i * 2] = Float32(0.5 * sin(2.0 * 3.141592653589793 * 440.0 * t))
        p[unsafe_offset=i * 2 + 1] = Float32(0.35 * sin(2.0 * 3.141592653589793 * 880.0 * t))
    keep(src)
    var path = String("/tmp/phx_test_roundtrip.flac")
    encode_flac_file(path, src, bits_per_sample=24, compression_level=5)
    var dec = decode_flac_file(path)
    if dec.num_samples != n or dec.format.sample_rate != sr or dec.format.channels != ch:
        raise Error("FLAC roundtrip metadata mismatch")
    var dp = dec.f32_ptr()
    var max_err: Float32 = 0.0
    for i in range(n * ch):
        var d = p[unsafe_offset=i] - dp[unsafe_offset=i]
        if d < 0.0:
            d = -d
        if d > max_err:
            max_err = d
    keep(src)
    keep(dec)
    if max_err > 1e-4:
        raise Error("FLAC 24-bit roundtrip error too high: " + String(max_err))


def test_nvenc_nvdec_vram_roundtrip() raises:
    if not (has_nvenc() and has_nvdec()):
        return
    var w = 320
    var h = 180
    var enc = NvEncoder(w, h, PHX_HW_CODEC_H264, fps_num=30, fps_den=1, bitrate_bps=2000000, keyint=30, preset=4)
    var dec = NvDecoder(PHX_HW_CODEC_H264)

    var encoded_pkts = 0
    var mapped_vram_frames = 0
    for i in range(8):
        var f = _make_pattern_frame(w, h, i)
        var opt = enc.encode_host_frame(f, Int64(i))
        if opt:
            var pkt = opt.take()
            encoded_pkts += 1
            dec.send_packet(pkt.data_addr(), pkt.byte_len, pkt.pts, eos=False)
            keep(pkt)
            while True:
                var sopt = dec.map_vram_frame()
                if not sopt:
                    break
                var surf = sopt.value()
                if surf.y_dev_ptr == 0 or surf.width != w or surf.height != h:
                    dec.unmap_vram_frame(surf)
                    raise Error("Invalid NVDEC VRAM surface geometry")
                dec.unmap_vram_frame(surf)
                mapped_vram_frames += 1

    # Flush NVDEC EOS
    dec.send_packet(0, 0, 0, eos=True)
    while True:
        var sopt = dec.map_vram_frame()
        if not sopt:
            break
        var surf = sopt.value()
        dec.unmap_vram_frame(surf)
        mapped_vram_frames += 1

    if encoded_pkts < 6 or mapped_vram_frames < 6:
        raise Error(
            "NVENC/NVDEC VRAM roundtrip incomplete: encoded="
            + String(encoded_pkts)
            + " decoded_vram="
            + String(mapped_vram_frames)
        )


def main() raises:
    test_av1_roundtrip()
    test_h264_roundtrip_and_avcc()
    test_opus_roundtrip()
    test_flac_lossless_roundtrip()
    test_nvenc_nvdec_vram_roundtrip()
    pal_gpu_shutdown()
    print("PASS test_codec | caps=[" + codec_caps_summary() + "]")
