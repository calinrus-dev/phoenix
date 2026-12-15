"""Standalone Phoenix Clean-Room Codec Package (`phx_codec`, depends ONLY on `phx_core`)."""

from phx_core import (
    PHX_CAP_DAV1D,
    PHX_CAP_FLAC,
    PHX_CAP_OPENH264,
    PHX_CAP_OPUS,
    PHX_CAP_SVTAV1,
    PHX_HW_CODEC_AV1,
    PHX_HW_CODEC_H264,
    PHX_HW_CODEC_HEVC,
    pal_codec_caps,
)
from .audio_codec import (
    OpusDecoder,
    OpusEncoder,
    build_dops_payload,
    decode_flac_file,
    decode_flac_mem,
    encode_flac_file,
)
from .h264_nal import (
    AnnexBConversion,
    AvccConfig,
    HevcAnnexBConversion,
    annexb_to_avcc,
    annexb_to_hvcc,
    avcc_sample_to_annexb,
    build_avcc_payload,
    build_hvcc_payload,
    extract_avcc_from_stsd,
    extract_hvcc_from_stsd,
    parse_avcc_payload,
    parse_hvcc_payload,
)
from .hw_codec import NvDecVramSurface, NvDecoder, NvEncoder, has_nvdec, has_nvenc
from .video_codec import Av1Decoder, Av1Encoder, H264Decoder, H264Encoder


def has_dav1d() -> Bool:
    return (pal_codec_caps() & PHX_CAP_DAV1D) != 0


def has_svtav1() -> Bool:
    return (pal_codec_caps() & PHX_CAP_SVTAV1) != 0


def has_openh264() -> Bool:
    return (pal_codec_caps() & PHX_CAP_OPENH264) != 0


def has_opus() -> Bool:
    return (pal_codec_caps() & PHX_CAP_OPUS) != 0


def has_flac() -> Bool:
    return (pal_codec_caps() & PHX_CAP_FLAC) != 0


def codec_caps_summary() -> String:
    var out = String()
    if has_dav1d():
        out += "av1-dec(dav1d) "
    if has_svtav1():
        out += "av1-enc(svt-av1) "
    if has_openh264():
        out += "h264-dec/enc(openh264) "
    if has_opus():
        out += "opus-dec/enc(libopus) "
    if has_flac():
        out += "flac-dec/enc(libflac) "
    if has_nvdec():
        out += "nvdec(h264,hevc,av1) "
    if has_nvenc():
        out += "nvenc(h264,hevc) "
    if out.byte_length() == 0:
        return "none (raw/remux-only build)"
    return String(out.strip())
