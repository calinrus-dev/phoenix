"""Standalone Phoenix Clean-Room Codec Package (`phx_codec`, depends ONLY on `phx_core`)."""

from phx_core import (
    PHX_CAP_DAV1D,
    PHX_CAP_OPENH264,
    PHX_CAP_OPUS,
    PHX_CAP_SVTAV1,
    pal_codec_caps,
)
from .audio_codec import OpusDecoder, OpusEncoder, build_dops_payload
from .h264_nal import (
    AnnexBConversion,
    AvccConfig,
    annexb_to_avcc,
    avcc_sample_to_annexb,
    build_avcc_payload,
    extract_avcc_from_stsd,
    parse_avcc_payload,
)
from .video_codec import Av1Decoder, Av1Encoder, H264Decoder, H264Encoder


def has_dav1d() -> Bool:
    return (pal_codec_caps() & PHX_CAP_DAV1D) != 0


def has_svtav1() -> Bool:
    return (pal_codec_caps() & PHX_CAP_SVTAV1) != 0


def has_openh264() -> Bool:
    return (pal_codec_caps() & PHX_CAP_OPENH264) != 0


def has_opus() -> Bool:
    return (pal_codec_caps() & PHX_CAP_OPUS) != 0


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
    if out.byte_length() == 0:
        return "none (raw/remux-only build)"
    return String(out.strip())
