"""GPU texture mipmap chain CLI command (`phoenix mipgen`)."""

from std.benchmark import keep
from phx_core import MappedFile
from phx_dsp import (
    FILTER_BILINEAR,
    FILTER_LANCZOS3,
    MIP_FLAG_NORMAL_MAP,
    MIP_FLAG_PREMULT_ALPHA,
    MIP_FLAG_SRGB,
    generate_mipchain_rgba8,
)
from phx_io import read_png_rgba8, write_phxmip_file, write_png_rgba8


def cmd_mipgen(
    in_path: String,
    out_spec: String,
    size_spec: String,
    out_format: String,
    filter_name: String,
    normal_map: Bool,
    linear_input: Bool,
    premultiply_alpha: Bool,
    max_levels: Int,
    threads: Int,
) raises:
    """Generates linear-space Lanczos3/Bilinear mipmap chains to PNG sequence and/or .phxmip."""
    if out_spec.byte_length() == 0:
        raise Error("phoenix mipgen requires -o <output_prefix|out.phxmip>")

    var flt_low = String(filter_name.strip()).lower()
    var filter_kind = FILTER_BILINEAR if flt_low == "bilinear" else FILTER_LANCZOS3
    if flt_low != "lanczos3" and flt_low != "bilinear" and flt_low.byte_length() > 0:
        raise Error("Unsupported --filter '" + filter_name + "' (expected: lanczos3, bilinear)")

    var fmt_low = String(out_format.strip()).lower()
    if fmt_low.byte_length() == 0:
        fmt_low = "phxmip" if out_spec.endswith(".phxmip") else "png"
    if fmt_low != "png" and fmt_low != "phxmip" and fmt_low != "raw" and fmt_low != "both":
        raise Error("Unsupported --format '" + out_format + "' (expected: png, phxmip, raw, both)")

    var srgb = (not normal_map) and (not linear_input)
    var base_w: Int
    var base_h: Int
    var base_rgba_owner_png = Optional(read_png_rgba8(in_path)) if in_path.endswith(".png") else None
    var base_rgba_owner_raw = Optional(MappedFile(in_path)) if (not in_path.endswith(".png")) else None
    var base_addr: Int

    if base_rgba_owner_png:
        base_w = base_rgba_owner_png.value().width
        base_h = base_rgba_owner_png.value().height
        base_addr = base_rgba_owner_png.value().data_addr()
    else:
        var parts = size_spec.split("x")
        if len(parts) != 2:
            raise Error("Raw RGBA8 input to phoenix mipgen requires --size WxH")
        base_w = Int(String(parts[0]))
        base_h = Int(String(parts[1]))
        if base_w <= 0 or base_h <= 0:
            raise Error("Invalid --size for raw RGBA8 mipgen: " + size_spec)
        if base_rgba_owner_raw.value().size < base_w * base_h * 4:
            raise Error("Raw input file smaller than W*H*4 RGBA8 bytes")
        base_addr = base_rgba_owner_raw.value().data_addr

    var w = base_w
    var h = base_h
    var chain = generate_mipchain_rgba8(
        base_addr,
        w,
        h,
        filter_kind=filter_kind,
        srgb=srgb,
        normal_map=normal_map,
        premultiply_alpha=premultiply_alpha,
        max_levels=max_levels,
        threads=threads,
    )
    keep(base_rgba_owner_png)
    keep(base_rgba_owner_raw)

    var levels_written = len(chain.levels)
    var total_texels = 0
    for i in range(levels_written):
        total_texels += chain.widths[i] * chain.heights[i]
    var base_mean = chain.base_mean_linear
    var tail_mean = chain.tail_mean_linear
    var max_nerr = chain.max_normal_len_err
    var elapsed_ms = chain.elapsed_ms

    var flags: UInt32 = 0
    if srgb:
        flags |= MIP_FLAG_SRGB
    if normal_map:
        flags |= MIP_FLAG_NORMAL_MAP
    if premultiply_alpha:
        flags |= MIP_FLAG_PREMULT_ALPHA

    if fmt_low == "phxmip" or fmt_low == "raw" or fmt_low == "both":
        var mip_path = out_spec if out_spec.endswith(".phxmip") else (out_spec + ".phxmip")
        write_phxmip_file(mip_path, w, h, flags, chain.widths, chain.heights, chain.levels)

    if fmt_low == "png" or fmt_low == "both":
        var prefix = out_spec
        if out_spec.endswith(".png") and out_spec.byte_length() > 4:
            prefix = String(out_spec[byte=0 : out_spec.byte_length() - 4])
        elif out_spec.endswith(".phxmip") and out_spec.byte_length() > 7:
            prefix = String(out_spec[byte=0 : out_spec.byte_length() - 7])
        for i in range(levels_written):
            var p = prefix + "_mip" + String(i) + ".png"
            write_png_rgba8(p, chain.widths[i], chain.heights[i], chain.levels[i].data_addr())

    keep(chain)

    var drift_pct = (
        ((tail_mean - base_mean) / base_mean) * 100.0
        if (base_mean > 1e-6 or base_mean < -1e-6)
        else 0.0
    )
    var mpix_s = (Float64(total_texels) / 1e6) / (elapsed_ms * 0.001) if elapsed_ms > 0.0 else 0.0
    var mode_str = "normal-map" if normal_map else ("linear" if linear_input else "srgb->linear")
    var flt_str = "bilinear" if filter_kind == FILTER_BILINEAR else "lanczos3"
    var extra = (
        " max_normal_len_err=" + String(max_nerr)
        if normal_map
        else " energy_drift_pct=" + String(drift_pct)
    )
    print(
        "DONE mipgen | "
        + String(w)
        + "x"
        + String(h)
        + " levels="
        + String(levels_written)
        + " mode="
        + mode_str
        + " filter="
        + flt_str
        + extra
        + " time_ms="
        + String(elapsed_ms)
        + " mpix_s="
        + String(mpix_s)
    )
