"""Clean-room H.264/AVC Annex-B <-> MP4 AVCC bitstream conversion and ISO/IEC 14496-15 avcC builder."""

from phx_core import copy_bytes


struct AvccConfig(Copyable, Movable):
    """Parsed ISO BMFF avcC decoder configuration (length size + Annex-B SPS/PPS bytes)."""

    var nal_length_size: Int
    var annexb_param_sets: List[UInt8]
    var profile_idc: UInt8
    var compat_flags: UInt8
    var level_idc: UInt8

    def __init__(out self):
        self.nal_length_size = 4
        self.annexb_param_sets = List[UInt8]()
        self.profile_idc = 66
        self.compat_flags = 0
        self.level_idc = 31


def _append_start_code(mut dst: List[UInt8]):
    dst.append(0)
    dst.append(0)
    dst.append(0)
    dst.append(1)


def _append_slice(mut dst: List[UInt8], ref src: List[UInt8], off: Int, count: Int):
    for i in range(count):
        dst.append(src[off + i])


def parse_avcc_payload(ref avcc: List[UInt8]) raises -> AvccConfig:
    """Parses raw ISO/IEC 14496-15 AVCDecoderConfigurationRecord bytes into AvccConfig."""
    if len(avcc) < 7:
        raise Error("Invalid avcC payload: shorter than 7 bytes")
    if avcc[0] != 1:
        raise Error("Unsupported avcC configurationVersion: " + String(Int(avcc[0])))

    var cfg = AvccConfig()
    cfg.profile_idc = avcc[1]
    cfg.compat_flags = avcc[2]
    cfg.level_idc = avcc[3]
    cfg.nal_length_size = Int(avcc[4] & 0x03) + 1

    var pos = 5
    var num_sps = Int(avcc[pos] & 0x1F)
    pos += 1
    for _ in range(num_sps):
        if pos + 2 > len(avcc):
            raise Error("Truncated SPS length in avcC")
        var slen = (Int(avcc[pos]) << 8) | Int(avcc[pos + 1])
        pos += 2
        if pos + slen > len(avcc):
            raise Error("Truncated SPS payload in avcC")
        _append_start_code(cfg.annexb_param_sets)
        _append_slice(cfg.annexb_param_sets, avcc, pos, slen)
        pos += slen

    if pos >= len(avcc):
        return cfg^
    var num_pps = Int(avcc[pos])
    pos += 1
    for _ in range(num_pps):
        if pos + 2 > len(avcc):
            raise Error("Truncated PPS length in avcC")
        var plen = (Int(avcc[pos]) << 8) | Int(avcc[pos + 1])
        pos += 2
        if pos + plen > len(avcc):
            raise Error("Truncated PPS payload in avcC")
        _append_start_code(cfg.annexb_param_sets)
        _append_slice(cfg.annexb_param_sets, avcc, pos, plen)
        pos += plen

    return cfg^


def extract_avcc_from_stsd(ref stsd_raw: List[UInt8]) raises -> AvccConfig:
    """Locates the `avcC` child box inside a raw MP4 `stsd` full-box payload."""
    var n = len(stsd_raw)
    # Scan visual sample entry child boxes cleanly: stsd FullBox header(16B) + VisualSampleEntry(86B) -> child boxes.
    var i = 0
    while i + 8 <= n:
        if (
            stsd_raw[i + 4] == 97  # 'a'
            and stsd_raw[i + 5] == 118  # 'v'
            and stsd_raw[i + 6] == 99  # 'c'
            and stsd_raw[i + 7] == 67  # 'C'
        ):
            var sz = (
                (Int(stsd_raw[i]) << 24)
                | (Int(stsd_raw[i + 1]) << 16)
                | (Int(stsd_raw[i + 2]) << 8)
                | Int(stsd_raw[i + 3])
            )
            if sz >= 15 and i + sz <= n:
                var payload = List[UInt8](capacity=sz - 8)
                _append_slice(payload, stsd_raw, i + 8, sz - 8)
                return parse_avcc_payload(payload)
        i += 1
    raise Error("No valid avcC box found in MP4 stsd entry")


def avcc_sample_to_annexb(
    sample_addr: Int,
    sample_len: Int,
    nal_length_size: Int,
    ref param_sets: List[UInt8],
    prepend_params: Bool,
) raises -> List[UInt8]:
    """Converts one MP4 AVCC length-prefixed access unit into Annex-B start-code NAL stream."""
    if nal_length_size != 1 and nal_length_size != 2 and nal_length_size != 4:
        raise Error("Unsupported AVCC NAL length size: " + String(nal_length_size))
    var out = List[UInt8](capacity=sample_len + len(param_sets) + 32)
    if prepend_params and len(param_sets) > 0:
        _append_slice(out, param_sets, 0, len(param_sets))

    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=sample_addr)
    var pos = 0
    while pos + nal_length_size <= sample_len:
        var nlen = 0
        for b in range(nal_length_size):
            nlen = (nlen << 8) | Int(ptr[unsafe_offset=pos + b])
        pos += nal_length_size
        if nlen <= 0 or pos + nlen > sample_len:
            break
        _append_start_code(out)
        var old_len = len(out)
        out.resize(old_len + nlen, 0)
        copy_bytes(
            Int(out.unsafe_ptr()) + old_len,
            sample_addr + pos,
            nlen,
        )
        pos += nlen
    return out^


struct AnnexBConversion(Copyable, Movable):
    """Result of converting an Annex-B H.264 access unit into MP4 4-byte AVCC format."""

    var avcc_sample: List[UInt8]
    var sps_nal: List[UInt8]
    var pps_nal: List[UInt8]

    def __init__(out self):
        self.avcc_sample = List[UInt8]()
        self.sps_nal = List[UInt8]()
        self.pps_nal = List[UInt8]()

    def take_sample(deinit self) -> List[UInt8]:
        return self.avcc_sample^


def _find_start_code(ptr: Pointer[UInt8, ImmutAnyOrigin], n: Int, start: Int) -> Tuple[Int, Int]:
    """Returns (offset, start_code_len [3 or 4]) or (-1, 0)."""
    var i = start
    while i + 3 <= n:
        if ptr[unsafe_offset=i] == 0 and ptr[unsafe_offset=i + 1] == 0:
            if ptr[unsafe_offset=i + 2] == 1:
                return (i, 3)
            if i + 4 <= n and ptr[unsafe_offset=i + 2] == 0 and ptr[unsafe_offset=i + 3] == 1:
                return (i, 4)
        i += 1
    return (-1, 0)


def annexb_to_avcc(annexb_addr: Int, annexb_len: Int) -> AnnexBConversion:
    """Converts Annex-B bitstream into 4-byte length-prefixed MP4 AVCC and captures SPS/PPS."""
    var res = AnnexBConversion()
    if annexb_len <= 0:
        return res^
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=annexb_addr)
    var first = _find_start_code(ptr, annexb_len, 0)
    var pos = first[0]
    var sc_len = first[1]
    while pos >= 0:
        var nal_start = pos + sc_len
        var nxt = _find_start_code(ptr, annexb_len, nal_start)
        var nal_end = nxt[0] if nxt[0] >= 0 else annexb_len
        while nal_end > nal_start and ptr[unsafe_offset=nal_end - 1] == 0:
            nal_end -= 1
        var nlen = nal_end - nal_start
        if nlen > 0:
            var nal_type = Int(ptr[unsafe_offset=nal_start] & 0x1F)
            if nal_type == 7 and len(res.sps_nal) == 0:
                res.sps_nal.resize(nlen, 0)
                copy_bytes(Int(res.sps_nal.unsafe_ptr()), annexb_addr + nal_start, nlen)
            elif nal_type == 8 and len(res.pps_nal) == 0:
                res.pps_nal.resize(nlen, 0)
                copy_bytes(Int(res.pps_nal.unsafe_ptr()), annexb_addr + nal_start, nlen)

            # Write 4-byte big-endian length prefix + NAL payload into AVCC sample.
            res.avcc_sample.append(UInt8((nlen >> 24) & 0xFF))
            res.avcc_sample.append(UInt8((nlen >> 16) & 0xFF))
            res.avcc_sample.append(UInt8((nlen >> 8) & 0xFF))
            res.avcc_sample.append(UInt8(nlen & 0xFF))
            var old_len = len(res.avcc_sample)
            res.avcc_sample.resize(old_len + nlen, 0)
            copy_bytes(
                Int(res.avcc_sample.unsafe_ptr()) + old_len,
                annexb_addr + nal_start,
                nlen,
            )
        pos = nxt[0]
        sc_len = nxt[1]
    return res^


def build_avcc_payload(ref sps_nal: List[UInt8], ref pps_nal: List[UInt8]) raises -> List[UInt8]:
    """Builds a standards-compliant ISO/IEC 14496-15 avcC box payload from SPS & PPS NALs."""
    if len(sps_nal) < 4 or len(pps_nal) < 1:
        raise Error("Cannot build avcC without valid SPS (>=4 bytes) and PPS NAL units")
    var out = List[UInt8](capacity=11 + len(sps_nal) + len(pps_nal))
    out.append(1)  # configurationVersion
    out.append(sps_nal[1])  # AVCProfileIndication
    out.append(sps_nal[2])  # profile_compatibility
    out.append(sps_nal[3])  # AVCLevelIndication
    out.append(0xFF)  # reserved(6) + lengthSizeMinusOne=3 (4-byte NAL length)
    out.append(0xE1)  # reserved(3) + numOfSequenceParameterSets=1
    out.append(UInt8((len(sps_nal) >> 8) & 0xFF))
    out.append(UInt8(len(sps_nal) & 0xFF))
    _append_slice(out, sps_nal, 0, len(sps_nal))
    out.append(1)  # numOfPictureParameterSets=1
    out.append(UInt8((len(pps_nal) >> 8) & 0xFF))
    out.append(UInt8(len(pps_nal) & 0xFF))
    _append_slice(out, pps_nal, 0, len(pps_nal))
    return out^
