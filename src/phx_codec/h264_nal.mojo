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


struct HevcAnnexBConversion(Movable):
    """HEVC Annex-B to 4-byte HVCC conversion capturing VPS/SPS/PPS."""

    var hvcc_sample: List[UInt8]
    var vps_nal: List[UInt8]
    var sps_nal: List[UInt8]
    var pps_nal: List[UInt8]

    def __init__(out self):
        self.hvcc_sample = List[UInt8]()
        self.vps_nal = List[UInt8]()
        self.sps_nal = List[UInt8]()
        self.pps_nal = List[UInt8]()

    def take_sample(deinit self) -> List[UInt8]:
        return self.hvcc_sample^


def parse_hvcc_payload(ref hvcc: List[UInt8]) raises -> AvccConfig:
    """Parses ISO/IEC 14496-15 hvcC into length-prefix size + Annex-B VPS/SPS/PPS."""
    if len(hvcc) < 23:
        raise Error("Truncated hvcC box (< 23 bytes)")
    var nal_len_size = Int(hvcc[21] & 0x03) + 1
    var num_arrays = Int(hvcc[22])
    var pos = 23
    var params = List[UInt8]()
    for _ in range(num_arrays):
        if pos + 3 > len(hvcc):
            break
        var num_nals = (Int(hvcc[pos + 1]) << 8) | Int(hvcc[pos + 2])
        pos += 3
        for _ in range(num_nals):
            if pos + 2 > len(hvcc):
                break
            var nlen = (Int(hvcc[pos]) << 8) | Int(hvcc[pos + 1])
            pos += 2
            if pos + nlen > len(hvcc):
                break
            params.append(0)
            params.append(0)
            params.append(0)
            params.append(1)
            _append_slice(params, hvcc, pos, nlen)
            pos += nlen
    var cfg = AvccConfig()
    cfg.nal_length_size = nal_len_size
    cfg.annexb_param_sets = params^
    return cfg^


def extract_hvcc_from_stsd(ref stsd_entry: List[UInt8]) raises -> AvccConfig:
    """Locates the nested `hvcC` child box inside an MP4 `hvc1`/`hev1` stsd entry."""
    var n = len(stsd_entry)
    var pos = 86
    while pos + 8 <= n:
        var bsize = (
            (Int(stsd_entry[pos]) << 24)
            | (Int(stsd_entry[pos + 1]) << 16)
            | (Int(stsd_entry[pos + 2]) << 8)
            | Int(stsd_entry[pos + 3])
        )
        if bsize < 8 or pos + bsize > n:
            break
        if (
            stsd_entry[pos + 4] == 0x68  # 'h'
            and stsd_entry[pos + 5] == 0x76  # 'v'
            and stsd_entry[pos + 6] == 0x63  # 'c'
            and stsd_entry[pos + 7] == 0x43  # 'C'
        ):
            var payload = List[UInt8](capacity=bsize - 8)
            _append_slice(payload, stsd_entry, pos + 8, bsize - 8)
            return parse_hvcc_payload(payload)
        pos += bsize
    raise Error("No hvcC box found in HEVC MP4 stsd entry")


def annexb_to_hvcc(annexb_addr: Int, annexb_len: Int) -> HevcAnnexBConversion:
    """Converts HEVC Annex-B bitstream into 4-byte HVCC sample and captures VPS/SPS/PPS."""
    var res = HevcAnnexBConversion()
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
        if nlen >= 2:
            var nal_type = Int((ptr[unsafe_offset=nal_start] >> 1) & 0x3F)
            if nal_type == 32 and len(res.vps_nal) == 0:
                res.vps_nal.resize(nlen, 0)
                copy_bytes(Int(res.vps_nal.unsafe_ptr()), annexb_addr + nal_start, nlen)
            elif nal_type == 33 and len(res.sps_nal) == 0:
                res.sps_nal.resize(nlen, 0)
                copy_bytes(Int(res.sps_nal.unsafe_ptr()), annexb_addr + nal_start, nlen)
            elif nal_type == 34 and len(res.pps_nal) == 0:
                res.pps_nal.resize(nlen, 0)
                copy_bytes(Int(res.pps_nal.unsafe_ptr()), annexb_addr + nal_start, nlen)

            if nal_type != 32 and nal_type != 33 and nal_type != 34:
                res.hvcc_sample.append(UInt8((nlen >> 24) & 0xFF))
                res.hvcc_sample.append(UInt8((nlen >> 16) & 0xFF))
                res.hvcc_sample.append(UInt8((nlen >> 8) & 0xFF))
                res.hvcc_sample.append(UInt8(nlen & 0xFF))
                var old_len = len(res.hvcc_sample)
                res.hvcc_sample.resize(old_len + nlen, 0)
                copy_bytes(
                    Int(res.hvcc_sample.unsafe_ptr()) + old_len,
                    annexb_addr + nal_start,
                    nlen,
                )
        pos = nxt[0]
        sc_len = nxt[1]
    return res^


def build_hvcc_payload(
    ref vps_nal: List[UInt8], ref sps_nal: List[UInt8], ref pps_nal: List[UInt8]
) raises -> List[UInt8]:
    """Builds an ISO/IEC 14496-15 HEVCDecoderConfigurationRecord (`hvcC`) from VPS/SPS/PPS."""
    if len(vps_nal) < 2 or len(sps_nal) < 15 or len(pps_nal) < 2:
        raise Error("Cannot build hvcC without valid VPS, SPS, and PPS NAL units")
    # Strip emulation prevention bytes (0x00 0x00 0x03) from SPS RBSP header (first 20 bytes)
    var rbsp = List[UInt8](capacity=20)
    var i = 2
    while i < len(sps_nal) and len(rbsp) < 16:
        if i >= 4 and sps_nal[i - 2] == 0 and sps_nal[i - 1] == 0 and sps_nal[i] == 3:
            i += 1
            continue
        rbsp.append(sps_nal[i])
        i += 1
    var out = List[UInt8](capacity=40 + len(vps_nal) + len(sps_nal) + len(pps_nal))
    out.append(1)  # configurationVersion
    if len(rbsp) >= 13:
        for k in range(1, 13):
            out.append(rbsp[k])  # profile_space..general_level_idc (12 bytes)
    else:
        out.append(0x01)
        out.append(0x60)
        out.append(0x00)
        out.append(0x00)
        out.append(0x00)
        out.append(0xB0)
        out.append(0x00)
        out.append(0x00)
        out.append(0x00)
        out.append(0x00)
        out.append(0x00)
        out.append(120)
    out.append(0xF0)  # min_spatial_segmentation_idc high
    out.append(0x00)  # min_spatial_segmentation_idc low
    out.append(0xFC)  # parallelismType=0
    out.append(0xFD)  # chromaFormat=1 (4:2:0)
    out.append(0xF8)  # bitDepthLumaMinus8=0
    out.append(0xF8)  # bitDepthChromaMinus8=0
    out.append(0x00)  # avgFrameRate hi
    out.append(0x00)  # avgFrameRate lo
    out.append(0x0F)  # constantFrameRate=0, numTemporalLayers=1, nested=1, lengthSizeMinusOne=3
    out.append(3)  # numOfArrays (VPS, SPS, PPS)
    # VPS array (32)
    out.append(0x80 | 32)
    out.append(0)
    out.append(1)
    out.append(UInt8((len(vps_nal) >> 8) & 0xFF))
    out.append(UInt8(len(vps_nal) & 0xFF))
    _append_slice(out, vps_nal, 0, len(vps_nal))
    # SPS array (33)
    out.append(0x80 | 33)
    out.append(0)
    out.append(1)
    out.append(UInt8((len(sps_nal) >> 8) & 0xFF))
    out.append(UInt8(len(sps_nal) & 0xFF))
    _append_slice(out, sps_nal, 0, len(sps_nal))
    # PPS array (34)
    out.append(0x80 | 34)
    out.append(0)
    out.append(1)
    out.append(UInt8((len(pps_nal) >> 8) & 0xFF))
    out.append(UInt8(len(pps_nal) & 0xFF))
    _append_slice(out, pps_nal, 0, len(pps_nal))
    return out^
