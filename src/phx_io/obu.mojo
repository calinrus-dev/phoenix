"""Clean-room AV1 & AV2 OBU bitstream parser (AOMedia AV1 / AV2 v1.0.0 specifications)."""

from .bitstream import BitReader, BitWriter

comptime OBU_SEQUENCE_HEADER: UInt8 = 1
comptime OBU_TEMPORAL_DELIMITER: UInt8 = 2
comptime OBU_FRAME_HEADER: UInt8 = 3
comptime OBU_TILE_GROUP: UInt8 = 4
comptime OBU_METADATA: UInt8 = 5
comptime OBU_FRAME: UInt8 = 6
comptime OBU_REDUNDANT_FRAME_HEADER: UInt8 = 7
comptime OBU_TILE_LIST: UInt8 = 8
comptime OBU_PADDING: UInt8 = 15

comptime MAX_OBUS_PER_PACKET: Int = 512


@fieldwise_init
struct ObuUnitInfo(Copyable, Movable, TrivialRegisterPassable):
    var obu_type: UInt8
    var temporal_id: UInt8
    var spatial_id: UInt8
    var header_offset: Int
    var payload_offset: Int
    var payload_size: Int


@fieldwise_init
struct Av1SeqHeaderInfo(Copyable, Movable, TrivialRegisterPassable):
    """Parsed AOMedia Sequence Header OBU metadata for av1C box construction & probing."""

    var valid: Bool
    var seq_profile: UInt8
    var seq_level_idx_0: UInt8
    var seq_tier_0: UInt8
    var max_width: Int
    var max_height: Int
    var bit_depth: UInt8
    var monochrome: Bool
    var subsampling_x: UInt8
    var subsampling_y: UInt8
    var chroma_sample_pos: UInt8
    var raw_obu_offset: Int
    var raw_obu_len: Int

    @staticmethod
    def empty() -> Self:
        return Self(False, 0, 0, 0, 0, 0, 8, False, 1, 1, 0, 0, 0)


struct ObuPacketSummary(Movable):
    var units: List[ObuUnitInfo]
    var seq_header: Av1SeqHeaderInfo
    var is_keyframe: Bool

    def __init__(out self):
        self.units = List[ObuUnitInfo]()
        self.seq_header = Av1SeqHeaderInfo.empty()
        self.is_keyframe = False


def _parse_av1_seq_header(
    data_addr: Int, payload_off: Int, payload_sz: Int, raw_off: Int, raw_len: Int
) raises -> Av1SeqHeaderInfo:
    var br = BitReader(data_addr + payload_off, payload_sz)
    var seq_profile = UInt8(br.read_bits(3))
    var still_picture = br.read_bits(1)
    var reduced_still = br.read_bits(1)
    _ = still_picture

    var seq_level_0: UInt8 = 0
    var seq_tier_0: UInt8 = 0
    if reduced_still == 1:
        seq_level_0 = UInt8(br.read_bits(5))
    else:
        var timing_present = br.read_bits(1)
        var decoder_model_present: UInt64 = 0
        var buffer_delay_len: Int = 0
        if timing_present == 1:
            _ = br.read_bits(32)  # num_units_in_display_tick
            _ = br.read_bits(32)  # time_scale
            var equal_pic = br.read_bits(1)
            if equal_pic == 1:
                _ = br.read_ue()  # uvcl/ticks (best-effort skip)
            decoder_model_present = br.read_bits(1)
            if decoder_model_present == 1:
                buffer_delay_len = Int(br.read_bits(5)) + 1
                _ = br.read_bits(32)
                _ = br.read_bits(5)
                _ = br.read_bits(5)
        var initial_display_present = br.read_bits(1)
        var op_cnt = Int(br.read_bits(5)) + 1
        for i in range(op_cnt):
            _ = br.read_bits(12)  # operating_point_idc
            var lvl = UInt8(br.read_bits(5))
            var tier: UInt8 = 0
            if lvl > 7:
                tier = UInt8(br.read_bits(1))
            if i == 0:
                seq_level_0 = lvl
                seq_tier_0 = tier
            if decoder_model_present == 1:
                if br.read_bits(1) == 1:
                    _ = br.read_bits(buffer_delay_len)
                    _ = br.read_bits(buffer_delay_len)
                    _ = br.read_bits(1)
            if initial_display_present == 1:
                if br.read_bits(1) == 1:
                    _ = br.read_bits(4)

    var w_bits = Int(br.read_bits(4)) + 1
    var h_bits = Int(br.read_bits(4)) + 1
    var max_w = Int(br.read_bits(w_bits)) + 1
    var max_h = Int(br.read_bits(h_bits)) + 1

    if reduced_still == 0:
        if br.read_bits(1) == 1:  # frame_id_numbers_present_flag
            _ = br.read_bits(4)
            _ = br.read_bits(3)
    _ = br.read_bits(1)  # use_128x128_superblock
    _ = br.read_bits(1)  # enable_filter_intra
    _ = br.read_bits(1)  # enable_intra_edge_filter
    if reduced_still == 0:
        _ = br.read_bits(4)  # interintra, masked_compound, warped_motion, dual_filter
        var order_hint = br.read_bits(1)
        if order_hint == 1:
            _ = br.read_bits(2)  # jnt_comp, ref_frame_mvs
        var choose_screen = br.read_bits(1)
        var force_screen: UInt64 = 2
        if choose_screen == 0:
            force_screen = br.read_bits(1)
        if force_screen > 0:
            if br.read_bits(1) == 0:
                _ = br.read_bits(1)
        if order_hint == 1:
            _ = br.read_bits(3)
    _ = br.read_bits(3)  # superres, cdef, restoration

    # color_config()
    var high_bd = br.read_bits(1)
    var bit_depth: UInt8 = 8
    if seq_profile == 2 and high_bd == 1:
        var twelve = br.read_bits(1)
        bit_depth = 12 if twelve == 1 else 10
    elif high_bd == 1:
        bit_depth = 10

    var mono = False
    if seq_profile != 1:
        mono = br.read_bits(1) == 1

    var color_desc = br.read_bits(1)
    var cp: UInt64 = 2
    var tc: UInt64 = 2
    var mc: UInt64 = 2
    if color_desc == 1:
        cp = br.read_bits(8)
        tc = br.read_bits(8)
        mc = br.read_bits(8)

    var sub_x: UInt8
    var sub_y: UInt8
    var chroma_pos: UInt8 = 0
    if mono:
        _ = br.read_bits(1)  # color_range
        sub_x = 1
        sub_y = 1
    elif cp == 1 and tc == 13 and mc == 0:
        sub_x = 0
        sub_y = 0
    else:
        _ = br.read_bits(1)  # color_range
        if seq_profile == 0:
            sub_x = 1
            sub_y = 1
        elif seq_profile == 1:
            sub_x = 0
            sub_y = 0
        else:
            if bit_depth == 12:
                sub_x = UInt8(br.read_bits(1))
                sub_y = UInt8(br.read_bits(1)) if sub_x == 1 else 0
            else:
                sub_x = 1
                sub_y = 0
        if sub_x == 1 and sub_y == 1:
            chroma_pos = UInt8(br.read_bits(2))

    return Av1SeqHeaderInfo(
        True,
        seq_profile,
        seq_level_0,
        seq_tier_0,
        max_w,
        max_h,
        bit_depth,
        mono,
        sub_x,
        sub_y,
        chroma_pos,
        raw_off,
        raw_len,
    )


def parse_obu_packet(data_addr: Int, byte_len: Int) raises -> ObuPacketSummary:
    """Parses all OBUs inside an AV1/AV2 temporal unit with strict bounds checking."""
    if byte_len <= 0:
        raise Error("Empty OBU packet")
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    var summary = ObuPacketSummary()
    var pos: Int = 0

    while pos < byte_len:
        if len(summary.units) >= MAX_OBUS_PER_PACKET:
            raise Error("OBU count exceeded safe per-packet limit")
        var hdr_start = pos
        var b0 = ptr[unsafe_offset=pos]
        pos += 1
        if (b0 & 0x80) != 0:
            raise Error("Invalid OBU header: forbidden bit is set")
        var obu_type = (b0 >> 3) & 0x0F
        var has_ext = (b0 & 0x04) != 0
        var has_size = (b0 & 0x02) != 0

        var tid: UInt8 = 0
        var sid: UInt8 = 0
        if has_ext:
            if pos >= byte_len:
                raise Error("Truncated OBU extension header")
            var ext = ptr[unsafe_offset=pos]
            pos += 1
            tid = (ext >> 5) & 0x07
            sid = (ext >> 3) & 0x03

        var payload_sz: Int
        if has_size:
            var br = BitReader(data_addr + pos, byte_len - pos)
            var sz64 = br.read_leb128()
            var leb_bytes = br.byte_pos()
            pos += leb_bytes
            if sz64 > UInt64(byte_len - pos):
                raise Error("OBU payload size exceeds packet bounds")
            payload_sz = Int(sz64)
        else:
            payload_sz = byte_len - pos

        var payload_off = pos
        var raw_len = (payload_off + payload_sz) - hdr_start
        summary.units.append(
            ObuUnitInfo(obu_type, tid, sid, hdr_start, payload_off, payload_sz)
        )

        if obu_type == OBU_SEQUENCE_HEADER and payload_sz > 0 and not summary.seq_header.valid:
            try:
                summary.seq_header = _parse_av1_seq_header(
                    data_addr, payload_off, payload_sz, hdr_start, raw_len
                )
            except:
                # Keep raw OBU bounds even if extended AV2/profile fields differ.
                summary.seq_header.raw_obu_offset = hdr_start
                summary.seq_header.raw_obu_len = raw_len
            summary.is_keyframe = True
        elif (obu_type == OBU_FRAME_HEADER or obu_type == OBU_FRAME) and payload_sz > 0:
            # First bit is show_existing_frame; if 0, next 2 bits are frame_type (0 = KEY_FRAME).
            var f0 = ptr[unsafe_offset=payload_off]
            var show_existing = (f0 >> 7) & 1
            var frame_type = (f0 >> 5) & 3
            if show_existing == 0 and frame_type == 0:
                summary.is_keyframe = True

        pos = payload_off + payload_sz

    return summary^


def build_av1c_payload(
    seq: Av1SeqHeaderInfo, pkt_data_addr: Int
) raises -> List[UInt8]:
    """Constructs an ISO BMFF `av1C` box body (4-byte config + optional sequence header OBU)."""
    var bw = BitWriter(64)
    bw.write_u8(0x81)  # marker=1, version=1
    bw.write_u8(((seq.seq_profile & 0x07) << 5) | (seq.seq_level_idx_0 & 0x1F))
    var high_bd: UInt8 = 1 if seq.bit_depth >= 10 else 0
    var twelve: UInt8 = 1 if seq.bit_depth >= 12 else 0
    var mono: UInt8 = 1 if seq.monochrome else 0
    var flags: UInt8 = (
        ((seq.seq_tier_0 & 1) << 7)
        | (high_bd << 6)
        | (twelve << 5)
        | (mono << 4)
        | ((seq.subsampling_x & 1) << 3)
        | ((seq.subsampling_y & 1) << 2)
        | (seq.chroma_sample_pos & 0x03)
    )
    bw.write_u8(flags)
    bw.write_u8(0x00)  # initial_presentation_delay_present=0
    if seq.raw_obu_len > 0 and pkt_data_addr != 0:
        var ptr = Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=pkt_data_addr + seq.raw_obu_offset
        )
        for i in range(seq.raw_obu_len):
            bw.write_u8(ptr[unsafe_offset=i])
    return bw^.into_bytes()


def obu_type_name(t: UInt8) -> String:
    if t == OBU_SEQUENCE_HEADER:
        return "SEQUENCE_HEADER"
    if t == OBU_TEMPORAL_DELIMITER:
        return "TEMPORAL_DELIMITER"
    if t == OBU_FRAME_HEADER:
        return "FRAME_HEADER"
    if t == OBU_TILE_GROUP:
        return "TILE_GROUP"
    if t == OBU_METADATA:
        return "METADATA"
    if t == OBU_FRAME:
        return "FRAME"
    if t == OBU_REDUNDANT_FRAME_HEADER:
        return "REDUNDANT_FRAME_HEADER"
    if t == OBU_TILE_LIST:
        return "TILE_LIST"
    if t == OBU_PADDING:
        return "PADDING"
    return "UNKNOWN"
