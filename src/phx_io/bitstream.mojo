"""Bounds-checked zero-copy BitReader and BitWriter (Exp-Golomb, LEB128, endian primitives)."""


@always_inline
def rd_u16_le(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt16:
    return UInt16(ptr[unsafe_offset=off]) | (UInt16(ptr[unsafe_offset=off + 1]) << 8)


@always_inline
def rd_u16_be(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt16:
    return (UInt16(ptr[unsafe_offset=off]) << 8) | UInt16(ptr[unsafe_offset=off + 1])


@always_inline
def rd_u32_le(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt32:
    return (
        UInt32(ptr[unsafe_offset=off])
        | (UInt32(ptr[unsafe_offset=off + 1]) << 8)
        | (UInt32(ptr[unsafe_offset=off + 2]) << 16)
        | (UInt32(ptr[unsafe_offset=off + 3]) << 24)
    )


@always_inline
def rd_u32_be(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt32:
    return (
        (UInt32(ptr[unsafe_offset=off]) << 24)
        | (UInt32(ptr[unsafe_offset=off + 1]) << 16)
        | (UInt32(ptr[unsafe_offset=off + 2]) << 8)
        | UInt32(ptr[unsafe_offset=off + 3])
    )


@always_inline
def rd_u64_le(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt64:
    return UInt64(rd_u32_le(ptr, off)) | (UInt64(rd_u32_le(ptr, off + 4)) << 32)


@always_inline
def rd_u64_be(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt64:
    return (UInt64(rd_u32_be(ptr, off)) << 32) | UInt64(rd_u32_be(ptr, off + 4))


def rd_fourcc(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> String:
    var out = String()
    for i in range(4):
        var b = ptr[unsafe_offset=off + i]
        if b >= 32 and b <= 126:
            out += chr(Int(b))
        else:
            out += "?"
    return out


struct BitReader(Copyable, Movable):
    """Bounds-checked MSB-first bit/byte cursor supporting Exp-Golomb and AV1/AV2/MoQ LEB128."""

    var data_addr: Int
    var byte_len: Int
    var bit_pos: Int

    def __init__(out self, data_addr: Int, byte_len: Int):
        self.data_addr = data_addr
        self.byte_len = byte_len if byte_len > 0 else 0
        self.bit_pos = 0

    @always_inline
    def total_bits(self) -> Int:
        return self.byte_len * 8

    @always_inline
    def remaining_bits(self) -> Int:
        return self.total_bits() - self.bit_pos

    @always_inline
    def byte_pos(self) -> Int:
        return self.bit_pos >> 3

    def align_byte(mut self):
        var rem = self.bit_pos & 7
        if rem != 0:
            self.bit_pos += 8 - rem

    def read_bits(mut self, n: Int) raises -> UInt64:
        if n < 0 or n > 64:
            raise Error("BitReader.read_bits count must be in [0, 64]")
        if n == 0:
            return 0
        if self.bit_pos + n > self.total_bits():
            raise Error("BitReader unexpected end of bitstream")

        var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.data_addr)
        var acc: UInt64 = 0
        var left = n
        while left > 0:
            var byte_idx = self.bit_pos >> 3
            var bit_in_byte = self.bit_pos & 7
            var avail = 8 - bit_in_byte
            var take = left if left < avail else avail
            var shift = avail - take
            var mask = UInt8((1 << take) - 1)
            var bits = (ptr[unsafe_offset=byte_idx] >> UInt8(shift)) & mask
            acc = (acc << UInt64(take)) | UInt64(bits)
            self.bit_pos += take
            left -= take
        return acc

    def read_ue(mut self) raises -> UInt64:
        """Reads unsigned Exp-Golomb code (H.264/HEVC/VVC syntax)."""
        var zeros: Int = 0
        while self.remaining_bits() > 0:
            var bit = self.read_bits(1)
            if bit == 1:
                break
            zeros += 1
            if zeros > 63:
                raise Error("BitReader Exp-Golomb overflow")
        if zeros == 0:
            return 0
        var suffix = self.read_bits(zeros)
        return (UInt64(1) << UInt64(zeros)) - 1 + suffix

    def read_se(mut self) raises -> Int64:
        """Reads signed Exp-Golomb code."""
        var code = self.read_ue()
        if code == 0:
            return 0
        var mag = Int64((code + 1) >> 1)
        if (code & 1) == 1:
            return mag
        return -mag

    def read_leb128(mut self) raises -> UInt64:
        """Reads byte-aligned unsigned LEB128 integer (AV1/AV2 OBU & MoQ varint)."""
        self.align_byte()
        var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.data_addr)
        var value: UInt64 = 0
        for i in range(8):
            var off = self.byte_pos()
            if off >= self.byte_len:
                raise Error("BitReader LEB128 truncated")
            var b = ptr[unsafe_offset=off]
            self.bit_pos += 8
            value |= UInt64(b & 0x7F) << UInt64(i * 7)
            if (b & 0x80) == 0:
                return value
        raise Error("BitReader LEB128 exceeded 8 bytes")


struct BitWriter(Movable):
    """MSB-first bit and byte writer for containers and elementary bitstreams."""

    var buf: List[UInt8]
    var cur_byte: UInt8
    var cur_bits: Int

    def __init__(out self, capacity: Int = 256):
        self.buf = List[UInt8](capacity=capacity)
        self.cur_byte = 0
        self.cur_bits = 0

    def __init__(out self, *, deinit move: Self):
        self.buf = move.buf^
        self.cur_byte = move.cur_byte
        self.cur_bits = move.cur_bits

    def write_bits(mut self, val: UInt64, n: Int) raises:
        if n < 0 or n > 64:
            raise Error("BitWriter.write_bits count must be in [0, 64]")
        for i in range(n - 1, -1, -1):
            var bit = UInt8((val >> UInt64(i)) & 1)
            self.cur_byte = (self.cur_byte << 1) | bit
            self.cur_bits += 1
            if self.cur_bits == 8:
                self.buf.append(self.cur_byte)
                self.cur_byte = 0
                self.cur_bits = 0

    def align_zero(mut self):
        if self.cur_bits > 0:
            self.cur_byte <<= UInt8(8 - self.cur_bits)
            self.buf.append(self.cur_byte)
            self.cur_byte = 0
            self.cur_bits = 0

    def write_u8(mut self, v: UInt8):
        self.align_zero()
        self.buf.append(v)

    def write_u16_le(mut self, v: UInt16):
        self.align_zero()
        self.buf.append(UInt8(v & 0xFF))
        self.buf.append(UInt8((v >> 8) & 0xFF))

    def write_u32_le(mut self, v: UInt32):
        self.align_zero()
        self.buf.append(UInt8(v & 0xFF))
        self.buf.append(UInt8((v >> 8) & 0xFF))
        self.buf.append(UInt8((v >> 16) & 0xFF))
        self.buf.append(UInt8((v >> 24) & 0xFF))

    def write_u32_be(mut self, v: UInt32):
        self.align_zero()
        self.buf.append(UInt8((v >> 24) & 0xFF))
        self.buf.append(UInt8((v >> 16) & 0xFF))
        self.buf.append(UInt8((v >> 8) & 0xFF))
        self.buf.append(UInt8(v & 0xFF))

    def write_u64_le(mut self, v: UInt64):
        self.write_u32_le(UInt32(v & 0xFFFFFFFF))
        self.write_u32_le(UInt32((v >> 32) & 0xFFFFFFFF))

    def write_u64_be(mut self, v: UInt64):
        self.write_u32_be(UInt32((v >> 32) & 0xFFFFFFFF))
        self.write_u32_be(UInt32(v & 0xFFFFFFFF))

    def write_leb128(mut self, v_in: UInt64):
        self.align_zero()
        var v = v_in
        while True:
            var byte = UInt8(v & 0x7F)
            v >>= 7
            if v != 0:
                self.buf.append(byte | 0x80)
            else:
                self.buf.append(byte)
                break

    def write_ascii(mut self, text: String):
        self.align_zero()
        var bytes = text.as_bytes()
        for i in range(len(bytes)):
            self.buf.append(bytes[i])

    def byte_len(self) -> Int:
        return len(self.buf)

    def data_addr(self) -> Int:
        return Int(self.buf.unsafe_ptr())

    def into_bytes(deinit self) -> List[UInt8]:
        return self.buf^
