"""Clean-room pure-Mojo PNG decoder/encoder (RFC 1950 zlib + RFC 1951 Inflate) & .phxmip binary writer."""

from std.benchmark import keep
from phx_core import BufferRef, BufferedWriter, MappedFile, copy_bytes
from .bitstream import BitWriter

comptime MAX_PNG_DIM: Int = 16384
comptime MAX_PNG_BYTES: Int = 268435456  # 256 MiB OOM guard


@always_inline
def _rd_u32_be(ptr: Pointer[UInt8, ImmutAnyOrigin], off: Int) -> UInt32:
    return (
        (UInt32(ptr[unsafe_offset=off]) << 24)
        | (UInt32(ptr[unsafe_offset=off + 1]) << 16)
        | (UInt32(ptr[unsafe_offset=off + 2]) << 8)
        | UInt32(ptr[unsafe_offset=off + 3])
    )


def _crc32_ieee(data_addr: Int, byte_len: Int, init: UInt32 = 0) -> UInt32:
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    var crc = init ^ 0xFFFFFFFF
    for i in range(byte_len):
        crc ^= UInt32(ptr[unsafe_offset=i])
        for _ in range(8):
            if (crc & 1) != 0:
                crc = (crc >> 1) ^ 0xEDB88320
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF


def _adler32(data_addr: Int, byte_len: Int) -> UInt32:
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    var s1: UInt32 = 1
    var s2: UInt32 = 0
    for i in range(byte_len):
        s1 = (s1 + UInt32(ptr[unsafe_offset=i])) % 65521
        s2 = (s2 + s1) % 65521
    return (s2 << 16) | s1


# ==================== RFC 1951 DEFLATE Inflate (Pure Mojo) ====================


struct _DeflateReader(Movable):
    var addr: Int
    var size: Int
    var byte_pos: Int
    var bit_buf: UInt32
    var bit_cnt: Int

    def __init__(out self, addr: Int, size: Int):
        self.addr = addr
        self.size = size
        self.byte_pos = 0
        self.bit_buf = 0
        self.bit_cnt = 0

    @always_inline
    def ensure_bits(mut self, n: Int) raises:
        var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.addr)
        while self.bit_cnt < n:
            if self.byte_pos >= self.size:
                raise Error("Unexpected EOF inside DEFLATE stream")
            self.bit_buf |= UInt32(ptr[unsafe_offset=self.byte_pos]) << UInt32(self.bit_cnt)
            self.byte_pos += 1
            self.bit_cnt += 8

    @always_inline
    def read_bits(mut self, n: Int) raises -> Int:
        if n == 0:
            return 0
        self.ensure_bits(n)
        var mask = (UInt32(1) << UInt32(n)) - 1
        var v = Int(self.bit_buf & mask)
        self.bit_buf >>= UInt32(n)
        self.bit_cnt -= n
        return v

    def align_byte(mut self):
        var drop = self.bit_cnt & 7
        self.bit_buf >>= UInt32(drop)
        self.bit_cnt -= drop

    def read_aligned_u16(mut self) raises -> Int:
        self.align_byte()
        var lo = self.read_bits(8)
        var hi = self.read_bits(8)
        return lo | (hi << 8)


struct _HuffTable(Movable):
    """Canonical Huffman decoder (up to 15-bit codes, 16-entry counts + sorted symbols)."""

    var counts: List[Int]
    var symbols: List[Int]

    def __init__(out self, ref lengths: List[Int], num_syms: Int) raises:
        self.counts = List[Int](length=16, fill=0)
        for i in range(num_syms):
            var l = lengths[i]
            if l < 0 or l > 15:
                raise Error("Invalid Huffman code length")
            if l > 0:
                self.counts[l] += 1
        var offsets = List[Int](length=16, fill=0)
        var total = 0
        for b in range(1, 16):
            offsets[b] = total
            total += self.counts[b]
        self.symbols = List[Int](length=total if total > 0 else 1, fill=0)
        for s in range(num_syms):
            var l = lengths[s]
            if l > 0:
                self.symbols[offsets[l]] = s
                offsets[l] += 1

    def decode(self, mut br: _DeflateReader) raises -> Int:
        var code = 0
        var first = 0
        var index = 0
        for bits in range(1, 16):
            code |= br.read_bits(1)
            var cnt = self.counts[bits]
            if code - cnt < first:
                return self.symbols[index + (code - first)]
            index += cnt
            first = (first + cnt) << 1
            code <<= 1
        raise Error("Invalid Huffman symbol in DEFLATE stream")


def _build_fixed_lit_table() raises -> _HuffTable:
    var lit_lens = List[Int](length=288, fill=0)
    for i in range(0, 144):
        lit_lens[i] = 8
    for i in range(144, 256):
        lit_lens[i] = 9
    for i in range(256, 280):
        lit_lens[i] = 7
    for i in range(280, 288):
        lit_lens[i] = 8
    return _HuffTable(lit_lens, 288)


def _build_fixed_dist_table() raises -> _HuffTable:
    var dist_lens = List[Int](length=32, fill=5)
    return _HuffTable(dist_lens, 32)


def _inflate_zlib(src_addr: Int, src_len: Int, expected_out: Int) raises -> List[UInt8]:
    """Decompresses an RFC 1950 zlib stream (DEFLATE stored, fixed & dynamic Huffman)."""
    if src_len < 6:
        raise Error("Truncated zlib stream in PNG IDAT")
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=src_addr)
    var cmf = Int(p[unsafe_offset=0])
    var flg = Int(p[unsafe_offset=1])
    if (cmf & 0x0F) != 8 or ((cmf * 256 + flg) % 31) != 0:
        raise Error("Invalid zlib header in PNG IDAT")
    if (flg & 0x20) != 0:
        raise Error("Preset zlib dictionaries are unsupported in PNG")

    var br = _DeflateReader(src_addr + 2, src_len - 2)
    var out = List[UInt8](capacity=expected_out if expected_out > 0 else 4096)

    # RFC 1951 length & distance tables
    var len_base: List[Int] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
    var len_ext: List[Int] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
    var dist_base: List[Int] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577]
    var dist_ext: List[Int] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
    var cl_order: List[Int] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]

    var bfinal = 0
    while bfinal == 0:
        bfinal = br.read_bits(1)
        var btype = br.read_bits(2)
        if btype == 0:
            var blen = br.read_aligned_u16()
            var nlen = br.read_aligned_u16()
            if (blen ^ 0xFFFF) != nlen:
                raise Error("Corrupt stored DEFLATE block length")
            if len(out) + blen > MAX_PNG_BYTES:
                raise Error("PNG decompressed size exceeds safety limit")
            for _ in range(blen):
                out.append(UInt8(br.read_bits(8)))
        elif btype == 1 or btype == 2:
            var lit_tbl: _HuffTable
            var dist_tbl: _HuffTable
            if btype == 1:
                lit_tbl = _build_fixed_lit_table()
                dist_tbl = _build_fixed_dist_table()
            else:
                var hlit = br.read_bits(5) + 257
                var hdist = br.read_bits(5) + 1
                var hclen = br.read_bits(4) + 4
                var cl_lens = List[Int](length=19, fill=0)
                for i in range(hclen):
                    cl_lens[cl_order[i]] = br.read_bits(3)
                var cl_tbl = _HuffTable(cl_lens, 19)
                var all_lens = List[Int](length=hlit + hdist, fill=0)
                var idx = 0
                while idx < hlit + hdist:
                    var sym = cl_tbl.decode(br)
                    if sym < 16:
                        all_lens[idx] = sym
                        idx += 1
                    elif sym == 16:
                        if idx == 0:
                            raise Error("Invalid DEFLATE repeat code 16 at start")
                        var rep = br.read_bits(2) + 3
                        var prev = all_lens[idx - 1]
                        for _ in range(rep):
                            if idx >= hlit + hdist:
                                break
                            all_lens[idx] = prev
                            idx += 1
                    elif sym == 17:
                        var rep = br.read_bits(3) + 3
                        for _ in range(rep):
                            if idx >= hlit + hdist:
                                break
                            all_lens[idx] = 0
                            idx += 1
                    elif sym == 18:
                        var rep = br.read_bits(7) + 11
                        for _ in range(rep):
                            if idx >= hlit + hdist:
                                break
                            all_lens[idx] = 0
                            idx += 1
                    else:
                        raise Error("Invalid code-length symbol in DEFLATE")
                var ll = List[Int](length=hlit, fill=0)
                for i in range(hlit):
                    ll[i] = all_lens[i]
                var dl = List[Int](length=hdist, fill=0)
                for i in range(hdist):
                    dl[i] = all_lens[hlit + i]
                lit_tbl = _HuffTable(ll, hlit)
                dist_tbl = _HuffTable(dl, hdist)

            while True:
                var sym = lit_tbl.decode(br)
                if sym < 256:
                    out.append(UInt8(sym))
                elif sym == 256:
                    break
                else:
                    var li = sym - 257
                    if li < 0 or li >= 29:
                        raise Error("Invalid DEFLATE length code")
                    var mlen = len_base[li] + br.read_bits(len_ext[li])
                    var di = dist_tbl.decode(br)
                    if di < 0 or di >= 30:
                        raise Error("Invalid DEFLATE distance code")
                    var dist = dist_base[di] + br.read_bits(dist_ext[di])
                    if dist <= 0 or dist > len(out):
                        raise Error("Invalid DEFLATE lookback distance")
                    if len(out) + mlen > MAX_PNG_BYTES:
                        raise Error("PNG decompressed size exceeds safety limit")
                    for _ in range(mlen):
                        var b = out[len(out) - dist]
                        out.append(b)
        else:
            raise Error("Reserved DEFLATE block type 3")

    return out^


@always_inline
def _paeth(a: Int, b: Int, c: Int) -> Int:
    var p = a + b - c
    var pa = p - a
    if pa < 0: pa = -pa
    var pb = p - b
    if pb < 0: pb = -pb
    var pc = p - c
    if pc < 0: pc = -pc
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


struct PngImage(Movable):
    """Decoded tightly-packed RGBA8 image."""

    var width: Int
    var height: Int
    var rgba: BufferRef

    def __init__(out self, width: Int, height: Int, var rgba: BufferRef):
        self.width = width
        self.height = height
        self.rgba = rgba^

    def __init__(out self, *, deinit move: Self):
        self.width = move.width
        self.height = move.height
        self.rgba = move.rgba^

    @always_inline
    def data_addr(self) -> Int:
        return self.rgba.data_addr()

    @always_inline
    def byte_len(self) -> Int:
        return self.width * self.height * 4


def decode_png_rgba8_mem(data_addr: Int, size: Int) raises -> PngImage:
    """Decodes an 8-bit PNG (Gray, RGB, GrayA, or RGBA) from memory into RGBA8."""
    if size < 33:
        raise Error("File too small to be a valid PNG")
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    var sig: List[UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
    for i in range(8):
        if ptr[unsafe_offset=i] != sig[i]:
            raise Error("Invalid PNG magic signature")

    var width = 0
    var height = 0
    var bit_depth = 0
    var color_type = -1
    var idat = List[UInt8]()
    var pos = 8
    while pos + 12 <= size:
        var clen = Int(_rd_u32_be(ptr, pos))
        if clen < 0 or pos + 12 + clen > size:
            raise Error("Truncated PNG chunk")
        var t0 = ptr[unsafe_offset=pos + 4]
        var t1 = ptr[unsafe_offset=pos + 5]
        var t2 = ptr[unsafe_offset=pos + 6]
        var t3 = ptr[unsafe_offset=pos + 7]
        var body = pos + 8
        if t0 == 0x49 and t1 == 0x48 and t2 == 0x44 and t3 == 0x52:  # IHDR
            if clen < 13:
                raise Error("Invalid PNG IHDR length")
            width = Int(_rd_u32_be(ptr, body))
            height = Int(_rd_u32_be(ptr, body + 4))
            bit_depth = Int(ptr[unsafe_offset=body + 8])
            color_type = Int(ptr[unsafe_offset=body + 9])
            var comp = Int(ptr[unsafe_offset=body + 10])
            var flt = Int(ptr[unsafe_offset=body + 11])
            var interlace = Int(ptr[unsafe_offset=body + 12])
            if width <= 0 or height <= 0 or width > MAX_PNG_DIM or height > MAX_PNG_DIM:
                raise Error("PNG dimensions out of supported range")
            if bit_depth != 8 or comp != 0 or flt != 0 or interlace != 0:
                raise Error("Unsupported PNG format (requires 8-bit non-interlaced)")
        elif t0 == 0x49 and t1 == 0x44 and t2 == 0x41 and t3 == 0x54:  # IDAT
            var old_n = len(idat)
            idat.resize(old_n + clen, 0)
            if clen > 0:
                copy_bytes(Int(idat.unsafe_ptr()) + old_n, data_addr + body, clen)
        elif t0 == 0x49 and t1 == 0x45 and t2 == 0x4E and t3 == 0x44:  # IEND
            break
        pos = body + clen + 4

    var src_bpp: Int
    if color_type == 0:
        src_bpp = 1
    elif color_type == 2:
        src_bpp = 3
    elif color_type == 4:
        src_bpp = 2
    elif color_type == 6:
        src_bpp = 4
    else:
        raise Error("Unsupported PNG color_type (expected Gray/RGB/GrayA/RGBA 8-bit)")

    var stride = width * src_bpp
    var raw_need = height * (stride + 1)
    var inflated = _inflate_zlib(Int(idat.unsafe_ptr()), len(idat), raw_need)
    keep(idat)
    if len(inflated) < raw_need:
        raise Error("Truncated PNG scanline data after inflate")

    # Unfilter scanlines in-place into prev/cur row buffers
    var recon = List[UInt8](length=height * stride, fill=0)
    for y in range(height):
        var ftype = Int(inflated[y * (stride + 1)])
        var in_row = y * (stride + 1) + 1
        var out_row = y * stride
        for x in range(stride):
            var raw = Int(inflated[in_row + x])
            var a = Int(recon[out_row + x - src_bpp]) if x >= src_bpp else 0
            var b = Int(recon[(y - 1) * stride + x]) if y > 0 else 0
            var c = Int(recon[(y - 1) * stride + x - src_bpp]) if (y > 0 and x >= src_bpp) else 0
            var v = raw
            if ftype == 1:
                v = (raw + a) & 0xFF
            elif ftype == 2:
                v = (raw + b) & 0xFF
            elif ftype == 3:
                v = (raw + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                v = (raw + _paeth(a, b, c)) & 0xFF
            elif ftype != 0:
                raise Error("Unknown PNG scanline filter type")
            recon[out_row + x] = UInt8(v)
    keep(inflated)

    var rgba = BufferRef(width * height * 4)
    var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=rgba.data_addr())
    if src_bpp == 4:
        copy_bytes(rgba.data_addr(), Int(recon.unsafe_ptr()), width * height * 4)
    elif src_bpp == 3:
        for i in range(width * height):
            dst[unsafe_offset=i * 4 + 0] = recon[i * 3 + 0]
            dst[unsafe_offset=i * 4 + 1] = recon[i * 3 + 1]
            dst[unsafe_offset=i * 4 + 2] = recon[i * 3 + 2]
            dst[unsafe_offset=i * 4 + 3] = 255
    elif src_bpp == 1:
        for i in range(width * height):
            var g = recon[i]
            dst[unsafe_offset=i * 4 + 0] = g
            dst[unsafe_offset=i * 4 + 1] = g
            dst[unsafe_offset=i * 4 + 2] = g
            dst[unsafe_offset=i * 4 + 3] = 255
    else:
        for i in range(width * height):
            var g = recon[i * 2]
            var a = recon[i * 2 + 1]
            dst[unsafe_offset=i * 4 + 0] = g
            dst[unsafe_offset=i * 4 + 1] = g
            dst[unsafe_offset=i * 4 + 2] = g
            dst[unsafe_offset=i * 4 + 3] = a
    keep(recon)
    return PngImage(width, height, rgba^)


def read_png_rgba8(path: String) raises -> PngImage:
    var mf = MappedFile(path)
    var img = decode_png_rgba8_mem(mf.data_addr, mf.size)
    keep(mf)
    return img^


def _append_png_chunk(mut bw: BitWriter, tag: String, payload_addr: Int, payload_len: Int):
    bw.write_u32_be(UInt32(payload_len))
    var tag_bytes = tag.as_bytes()
    var crc_buf = List[UInt8](length=4 + payload_len, fill=0)
    for i in range(4):
        crc_buf[i] = tag_bytes[i]
        bw.write_u8(tag_bytes[i])
    if payload_len > 0:
        copy_bytes(Int(crc_buf.unsafe_ptr()) + 4, payload_addr, payload_len)
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=payload_addr)
        for i in range(payload_len):
            bw.write_u8(p[unsafe_offset=i])
    var crc = _crc32_ieee(Int(crc_buf.unsafe_ptr()), len(crc_buf))
    keep(crc_buf)
    bw.write_u32_be(crc)


def write_png_rgba8(path: String, width: Int, height: Int, rgba_addr: Int) raises:
    """Writes a valid lossless RGBA8 PNG (RFC 1950/1951 stored DEFLATE, zero C FFI)."""
    if width <= 0 or height <= 0:
        raise Error("write_png_rgba8 requires positive width and height")
    var stride = width * 4
    var raw_len = height * (stride + 1)
    var scanlines = List[UInt8](length=raw_len, fill=0)
    for y in range(height):
        var drow = y * (stride + 1)
        scanlines[drow] = 0  # Filter None (fast lossless stored block)
        copy_bytes(Int(scanlines.unsafe_ptr()) + drow + 1, rgba_addr + y * stride, stride)
    var adler = _adler32(Int(scanlines.unsafe_ptr()), raw_len)

    # Wrap scanlines into RFC 1950 zlib + RFC 1951 stored DEFLATE blocks (max 65535 bytes/block)
    var num_blocks = (raw_len + 65534) // 65535
    if num_blocks < 1:
        num_blocks = 1
    var zlib_bw = BitWriter(raw_len + num_blocks * 5 + 16)
    zlib_bw.write_u8(0x78)  # CMF: deflate, 32K window
    zlib_bw.write_u8(0x01)  # FLG: FCHECK passes (0x7801 % 31 == 0)
    var off = 0
    while off < raw_len or off == 0:
        var rem = raw_len - off
        var blk = 65535 if rem > 65535 else rem
        var is_last = (off + blk) >= raw_len
        zlib_bw.write_u8(UInt8(1) if is_last else UInt8(0))
        zlib_bw.write_u16_le(UInt16(blk))
        zlib_bw.write_u16_le(UInt16(blk ^ 0xFFFF))
        var sp = scanlines.unsafe_ptr()
        for k in range(blk):
            zlib_bw.write_u8(sp[unsafe_offset=off + k])
        off += blk
        if is_last:
            break
    zlib_bw.write_u32_be(adler)
    keep(scanlines)
    var zbytes = zlib_bw^.into_bytes()

    var ihdr = BitWriter(13)
    ihdr.write_u32_be(UInt32(width))
    ihdr.write_u32_be(UInt32(height))
    ihdr.write_u8(8)  # bit depth
    ihdr.write_u8(6)  # color type RGBA
    ihdr.write_u8(0)  # compression
    ihdr.write_u8(0)  # filter
    ihdr.write_u8(0)  # interlace
    var ihdr_bytes = ihdr^.into_bytes()

    var out = BitWriter(len(zbytes) + 128)
    out.write_u8(0x89)
    out.write_ascii("PNG")
    out.write_u8(0x0D)
    out.write_u8(0x0A)
    out.write_u8(0x1A)
    out.write_u8(0x0A)
    _append_png_chunk(out, "IHDR", Int(ihdr_bytes.unsafe_ptr()), len(ihdr_bytes))
    _append_png_chunk(out, "IDAT", Int(zbytes.unsafe_ptr()), len(zbytes))
    _append_png_chunk(out, "IEND", 0, 0)
    keep(ihdr_bytes)
    keep(zbytes)

    var png_bytes = out^.into_bytes()
    var w = BufferedWriter(path)
    w.write_raw(Int(png_bytes.unsafe_ptr()), len(png_bytes))
    keep(png_bytes)
    w.close()


# ==================== GPU-Ready Binary Mipchain Container (.phxmip) ====================


def write_phxmip_file(
    path: String,
    base_width: Int,
    base_height: Int,
    flags: UInt32,
    ref level_widths: List[Int],
    ref level_heights: List[Int],
    ref level_buffers: List[BufferRef],
) raises:
    """Writes a 64-byte-aligned GPU-ready binary mipmap chain container (`PHXM` v1)."""
    var n = len(level_buffers)
    if n <= 0:
        raise Error("write_phxmip_file requires at least 1 mip level")
    var hdr_total = 32 + n * 16
    var data_off = (hdr_total + 63) & ~63

    var bw = BitWriter(data_off)
    bw.write_ascii("PHXM")
    bw.write_u32_le(1)  # version
    bw.write_u32_le(flags)
    bw.write_u32_le(UInt32(base_width))
    bw.write_u32_le(UInt32(base_height))
    bw.write_u32_le(UInt32(n))
    bw.write_u32_le(UInt32(1) if (flags & 1) != 0 else UInt32(0))  # 1=RGBA8_SRGB, 0=RGBA8_UNORM
    bw.write_u32_le(0)

    var cur_off = data_off
    for i in range(n):
        var sz = level_widths[i] * level_heights[i] * 4
        bw.write_u32_le(UInt32(level_widths[i]))
        bw.write_u32_le(UInt32(level_heights[i]))
        bw.write_u32_le(UInt32(cur_off))
        bw.write_u32_le(UInt32(sz))
        cur_off = (cur_off + sz + 63) & ~63
    while bw.byte_len() < data_off:
        bw.write_u8(0)
    var hbytes = bw^.into_bytes()

    var w = BufferedWriter(path)
    w.write_raw(Int(hbytes.unsafe_ptr()), len(hbytes))
    keep(hbytes)
    var pad_zeros = List[UInt8](length=64, fill=0)
    var pos = data_off
    for i in range(n):
        var sz = level_widths[i] * level_heights[i] * 4
        w.write_raw(level_buffers[i].data_addr(), sz)
        pos += sz
        var next_pos = (pos + 63) & ~63
        if next_pos > pos:
            w.write_raw(Int(pad_zeros.unsafe_ptr()), next_pos - pos)
            pos = next_pos
    keep(pad_zeros)
    w.close()
