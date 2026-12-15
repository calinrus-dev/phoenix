"""Atomic refcounted Copy-on-Write 64B-aligned buffers and generic frame/packet SideData."""

from .pal import (
    pal_buf_alloc,
    pal_buf_data,
    pal_buf_refcount,
    pal_buf_release,
    pal_buf_retain,
    pal_buf_size,
)

comptime SIDEDATA_ICC_PROFILE: Int32 = 1
comptime SIDEDATA_HDR10_METADATA: Int32 = 2
comptime SIDEDATA_C2PA_MANIFEST: Int32 = 3
comptime SIDEDATA_CUSTOM: Int32 = 4


@always_inline
def copy_bytes(dst_addr: Int, src_addr: Int, count: Int):
    """SIMD-accelerated non-overlapping raw byte copy (32 bytes/iter + scalar tail)."""
    if count <= 0:
        return
    var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=dst_addr)
    var src = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=src_addr)
    var i = 0
    while i + 32 <= count:
        var v = src.unsafe_offset(i).unsafe_load[width=32]()
        dst.unsafe_offset(i).unsafe_store[width=32](v)
        i += 32
    while i < count:
        dst[unsafe_offset=i] = src[unsafe_offset=i]
        i += 1


struct BufferRef(Copyable, Movable):
    """Atomic-refcounted 64B-aligned buffer supporting zero-copy sharing and CoW mutation."""

    var handle: Int

    def __init__(out self):
        self.handle = 0

    def __init__(out self, byte_size: Int, alignment: Int = 64, zero_init: Bool = False) raises:
        var h = pal_buf_alloc(byte_size, alignment, zero_init)
        if h == 0:
            raise Error("Failed to allocate aligned BufferRef")
        self.handle = h

    def __init__(out self, *, copy: Self):
        self.handle = copy.handle
        pal_buf_retain(self.handle)

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle

    def __deinit__(deinit self):
        pal_buf_release(self.handle)

    @always_inline
    def is_valid(self) -> Bool:
        return self.handle != 0

    @always_inline
    def refcount(self) -> Int64:
        return pal_buf_refcount(self.handle)

    @always_inline
    def is_unique(self) -> Bool:
        return self.handle != 0 and pal_buf_refcount(self.handle) == 1

    @always_inline
    def byte_len(self) -> Int:
        return pal_buf_size(self.handle)

    @always_inline
    def data_addr(self) -> Int:
        return pal_buf_data(self.handle)

    @always_inline
    def read_ptr(self) -> Pointer[UInt8, ImmutAnyOrigin]:
        return Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=pal_buf_data(self.handle)
        )

    @always_inline
    def write_ptr(self) -> Pointer[UInt8, MutUntrackedOrigin]:
        return Pointer[UInt8, MutUntrackedOrigin](
            unsafe_from_address=pal_buf_data(self.handle)
        )

    def make_unique(mut self) raises:
        """Performs Copy-on-Write clone only if shared (`refcount > 1`)."""
        if self.handle == 0 or self.is_unique():
            return
        var n = self.byte_len()
        var fresh = BufferRef(n, 64, False)
        var src = self.read_ptr()
        var dst = fresh.write_ptr()
        for i in range(n):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
        self = fresh^


struct SideData(Copyable, Movable):
    """Generic refcounted binary side-data bag (ICC profiles, HDR10+, C2PA manifests)."""

    var kind: Int32
    var tag: String
    var payload: BufferRef

    def __init__(out self, kind: Int32, tag: String, var payload: BufferRef):
        self.kind = kind
        self.tag = tag
        self.payload = payload^

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.tag = copy.tag
        self.payload = copy.payload.copy()

    def __init__(out self, *, deinit move: Self):
        self.kind = move.kind
        self.tag = move.tag^
        self.payload = move.payload^
