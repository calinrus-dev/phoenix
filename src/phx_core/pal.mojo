"""Single C11 FFI boundary (`phx_core.pal`) for Phoenix."""

from std.benchmark import keep
from std.ffi import external_call

comptime PHX_PAL_OK: Int32 = 0
comptime PHX_KDL_CPU: Int32 = 1
comptime PHX_KDL_CUDA: Int32 = 2
comptime PHX_DLPACK_INT: UInt8 = 0
comptime PHX_DLPACK_UINT: UInt8 = 1
comptime PHX_DLPACK_FLOAT: UInt8 = 2

comptime StripJobFn = def(
    UInt32, UInt32, UInt32, OpaquePointer[MutUntrackedOrigin]
) thin abi("C") -> None


@always_inline
def pal_alloc_aligned(byte_size: Int, alignment: Int = 64) -> Int:
    return external_call["phx_alloc_aligned", Int](
        UInt64(byte_size), UInt64(alignment)
    )


@always_inline
def pal_alloc_zeroed(byte_size: Int, alignment: Int = 64) -> Int:
    return external_call["phx_alloc_zeroed", Int](
        UInt64(byte_size), UInt64(alignment)
    )


@always_inline
def pal_free_aligned(addr: Int):
    if addr != 0:
        external_call["phx_free_aligned", NoneType](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=addr)
        )


@always_inline
def pal_time_ns() -> UInt64:
    return external_call["phx_time_ns", UInt64]()


@always_inline
def pal_cpu_count() -> Int:
    return Int(external_call["phx_cpu_count", UInt32]())


@always_inline
def pal_peak_rss_kb() -> UInt64:
    return external_call["phx_peak_rss_kb", UInt64]()


def pal_write_stderr(msg: String):
    var bytes = msg.as_bytes()
    if len(bytes) > 0:
        external_call["phx_write_stderr", NoneType](
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bytes.unsafe_ptr())),
            UInt64(len(bytes)),
        )
        keep(bytes)


def pal_exit(code: Int32):
    external_call["phx_exit", NoneType](code)


@always_inline
def pal_pool_init(max_threads: Int = 0) -> Int32:
    return external_call["phx_pool_init", Int32](UInt32(max_threads))


@always_inline
def pal_pool_dispatch(
    fn_ptr: StripJobFn,
    ctx_addr: Int,
    item_count: Int,
    grain_size: Int,
    requested_threads: Int = 0,
):
    external_call["phx_pool_dispatch", NoneType](
        fn_ptr,
        OpaquePointer[MutUntrackedOrigin](unsafe_from_address=ctx_addr),
        UInt32(item_count),
        UInt32(grain_size),
        UInt32(requested_threads),
    )


@always_inline
def pal_pool_shutdown():
    external_call["phx_pool_shutdown", NoneType]()


@always_inline
def pal_pool_thread_count() -> Int:
    return Int(external_call["phx_pool_thread_count", UInt32]())


@always_inline
def pal_buf_alloc(byte_size: Int, alignment: Int = 64, zero_init: Bool = False) -> Int:
    var z: UInt32 = 1 if zero_init else 0
    return external_call["phx_buf_alloc", Int](
        UInt64(byte_size), UInt64(alignment), z
    )


@always_inline
def pal_buf_retain(handle: Int):
    if handle != 0:
        external_call["phx_buf_retain", NoneType](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=handle)
        )


@always_inline
def pal_buf_release(handle: Int):
    if handle != 0:
        external_call["phx_buf_release", NoneType](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=handle)
        )


@always_inline
def pal_buf_refcount(handle: Int) -> Int64:
    if handle == 0:
        return 0
    return external_call["phx_buf_refcount", Int64](
        OpaquePointer[MutUntrackedOrigin](unsafe_from_address=handle)
    )


@always_inline
def pal_buf_data(handle: Int) -> Int:
    if handle == 0:
        return 0
    return external_call["phx_buf_data", Int](
        OpaquePointer[MutUntrackedOrigin](unsafe_from_address=handle)
    )


@always_inline
def pal_buf_size(handle: Int) -> Int:
    if handle == 0:
        return 0
    return Int(
        external_call["phx_buf_size", UInt64](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=handle)
        )
    )


def _alloc_cstr(text: String) -> Int:
    var bytes = text.as_bytes()
    var n = len(bytes)
    var buf_addr = pal_alloc_aligned(n + 1, 64)
    if buf_addr == 0:
        return 0
    var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf_addr)
    for i in range(n):
        p[unsafe_offset=i] = bytes[i]
    p[unsafe_offset=n] = 0
    return buf_addr


struct MappedFile(Movable):
    """RAII zero-copy mmap file reader with automatic pipe/empty-file fallback."""

    var data_addr: Int
    var size: Int
    var is_mmap: UInt32

    def __init__(out self, path: String) raises:
        self.data_addr = 0
        self.size = 0
        self.is_mmap = 0
        var cpath = _alloc_cstr(path)
        if cpath == 0:
            raise Error("Failed to allocate path buffer")
        var out_data: Int = 0
        var out_size: UInt64 = 0
        var out_mmap: UInt32 = 0
        var rc = external_call["phx_file_read_open", Int32](
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=cpath),
            Pointer(to=out_data),
            Pointer(to=out_size),
            Pointer(to=out_mmap),
        )
        pal_free_aligned(cpath)
        if rc != PHX_PAL_OK:
            raise Error("Failed to open input file: " + path)
        self.data_addr = out_data
        self.size = Int(out_size)
        self.is_mmap = out_mmap

    def __init__(out self, *, deinit move: Self):
        self.data_addr = move.data_addr
        self.size = move.size
        self.is_mmap = move.is_mmap

    def __deinit__(deinit self):
        if self.data_addr != 0:
            external_call["phx_file_read_close", NoneType](
                Pointer[UInt8, MutUntrackedOrigin](
                    unsafe_from_address=self.data_addr
                ),
                UInt64(self.size),
                self.is_mmap,
            )

    @always_inline
    def ptr(self) -> Pointer[UInt8, ImmutAnyOrigin]:
        return Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=self.data_addr
        )


def pal_file_write_all(path: String, data_addr: Int, size: Int) raises:
    var cpath = _alloc_cstr(path)
    if cpath == 0:
        raise Error("Failed to allocate path buffer")
    var rc = external_call["phx_file_write_all", Int32](
        Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=cpath),
        Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr),
        UInt64(size),
    )
    pal_free_aligned(cpath)
    if rc != PHX_PAL_OK:
        raise Error("Failed to write output file: " + path)


struct BufferedWriter(Movable):
    """RAII 4 MiB buffered file writer for constant-RAM multi-frame streaming."""

    var handle: Int

    def __init__(out self, path: String) raises:
        var cpath = _alloc_cstr(path)
        if cpath == 0:
            raise Error("Failed to allocate path buffer")
        var h = external_call["phx_writer_open", Int](
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=cpath)
        )
        pal_free_aligned(cpath)
        if h == 0:
            raise Error("Failed to open output file for writing: " + path)
        self.handle = h

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle

    def write_raw(self, data_addr: Int, byte_len: Int) raises:
        if byte_len <= 0:
            return
        var rc = external_call["phx_writer_write", Int32](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=self.handle),
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr),
            UInt64(byte_len),
        )
        if rc != PHX_PAL_OK:
            raise Error("Buffered write failed")

    def write_string(self, text: String) raises:
        var bytes = text.as_bytes()
        if len(bytes) == 0:
            return
        var addr = Int(bytes.unsafe_ptr())
        self.write_raw(addr, len(bytes))
        keep(bytes)

    def flush(self) raises:
        if self.handle == 0:
            return
        var rc = external_call["phx_writer_flush", Int32](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=self.handle)
        )
        if rc != PHX_PAL_OK:
            raise Error("Buffered flush failed")

    def close(mut self) raises:
        if self.handle == 0:
            return
        var h = self.handle
        self.handle = 0
        var rc = external_call["phx_writer_close", Int32](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=h)
        )
        if rc != PHX_PAL_OK:
            raise Error("Buffered close failed")

    def __deinit__(deinit self):
        if self.handle != 0:
            _ = external_call["phx_writer_close", Int32](
                OpaquePointer[MutUntrackedOrigin](
                    unsafe_from_address=self.handle
                )
            )


def pal_dlpack_export_plane(
    buf_handle: Int,
    byte_offset: Int,
    device_type: Int32,
    device_id: Int32,
    dtype_code: UInt8,
    dtype_bits: UInt8,
    ndim: Int32,
    shape_addr: Int,
    strides_addr: Int,
    flags: UInt64 = 0,
) -> Int:
    return external_call["phx_dlpack_export_plane", Int](
        OpaquePointer[MutUntrackedOrigin](unsafe_from_address=buf_handle),
        UInt64(byte_offset),
        device_type,
        device_id,
        dtype_code,
        dtype_bits,
        ndim,
        Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=shape_addr),
        Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=strides_addr),
        flags,
    )


def pal_dlpack_release(dlpack_addr: Int):
    if dlpack_addr != 0:
        external_call["phx_dlpack_consume_and_release", NoneType](
            OpaquePointer[MutUntrackedOrigin](unsafe_from_address=dlpack_addr)
        )
