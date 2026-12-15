"""Parser for Phoenix inline `|>` pipeline expressions and declarative `.phx` DAG scripts."""

from phx_core import (
    MATRIX_BT2020,
    MATRIX_BT601,
    MATRIX_BT709,
    PIX_RGB24,
    PIX_RGBA,
    PIX_YUV420P,
    RANGE_FULL,
    RANGE_LIMITED,
)
from phx_dsp import FILTER_BILINEAR, FILTER_LANCZOS3
from .ir import (
    OP_CLAMP,
    OP_CROP,
    OP_EQ_HIGHSHELF,
    OP_EQ_LOWSHELF,
    OP_EQ_PEAK,
    OP_GAIN,
    OP_GRADE,
    OP_MEASURE_LUFS,
    OP_SCALE,
    OP_TO_DEVICE,
    OP_TO_HOST,
    OP_TO_RGB,
    OP_TO_YUV420,
    OP_WIDTH,
    OutputBranch,
    PipelineOp,
)


def _trim(s: String) -> String:
    return String(s.strip())


def _parse_int(s: String) raises -> Int:
    var t = _trim(s)
    if t.byte_length() == 0:
        raise Error("Expected integer value")
    return Int(t)


def _parse_float(s: String) raises -> Float64:
    var t = _trim(s)
    if t.byte_length() == 0:
        raise Error("Expected numeric value")
    return Float64(t)


def _strip_quotes(s: String) -> String:
    var t = _trim(s)
    var bytes = t.as_bytes()
    if len(bytes) >= 2 and (
        (bytes[0] == 34 and bytes[len(bytes) - 1] == 34)
        or (bytes[0] == 39 and bytes[len(bytes) - 1] == 39)
    ):
        return String(t[byte=1 : len(bytes) - 1])
    return t


def _split_top_level(s: String, sep: String) -> List[String]:
    """Splits `s` on `sep` only outside parentheses and quotes."""
    var out = List[String]()
    var bytes = s.as_bytes()
    var sb = sep.as_bytes()
    var slen = len(sb)
    var n = len(bytes)
    var depth = 0
    var in_quote = False
    var start = 0
    var i = 0
    while i < n:
        var ch = bytes[i]
        if ch == 34:
            in_quote = not in_quote
        elif not in_quote:
            if ch == 40:
                depth += 1
            elif ch == 41 and depth > 0:
                depth -= 1
            elif depth == 0 and i + slen <= n:
                var matched = True
                for k in range(slen):
                    if bytes[i + k] != sb[k]:
                        matched = False
                        break
                if matched:
                    out.append(String(s[byte=start:i]))
                    i += slen
                    start = i
                    continue
        i += 1
    out.append(String(s[byte=start:n]))
    return out^


def _parse_matrix(val: String) raises -> Int32:
    var v = _trim(val).lower()
    if v == "bt601":
        return MATRIX_BT601
    if v == "bt709":
        return MATRIX_BT709
    if v == "bt2020":
        return MATRIX_BT2020
    raise Error("Unknown color matrix '" + v + "' (expected bt601, bt709, or bt2020)")


def _parse_range(val: String) raises -> Int32:
    var v = _trim(val).lower()
    if v == "limited" or v == "tv":
        return RANGE_LIMITED
    if v == "full" or v == "pc":
        return RANGE_FULL
    raise Error("Unknown color range '" + v + "' (expected limited or full)")


def _parse_filter(val: String) raises -> Int32:
    var v = _trim(val).lower()
    if v == "bilinear":
        return FILTER_BILINEAR
    if v == "lanczos3" or v == "lanczos":
        return FILTER_LANCZOS3
    raise Error("Unknown scale filter '" + v + "' (expected bilinear or lanczos3)")


def _parse_single_op(raw_stage: String) raises -> PipelineOp:
    var stage = _trim(raw_stage)
    var bytes = stage.as_bytes()
    var n = len(bytes)
    var lp = -1
    for i in range(n):
        if bytes[i] == 40:  # '('
            lp = i
            break
    var name: String
    var args_str = String("")
    if lp >= 0:
        if bytes[n - 1] != 41:  # ')'
            raise Error("Missing closing ')' in stage: " + stage)
        name = _trim(String(stage[byte=0:lp])).lower()
        args_str = _trim(String(stage[byte=lp + 1 : n - 1]))
    else:
        name = stage.lower()

    var args = List[String]()
    if args_str.byte_length() > 0:
        args = _split_top_level(args_str, ",")

    if name == "crop":
        var op = PipelineOp(OP_CROP, "crop")
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error("crop() expects named arguments x=, y=, w=, h=")
            var k = _trim(kv[0]).lower()
            var v = _parse_int(kv[1])
            if k == "x":
                op.i0 = v
            elif k == "y":
                op.i1 = v
            elif k == "w":
                op.i2 = v
            elif k == "h":
                op.i3 = v
            else:
                raise Error("Unknown argument '" + k + "' in crop()")
        return op^

    if name == "to_rgb" or name == "to_rgba":
        var op = PipelineOp(OP_TO_RGB, name)
        op.target_pix_fmt = PIX_RGBA if name == "to_rgba" else PIX_RGB24
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error(name + "() expects key=value arguments (matrix=, range=)")
            var k = _trim(kv[0]).lower()
            if k == "matrix":
                op.matrix = _parse_matrix(kv[1])
            elif k == "range":
                op.color_range = _parse_range(kv[1])
            elif k == "format":
                var fv = _trim(kv[1]).lower()
                op.target_pix_fmt = PIX_RGBA if fv == "rgba" else PIX_RGB24
            else:
                raise Error("Unknown argument '" + k + "' in " + name + "()")
        return op^

    if name == "grade":
        var op = PipelineOp(OP_GRADE, "grade")
        op.f0 = 1.0  # gain
        op.f1 = 0.0  # bias
        op.f2 = 1.0  # contrast
        op.f3 = 1.0  # gamma
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error("grade() expects named arguments (gain=, bias=, contrast=, gamma=)")
            var k = _trim(kv[0]).lower()
            var v = _parse_float(kv[1])
            if k == "gain":
                op.f0 = v
            elif k == "bias":
                op.f1 = v
            elif k == "contrast":
                op.f2 = v
            elif k == "gamma":
                op.f3 = v
            else:
                raise Error("Unknown argument '" + k + "' in grade()")
        return op^

    if name == "clamp":
        var op = PipelineOp(OP_CLAMP, "clamp")
        op.f0 = 0.0
        op.f1 = 1.0
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error("clamp() expects min=, max=")
            var k = _trim(kv[0]).lower()
            if k == "min":
                op.f0 = _parse_float(kv[1])
            elif k == "max":
                op.f1 = _parse_float(kv[1])
            else:
                raise Error("Unknown argument '" + k + "' in clamp()")
        return op^

    if name == "scale":
        var op = PipelineOp(OP_SCALE, "scale")
        op.filter_kind = FILTER_BILINEAR
        for i in range(len(args)):
            var arg = _trim(args[i])
            var kv = _split_top_level(arg, "=")
            if len(kv) == 1:
                # Shorthand WxH dimension token, e.g. 1920x1080
                var dims = _split_top_level(arg.lower(), "x")
                if len(dims) != 2:
                    raise Error("scale() positional size must be WxH (e.g. 1280x720)")
                op.i0 = _parse_int(dims[0])
                op.i1 = _parse_int(dims[1])
            elif len(kv) == 2:
                var k = _trim(kv[0]).lower()
                if k == "w" or k == "width":
                    op.i0 = _parse_int(kv[1])
                elif k == "h" or k == "height":
                    op.i1 = _parse_int(kv[1])
                elif k == "filter":
                    op.filter_kind = _parse_filter(kv[1])
                else:
                    raise Error("Unknown argument '" + k + "' in scale()")
        if op.i0 <= 0 or op.i1 <= 0:
            raise Error("scale() requires positive output width and height")
        return op^

    if name == "to_yuv420":
        var op = PipelineOp(OP_TO_YUV420, "to_yuv420")
        op.target_pix_fmt = PIX_YUV420P
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error("to_yuv420() expects matrix=, range=")
            var k = _trim(kv[0]).lower()
            if k == "matrix":
                op.matrix = _parse_matrix(kv[1])
            elif k == "range":
                op.color_range = _parse_range(kv[1])
            else:
                raise Error("Unknown argument '" + k + "' in to_yuv420()")
        return op^

    if name == "to_device":
        return PipelineOp(OP_TO_DEVICE, "to_device")

    if name == "to_host":
        return PipelineOp(OP_TO_HOST, "to_host")

    if name == "gain":
        var op = PipelineOp(OP_GAIN, "gain")
        op.f0 = 0.0
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error("gain() expects db=")
            var k = _trim(kv[0]).lower()
            if k == "db":
                op.f0 = _parse_float(kv[1])
            else:
                raise Error("Unknown argument '" + k + "' in gain()")
        return op^

    if name == "eq_lowshelf" or name == "eq_peak" or name == "eq_highshelf":
        var kind = OP_EQ_LOWSHELF
        if name == "eq_peak":
            kind = OP_EQ_PEAK
        elif name == "eq_highshelf":
            kind = OP_EQ_HIGHSHELF
        var op = PipelineOp(kind, name)
        op.f0 = 1000.0  # freq
        op.f1 = 0.0  # gain_db
        op.f2 = 0.70710678  # q
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error(name + "() expects freq=, gain_db=, q=")
            var k = _trim(kv[0]).lower()
            if k == "freq" or k == "f":
                op.f0 = _parse_float(kv[1])
            elif k == "gain_db" or k == "gain" or k == "db":
                op.f1 = _parse_float(kv[1])
            elif k == "q":
                op.f2 = _parse_float(kv[1])
            else:
                raise Error("Unknown argument '" + k + "' in " + name + "()")
        return op^

    if name == "width":
        var op = PipelineOp(OP_WIDTH, "width")
        op.f0 = 1.0
        for i in range(len(args)):
            var kv = _split_top_level(args[i], "=")
            if len(kv) != 2:
                raise Error("width() expects amount=")
            var k = _trim(kv[0]).lower()
            if k == "amount" or k == "w":
                op.f0 = _parse_float(kv[1])
            else:
                raise Error("Unknown argument '" + k + "' in width()")
        return op^

    if name == "measure_lufs":
        return PipelineOp(OP_MEASURE_LUFS, "measure_lufs")

    raise Error("Unknown pipeline stage '" + name + "'")


def parse_pipe_expr(expr: String) raises -> List[PipelineOp]:
    """Parses a `|>` separated Phoenix pipeline expression strictly left-to-right."""
    var parts = _split_top_level(expr, "|>")
    var ops = List[PipelineOp]()
    for i in range(len(parts)):
        var piece = _trim(parts[i])
        if piece.byte_length() == 0:
            continue
        ops.append(_parse_single_op(piece))
    if len(ops) == 0:
        raise Error("Empty pipeline expression")
    return ops^


struct _VarBinding(Copyable, Movable):
    var name: String
    var input_path: String
    var ops: List[PipelineOp]

    def __init__(out self, name: String, input_path: String, var ops: List[PipelineOp]):
        self.name = name
        self.input_path = input_path
        self.ops = ops^


def _extract_call_arg(stage: String, expected_fn: String) raises -> String:
    var t = _trim(stage)
    var prefix = expected_fn + "("
    if not t.startswith(prefix) or not t.endswith(")"):
        raise Error("Expected " + expected_fn + "(...) call, got: " + t)
    var nb = len(t.as_bytes())
    var pb = len(prefix.as_bytes())
    return _strip_quotes(String(t[byte=pb : nb - 1]))


def parse_phx_script(source: String) raises -> List[OutputBranch]:
    """Parses a declarative `.phx` DAG script with `in`, `let`, and `out` bindings."""
    var lines = source.split("\n")
    var stmts = List[String]()
    var cur = String("")
    for i in range(len(lines)):
        var raw = String(lines[i])
        # Strip '#' comments
        var hash_split = _split_top_level(raw, "#")
        var line = _trim(hash_split[0])
        if line.byte_length() == 0:
            continue
        if line.startswith("in ") or line.startswith("let ") or line.startswith("out "):
            if cur.byte_length() > 0:
                stmts.append(cur)
            cur = line
        else:
            cur = cur + " " + line
    if cur.byte_length() > 0:
        stmts.append(cur)

    var bindings = List[_VarBinding]()
    var branches = List[OutputBranch]()

    def find_binding(ref bs: List[_VarBinding], name: String) -> Int:
        for idx in range(len(bs)):
            if bs[idx].name == name:
                return idx
        return -1

    for i in range(len(stmts)):
        var stmt = stmts[i]
        var eq_parts = _split_top_level(stmt, "=")
        if len(eq_parts) < 2:
            raise Error("Malformed .phx statement (missing '='): " + stmt)
        var lhs = _trim(eq_parts[0])
        # Rejoin rhs if '=' appeared inside op args like gain=1.1
        var rhs = String("")
        for k in range(1, len(eq_parts)):
            if k > 1:
                rhs += "="
            rhs += eq_parts[k]
        rhs = _trim(rhs)

        var lhs_toks = lhs.split(" ")
        if len(lhs_toks) < 2:
            raise Error("Expected 'in|let|out <name> = ...', got: " + lhs)
        var kw = _trim(String(lhs_toks[0]))
        var var_name = _trim(String(lhs_toks[len(lhs_toks) - 1]))

        if kw == "in":
            var fpath = _extract_call_arg(rhs, "file")
            bindings.append(_VarBinding(var_name, fpath, List[PipelineOp]()))
        elif kw == "let" or kw == "out":
            var chain = _split_top_level(rhs, "|>")
            if len(chain) == 0:
                raise Error("Empty pipeline rhs in statement: " + stmt)
            var base_name = _trim(chain[0])
            var b_idx = find_binding(bindings, base_name)
            if b_idx < 0:
                raise Error("Undefined stream binding '" + base_name + "' in .phx script")

            var acc_ops = bindings[b_idx].ops.copy()
            var in_path = bindings[b_idx].input_path
            var out_path = String("")
            var end_idx = len(chain)

            if kw == "out":
                var last_stage = _trim(chain[len(chain) - 1])
                if last_stage.startswith("write("):
                    out_path = _extract_call_arg(last_stage, "write")
                    end_idx = len(chain) - 1

            for k in range(1, end_idx):
                var piece = _trim(chain[k])
                if piece.byte_length() > 0:
                    acc_ops.append(_parse_single_op(piece))

            if kw == "let":
                bindings.append(_VarBinding(var_name, in_path, acc_ops^))
            else:
                branches.append(OutputBranch(var_name, in_path, out_path, acc_ops^))
        else:
            raise Error("Unknown .phx keyword '" + kw + "'")

    if len(branches) == 0:
        raise Error(".phx script must declare at least one `out` stream")
    return branches^
