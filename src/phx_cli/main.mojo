"""Phoenix CLI entrypoint (`phoenix probe | run | remux | validate | graph | bench`)."""

from std.sys import argv
from phx_core import pal_exit, pal_pool_shutdown, pal_write_stderr
from phx_cli.commands import (
    cmd_bench,
    cmd_graph,
    cmd_probe,
    cmd_run_inline,
    cmd_run_script,
)
from phx_cli.container_cmds import cmd_remux, cmd_validate


def print_help():
    print("Phoenix 0.2.0 — Clean-room data-oriented multimedia engine in Mojo 1.2")
    print("")
    print("Usage:")
    print("  phoenix probe <file> [--json] [--boxes]")
    print("  phoenix validate <file>")
    print("  phoenix remux <input> -o <output> [--track ID] [--trim START..END]")
    print('  phoenix run <input> -p "<expr>" [-o <output>] [--explain] [--dry-run] [--threads N]')
    print("  phoenix run <pipeline.phx> [--explain] [--dry-run] [--threads N]")
    print('  phoenix graph (<pipeline.phx> | -p "<expr>") [--size WxH] [--dot]')
    print("  phoenix bench [--threads N] [--frames N]")
    print("")
    print("Examples:")
    print("  phoenix probe clip.mp4 --boxes")
    print("  phoenix validate clip.mp4")
    print("  phoenix remux clip.mp4 -o web_faststart.mp4 --trim 1.0..5.0")
    print("  phoenix remux av1.ivf -o av1.mp4")
    print('  phoenix run in.y4m -o out.y4m -p "crop(x=160,y=90,w=1600,h=900) |> to_rgb(matrix=bt709,range=limited) |> grade(gain=1.15,gamma=0.92) |> scale(960x540,filter=lanczos3) |> to_yuv420(matrix=bt709,range=limited)" --explain')


def _dispatch() raises:
    var args = argv()
    var argc = len(args)
    if argc < 2:
        print_help()
        return

    var cmd = String(args[1])
    if cmd == "--help" or cmd == "-h" or cmd == "help":
        print_help()
        return

    if cmd == "--version" or cmd == "-V":
        print("phoenix 0.2.0 (Mojo 1.2)")
        return

    if cmd == "probe":
        if argc < 3:
            raise Error("phoenix probe requires an input file path")
        var path = String(args[2])
        var as_json = False
        var show_boxes = False
        for i in range(3, argc):
            var a = String(args[i])
            if a == "--json":
                as_json = True
            elif a == "--boxes":
                show_boxes = True
            else:
                raise Error("Unknown flag for phoenix probe: " + a)
        cmd_probe(path, as_json, show_boxes)
        return

    if cmd == "validate":
        if argc < 3:
            raise Error("phoenix validate requires an input file path")
        cmd_validate(String(args[2]))
        return

    if cmd == "remux":
        if argc < 3:
            raise Error("phoenix remux requires an input file path and -o <output>")
        var in_path = String(args[2])
        var out_path = String("")
        var track_id: Int = 0
        var trim_spec = String("")
        var i = 3
        while i < argc:
            var a = String(args[i])
            if (a == "-o" or a == "--output") and i + 1 < argc:
                out_path = String(args[i + 1])
                i += 2
            elif a == "--track" and i + 1 < argc:
                track_id = Int(String(args[i + 1]))
                i += 2
            elif a == "--trim" and i + 1 < argc:
                trim_spec = String(args[i + 1])
                i += 2
            else:
                raise Error("Unknown flag for phoenix remux: " + a)
        cmd_remux(in_path, out_path, track_id, trim_spec)
        return

    if cmd == "run":
        if argc < 3:
            raise Error("phoenix run requires an input file or .phx script")
        var input_arg = String(args[2])
        var out_path = String("")
        var pipe_expr = String("")
        var explain = False
        var dry_run = False
        var threads = 0
        var i = 3
        while i < argc:
            var a = String(args[i])
            if (a == "-p" or a == "--pipe") and i + 1 < argc:
                pipe_expr = String(args[i + 1])
                i += 2
            elif (a == "-o" or a == "--output") and i + 1 < argc:
                out_path = String(args[i + 1])
                i += 2
            elif (a == "-t" or a == "--threads") and i + 1 < argc:
                threads = Int(String(args[i + 1]))
                i += 2
            elif a == "--explain":
                explain = True
                i += 1
            elif a == "--dry-run":
                dry_run = True
                i += 1
            else:
                raise Error("Unknown flag for phoenix run: " + a)

        if input_arg.endswith(".phx") and pipe_expr.byte_length() == 0:
            cmd_run_script(input_arg, explain, dry_run, threads)
        else:
            if pipe_expr.byte_length() == 0:
                raise Error("phoenix run requires -p/--pipe expression (or a .phx script file)")
            cmd_run_inline(input_arg, out_path, pipe_expr, explain, dry_run, threads)
        return

    if cmd == "graph":
        if argc < 3:
            raise Error("phoenix graph requires a .phx file or -p '<expr>'")
        var is_inline = False
        var target = String("")
        var width = 1920
        var height = 1080
        var dot = False
        var i = 2
        while i < argc:
            var a = String(args[i])
            if (a == "-p" or a == "--pipe") and i + 1 < argc:
                is_inline = True
                target = String(args[i + 1])
                i += 2
            elif a == "--size" and i + 1 < argc:
                var sz = String(args[i + 1]).split("x")
                if len(sz) == 2:
                    width = Int(String(sz[0]))
                    height = Int(String(sz[1]))
                i += 2
            elif a == "--dot":
                dot = True
                i += 1
            else:
                target = a
                i += 1
        cmd_graph(target, is_inline, width, height, dot)
        return

    if cmd == "bench":
        var threads = 0
        var frames = 30
        var i = 2
        while i < argc:
            var a = String(args[i])
            if (a == "-t" or a == "--threads") and i + 1 < argc:
                threads = Int(String(args[i + 1]))
                i += 2
            elif (a == "-n" or a == "--frames") and i + 1 < argc:
                frames = Int(String(args[i + 1]))
                i += 2
            else:
                raise Error("Unknown flag for phoenix bench: " + a)
        cmd_bench(threads, frames)
        return

    raise Error("Unknown subcommand '" + cmd + "' (run `phoenix --help`)")


def main():
    try:
        _dispatch()
        pal_pool_shutdown()
    except e:
        pal_write_stderr("error: " + String(e) + "\n")
        pal_exit(1)
