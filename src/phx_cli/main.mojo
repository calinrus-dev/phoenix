"""Phoenix CLI entrypoint (`phoenix probe | validate | remux | transcode | run | graph | devices | bench`)."""

from std.sys import argv
from phx_core import pal_exit, pal_gpu_shutdown, pal_pool_shutdown, pal_vk_shutdown, pal_write_stderr
from phx_cli.acoustic_cmd import cmd_acoustic_bake
from phx_cli.bench_cmd import cmd_bench
from phx_cli.commands import (
    cmd_graph,
    cmd_probe,
    cmd_run_inline,
    cmd_run_script,
)
from phx_cli.container_cmds import cmd_remux, cmd_validate
from phx_cli.mipgen_cmd import cmd_mipgen
from phx_cli.record_cmd import cmd_record
from phx_cli.transcode_cmd import cmd_devices, cmd_transcode


def print_help():
    print("Phoenix 0.4.0 — Clean-room data-oriented multimedia engine in Mojo 1.2")
    print("")
    print("Usage:")
    print("  phoenix devices [--json]")
    print("  phoenix probe <file> [--json] [--boxes]")
    print("  phoenix validate <file>")
    print("  phoenix remux <input> -o <output> [--track ID] [--trim START..END]")
    print(
        '  phoenix transcode <input> -o <output> [--vcodec av1|h264|h264_nvenc|hevc_nvenc]'
        ' [--acodec opus|flac|copy|none] [--preset N] [--crf N] [--bitrate 2000k] [--abitrate 128k] [-p "<expr>"] [--gpu] [-t N]'
    )
    print(
        "  phoenix record [--input -|<pipe>] --width W --height H --fps FPS --pix-fmt rgba8|bgra8|rgb24|nv12"
        " [--vcodec h264|av1|h264_nvenc|hevc_nvenc] [--gpu] [--hw] [--audio-in <pipe>] -o <out.mp4>"
    )
    print(
        "  phoenix mipgen <input.png|raw> -o <prefix|out.phxmip> [--format png|phxmip|both]"
        " [--filter lanczos3|bilinear] [--normal-map] [--premultiply-alpha] [--levels N] [--size WxH] [-t N]"
    )
    print(
        "  phoenix acoustic-bake -o <ir.wav> [--dims 2d|3d] [--grid WxH[xD]] [--dx M] [--sr HZ]"
        " [--duration SEC] [--src X,Y[,Z]] [--dst X,Y[,Z]] [--wall-absorb A] [--obstacle X0,Y0,X1,Y1] [--gpu]"
    )
    print(
        '  phoenix run <input> -p "<expr>" [-o <output>] [--gpu] [--explain] [--dry-run] [--threads N]'
    )
    print("  phoenix run <pipeline.phx> [--explain] [--dry-run] [--threads N]")
    print('  phoenix graph (<pipeline.phx> | -p "<expr>") [--size WxH] [--dot]')
    print("  phoenix bench [--threads N] [--frames N] [--gpu]")
    print("")
    print("Examples:")
    print("  phoenix devices")
    print("  phoenix transcode clip.mp4 -o av1_720p.mp4 --vcodec av1 --preset 8 --crf 30 --gpu \\")
    print('    -p "to_rgb(matrix=bt709,range=limited) |> scale(1280x720,filter=lanczos3) |> grade(gain=1.08,gamma=1.05) |> to_yuv420(matrix=bt709,range=limited)"')
    print("  phoenix transcode song.wav -o song_opus.mp4 --acodec opus --abitrate 128k")
    print("  phoenix remux clip.mp4 -o web_faststart.mp4 --trim 1.0..5.0")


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
        print("phoenix 0.4.0 (Mojo 1.2)")
        return

    if cmd == "devices":
        var as_json = False
        for i in range(2, argc):
            var a = String(args[i])
            if a == "--json":
                as_json = True
            else:
                raise Error("Unknown flag for phoenix devices: " + a)
        cmd_devices(as_json)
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

    if cmd == "transcode":
        if argc < 3:
            raise Error("phoenix transcode requires an input file path and -o <output>")
        var in_path = String(args[2])
        var out_path = String("")
        var vcodec = String("")
        var acodec = String("")
        var pipe_expr = String("")
        var use_gpu = False
        var preset = 8
        var crf = 32
        var bitrate_spec = String("2000k")
        var abitrate_spec = String("128k")
        var keyint = 0
        var threads = 0
        var max_frames = 0
        var i = 3
        while i < argc:
            var a = String(args[i])
            if (a == "-o" or a == "--output") and i + 1 < argc:
                out_path = String(args[i + 1])
                i += 2
            elif a == "--vcodec" and i + 1 < argc:
                vcodec = String(args[i + 1])
                i += 2
            elif a == "--acodec" and i + 1 < argc:
                acodec = String(args[i + 1])
                i += 2
            elif (a == "-p" or a == "--pipe") and i + 1 < argc:
                pipe_expr = String(args[i + 1])
                i += 2
            elif a == "--gpu":
                use_gpu = True
                i += 1
            elif a == "--preset" and i + 1 < argc:
                preset = Int(String(args[i + 1]))
                i += 2
            elif a == "--crf" and i + 1 < argc:
                crf = Int(String(args[i + 1]))
                i += 2
            elif a == "--bitrate" and i + 1 < argc:
                bitrate_spec = String(args[i + 1])
                i += 2
            elif a == "--abitrate" and i + 1 < argc:
                abitrate_spec = String(args[i + 1])
                i += 2
            elif a == "--keyint" and i + 1 < argc:
                keyint = Int(String(args[i + 1]))
                i += 2
            elif (a == "-t" or a == "--threads") and i + 1 < argc:
                threads = Int(String(args[i + 1]))
                i += 2
            elif a == "--max-frames" and i + 1 < argc:
                max_frames = Int(String(args[i + 1]))
                i += 2
            else:
                raise Error("Unknown flag for phoenix transcode: " + a)
        cmd_transcode(
            in_path,
            out_path,
            vcodec,
            acodec,
            pipe_expr,
            use_gpu,
            preset,
            crf,
            bitrate_spec,
            abitrate_spec,
            keyint,
            threads,
            max_frames,
        )
        return

    if cmd == "record":
        var in_path = String("-")
        var out_path = String("")
        var width = 0
        var height = 0
        var fps_spec = String("30")
        var pix_fmt = String("rgba8")
        var vcodec = String("")
        var use_gpu = False
        var use_hw = False
        var crf = 32
        var bitrate_spec = String("4000k")
        var preset = 8
        var keyint = 0
        var threads = 0
        var audio_in_path = String("")
        var audio_fmt = String("f32")
        var audio_rate = 48000
        var audio_ch = 2
        var abitrate_spec = String("128k")
        var max_frames = 0
        var i = 2
        while i < argc:
            var a = String(args[i])
            if (a == "-i" or a == "--input") and i + 1 < argc:
                in_path = String(args[i + 1])
                i += 2
            elif (a == "-o" or a == "--output") and i + 1 < argc:
                out_path = String(args[i + 1])
                i += 2
            elif (a == "-w" or a == "--width") and i + 1 < argc:
                width = Int(String(args[i + 1]))
                i += 2
            elif (a == "-h" or a == "--height") and i + 1 < argc:
                height = Int(String(args[i + 1]))
                i += 2
            elif a == "--fps" and i + 1 < argc:
                fps_spec = String(args[i + 1])
                i += 2
            elif a == "--pix-fmt" and i + 1 < argc:
                pix_fmt = String(args[i + 1])
                i += 2
            elif a == "--vcodec" and i + 1 < argc:
                vcodec = String(args[i + 1])
                i += 2
            elif a == "--gpu":
                use_gpu = True
                i += 1
            elif a == "--hw":
                use_hw = True
                i += 1
            elif a == "--crf" and i + 1 < argc:
                crf = Int(String(args[i + 1]))
                i += 2
            elif a == "--bitrate" and i + 1 < argc:
                bitrate_spec = String(args[i + 1])
                i += 2
            elif a == "--preset" and i + 1 < argc:
                preset = Int(String(args[i + 1]))
                i += 2
            elif a == "--keyint" and i + 1 < argc:
                keyint = Int(String(args[i + 1]))
                i += 2
            elif (a == "-t" or a == "--threads") and i + 1 < argc:
                threads = Int(String(args[i + 1]))
                i += 2
            elif a == "--audio-in" and i + 1 < argc:
                audio_in_path = String(args[i + 1])
                i += 2
            elif a == "--audio-fmt" and i + 1 < argc:
                audio_fmt = String(args[i + 1])
                i += 2
            elif a == "--audio-rate" and i + 1 < argc:
                audio_rate = Int(String(args[i + 1]))
                i += 2
            elif a == "--audio-ch" and i + 1 < argc:
                audio_ch = Int(String(args[i + 1]))
                i += 2
            elif a == "--abitrate" and i + 1 < argc:
                abitrate_spec = String(args[i + 1])
                i += 2
            elif a == "--max-frames" and i + 1 < argc:
                max_frames = Int(String(args[i + 1]))
                i += 2
            else:
                raise Error("Unknown flag for phoenix record: " + a)
        cmd_record(
            in_path,
            out_path,
            width,
            height,
            fps_spec,
            pix_fmt,
            vcodec,
            use_gpu,
            use_hw,
            crf,
            bitrate_spec,
            preset,
            keyint,
            threads,
            audio_in_path,
            audio_fmt,
            audio_rate,
            audio_ch,
            abitrate_spec,
            max_frames,
        )
        return

    if cmd == "mipgen":
        if argc < 3:
            raise Error("phoenix mipgen requires an input PNG/raw path and -o <output>")
        var in_path = String(args[2])
        var out_spec = String("")
        var size_spec = String("")
        var out_fmt = String("")
        var filter_name = String("lanczos3")
        var normal_map = False
        var linear_input = False
        var premult = False
        var max_levels = 0
        var threads = 0
        var i = 3
        while i < argc:
            var a = String(args[i])
            if (a == "-o" or a == "--output") and i + 1 < argc:
                out_spec = String(args[i + 1])
                i += 2
            elif a == "--size" and i + 1 < argc:
                size_spec = String(args[i + 1])
                i += 2
            elif a == "--format" and i + 1 < argc:
                out_fmt = String(args[i + 1])
                i += 2
            elif a == "--filter" and i + 1 < argc:
                filter_name = String(args[i + 1])
                i += 2
            elif a == "--normal-map":
                normal_map = True
                i += 1
            elif a == "--linear-input":
                linear_input = True
                i += 1
            elif a == "--premultiply-alpha":
                premult = True
                i += 1
            elif a == "--levels" and i + 1 < argc:
                max_levels = Int(String(args[i + 1]))
                i += 2
            elif (a == "-t" or a == "--threads") and i + 1 < argc:
                threads = Int(String(args[i + 1]))
                i += 2
            else:
                raise Error("Unknown flag for phoenix mipgen: " + a)
        cmd_mipgen(
            in_path,
            out_spec,
            size_spec,
            out_fmt,
            filter_name,
            normal_map,
            linear_input,
            premult,
            max_levels,
            threads,
        )
        return

    if cmd == "run":
        if argc < 3:
            raise Error("phoenix run requires an input file or .phx script")
        var input_arg = String(args[2])
        var out_path = String("")
        var pipe_expr = String("")
        var explain = False
        var dry_run = False
        var force_gpu = False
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
            elif a == "--gpu":
                force_gpu = True
                i += 1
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
            cmd_run_inline(input_arg, out_path, pipe_expr, explain, dry_run, threads, force_gpu)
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

    if cmd == "acoustic-bake":
        var out_path = String("")
        var grid_spec = String("")
        var dims = 2
        var sr = 48000
        var dur: Float64 = 0.15
        var dx_m: Float64 = 0.0
        var src_spec = String("")
        var dst_spec = String("")
        var wall_absorb: Float64 = 0.15
        var pml_width = 6
        var obstacle_spec = String("")
        var use_gpu = False
        var i = 2
        while i < argc:
            var a = String(args[i])
            if (a == "-o" or a == "--output") and i + 1 < argc:
                out_path = String(args[i + 1])
                i += 2
            elif a == "--grid" and i + 1 < argc:
                grid_spec = String(args[i + 1])
                i += 2
            elif a == "--dims" and i + 1 < argc:
                var dstr = String(args[i + 1]).lower()
                dims = 3 if dstr == "3d" or dstr == "3" else 2
                i += 2
            elif a == "--sr" and i + 1 < argc:
                sr = Int(String(args[i + 1]))
                i += 2
            elif a == "--duration" and i + 1 < argc:
                dur = Float64(String(args[i + 1]))
                i += 2
            elif a == "--dx" and i + 1 < argc:
                dx_m = Float64(String(args[i + 1]))
                i += 2
            elif a == "--src" and i + 1 < argc:
                src_spec = String(args[i + 1])
                i += 2
            elif a == "--dst" and i + 1 < argc:
                dst_spec = String(args[i + 1])
                i += 2
            elif a == "--wall-absorb" and i + 1 < argc:
                wall_absorb = Float64(String(args[i + 1]))
                i += 2
            elif a == "--pml" and i + 1 < argc:
                pml_width = Int(String(args[i + 1]))
                i += 2
            elif a == "--obstacle" and i + 1 < argc:
                obstacle_spec = String(args[i + 1])
                i += 2
            elif a == "--gpu":
                use_gpu = True
                i += 1
            else:
                raise Error("Unknown flag for phoenix acoustic-bake: " + a)
        cmd_acoustic_bake(
            out_path, grid_spec, dims, sr, dur, dx_m,
            src_spec, dst_spec, wall_absorb, pml_width, obstacle_spec, use_gpu,
        )
        return

    if cmd == "bench":
        var threads = 0
        var frames = 30
        var run_gpu = False
        var i = 2
        while i < argc:
            var a = String(args[i])
            if (a == "-t" or a == "--threads") and i + 1 < argc:
                threads = Int(String(args[i + 1]))
                i += 2
            elif (a == "-n" or a == "--frames") and i + 1 < argc:
                frames = Int(String(args[i + 1]))
                i += 2
            elif a == "--gpu":
                run_gpu = True
                i += 1
            else:
                raise Error("Unknown flag for phoenix bench: " + a)
        cmd_bench(threads, frames, run_gpu)
        return

    raise Error("Unknown subcommand '" + cmd + "' (run `phoenix --help`)")


def main():
    try:
        _dispatch()
        pal_vk_shutdown()
        pal_gpu_shutdown()
        pal_pool_shutdown()
    except e:
        pal_vk_shutdown()
        pal_gpu_shutdown()
        pal_pool_shutdown()
        pal_write_stderr("error: " + String(e) + "\n")
        pal_exit(1)
