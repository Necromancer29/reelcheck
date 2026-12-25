"""The reelcheck command."""

import argparse
import glob
import json
import math
import sys
from pathlib import Path

from . import __version__
from .captions import check_captions, read_captions
from .checks import check_file
from .media import MediaError, open_media

MARKS = {"pass": "ok  ", "fail": "FAIL", "look": "look", "skip": "skip"}


def time_span(text: str) -> tuple[float, float]:
    "'12.5-14' or '0:12.5-0:14' -> (12.5, 14.0)"

    def one(part):
        value = 0.0
        for piece in part.split(":"):
            value = value * 60 + float(piece)
        return value

    try:
        start, end = (one(part) for part in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a time span like 12.5-14 or 1:02-1:05") from None
    if end < start:
        raise argparse.ArgumentTypeError(f"{text!r} ends before it starts")
    return start, end


def number(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number")
    return value


def positive(text: str) -> float:
    value = number(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is below 0")
    return value


def expand(names) -> list[str]:
    "Windows shells hand over *.mp4 as it is."
    files = []
    for name in names:
        matches = sorted(glob.glob(name)) if any(c in name for c in "*?") and not Path(name).exists() else []
        files += matches or [name]
    return files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reelcheck", description="Find what is wrong with a finished video before you send it.")
    parser.add_argument("videos", nargs="+", metavar="VIDEO")
    parser.add_argument("--captions", metavar="FILE", help="also check the timing of this .srt or .vtt file (one video only)")
    parser.add_argument(
        "--loudness", type=number, default=-14.0, metavar="LUFS", help="wanted loudness (default -14, as online platforms use; TV in Europe uses -23)"
    )
    parser.add_argument("--tolerance", type=positive, default=1.0, metavar="LU", help="accepted difference in loudness (default 1)")
    parser.add_argument("--peak", type=number, default=-1.0, metavar="DBTP", help="highest accepted true peak (default -1)")
    parser.add_argument("--min", type=positive, metavar="SECONDS", help="shortest accepted length")
    parser.add_argument("--max", type=positive, metavar="SECONDS", help="longest accepted length")
    parser.add_argument(
        "--allow",
        type=time_span,
        action="append",
        default=[],
        metavar="START-END",
        help="a part that is black, empty, still or flashing on purpose, e.g. 12.5-14 (can be repeated)",
    )
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    parser.add_argument("--version", action="version", version=f"reelcheck {__version__}")
    return parser


def main(argv=None) -> int:
    "Exit code 0: all fine, 1: something failed, 2: a file could not be checked."
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            # file names the console cannot show; into a file or another program always UTF-8
            stream.reconfigure(errors="replace", encoding=None if stream.isatty() else "utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    videos = expand(args.videos)
    if args.captions and len(videos) > 1:
        parser.error("--captions works with one video at a time")
    if args.min is not None and args.max is not None and args.min > args.max:
        parser.error("--min is above --max")
    cues = None
    if args.captions:
        try:
            cues = read_captions(args.captions)
        except MediaError as error:
            print(f"reelcheck: {error}", file=sys.stderr)
            return 2
    code, report = 0, []
    for path in videos:
        try:
            media = open_media(path)
            results = check_file(media, loudness=args.loudness, tolerance=args.tolerance, peak=args.peak, shortest=args.min, longest=args.max, allow=args.allow)
            if cues:
                results += check_captions(media, cues)
        except (MediaError, OSError) as error:
            code = 2
            report.append({"file": path, "error": str(error)})
            print(f"reelcheck: {error}", file=sys.stderr)
            continue
        failed = sum(r.status == "fail" for r in results)
        code = max(code, 1 if failed else 0)
        report.append({"file": path, "failed": failed, "checks": [r.as_dict() for r in results]})
        if not args.json:
            print(f"{path}")
            for r in results:
                print(f"  {MARKS[r.status]}  {r.title}: {r.detail}" + (f"\n        -> {r.fix}" if r.fix else ""))
            looks = sum(r.status == "look" for r in results)
            ending = (
                f"{failed} problem{'' if failed == 1 else 's'} found" if failed else "Nothing wrong found" if looks or not media.audio else "Ready to send."
            )
            print(f"  {ending}" + (f", {looks} place{'' if looks == 1 else 's'} to look at" if looks else "") + "\n")
    if args.json:
        print(json.dumps(report, indent=2))
    return code
