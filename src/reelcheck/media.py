"""Reading video files through ffmpeg and ffprobe."""

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
FRAME_W, FRAME_H = 64, 36
# no console window when started from a Windows app
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class MediaError(Exception):
    """The file cannot be checked: missing tools, no such file, not a video."""


@dataclass
class Media:
    path: str
    duration: float
    video: dict
    audio: dict | None

    @property
    def rate(self) -> float:
        "Frames per second of the steady time base that all picture checks use, also for variable frame rates."
        for key in ("r_frame_rate", "avg_frame_rate"):
            rate = parse_rate(self.video.get(key))
            if rate and 1 <= rate <= 120:
                return float(rate)
        return 30.0


def parse_rate(text) -> Fraction | None:
    "'30000/1001' -> Fraction; None when ffprobe does not know (0/0)."
    try:
        return Fraction(text) or None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def run(args) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)


def run_text(args) -> tuple[int, str, str]:
    done = run(args)
    return done.returncode, done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")


def source(path) -> str:
    "The path for ffmpeg: names like 10:30.mp4 or -a.mp4 are files, not protocols or options."
    return f"file:{path}"


def open_media(path) -> Media:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise MediaError(f"{tool} was not found. Install ffmpeg (https://ffmpeg.org/download.html) and try again.")
    place = Path(path)
    if place.is_dir():
        raise MediaError(f"{path} is a folder; give a video file")
    if not place.exists():
        raise MediaError(f"{path} does not exist")
    if place.stat().st_size == 0:
        raise MediaError(f"{path} is empty")
    code, out, err = run_text(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", "-i", source(path)])
    if code:
        reason = err.strip().splitlines()[-1].replace(f"{source(path)}: ", "") if err.strip() else "unknown error"
        raise MediaError(f"cannot read {path}: {reason}")
    info = json.loads(out)
    streams, container = info.get("streams", []), info.get("format", {})
    # cover art counts as a video stream in ffprobe
    videos = [s for s in streams if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not videos:
        raise MediaError(f"{path} has no video in it")
    if re.search(r"image2|_pipe", container.get("format_name", "")):
        raise MediaError(f"{path} is a picture, not a video")
    video = videos[0]
    duration = float(container.get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise MediaError(f"cannot tell how long {path} is")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    return Media(str(path), duration, video, audio)


def scan(media: Media, black=0.12, freeze=0.4) -> dict:
    """One pass over the whole file, as decoding is the slow part. Returns the errors met on the way, black and
    frozen spans, loudness, true peak, and every frame as a 64x36 grey picture, shape (frames, 36, 64).

    The fps filter puts the picture on a steady clock that starts at 0, so frame i is at i / media.rate seconds
    also when the picture starts late or its frame rate varies."""
    graph = (
        f"[0:{media.video['index']}]fps={media.rate:.6f}:start_time=0,split[a][b];"
        f"[a]blackdetect=d={black}:pix_th=0.06:pic_th=0.998,freezedetect=n=0.002:d={freeze},nullsink;"
        f"[b]scale={FRAME_W}:{FRAME_H}:flags=area,format=gray[small]"
    )
    args = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "level+info", "-i", source(media.path), "-filter_complex", graph]
    args += ["-map", "[small]", "-f", "rawvideo", "pipe:1"]
    if media.audio:
        args += ["-map", f"0:{media.audio['index']}", "-af", "ebur128=peak=true", "-f", "null", "-"]
    done = run(args)
    log = done.stderr.decode("utf-8", "replace")

    def spans(start, end):
        starts, ends = ([float(x) for x in re.findall(rf"{key}: ?(-?[\d.]+)", log)] for key in (start, end))
        return [(a, ends[i] if i < len(ends) else media.duration) for i, a in enumerate(starts)]

    # "[h264 @ 0x55] [error] text": the level comes first or second, file names further on do not count
    found = (re.match(r"(?:\[[^\]]* @ [^\]]*\] )?\[(?:error|fatal|panic)\] (.*)", line) for line in log.splitlines())
    errors = [match[1].strip() for match in found if match]
    if done.returncode and not done.stdout:
        raise MediaError(f"ffmpeg could not read {media.path}: {errors[-1] if errors else 'unknown error'}")
    if done.returncode and not errors:
        errors = [f"ffmpeg stopped with code {done.returncode}"]
    loudness = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", log)
    peak = re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", log)
    size = FRAME_W * FRAME_H
    data = np.frombuffer(done.stdout, np.uint8)
    return {
        "errors": errors,
        "black": spans("black_start", "black_end"),
        "frozen": spans("freeze_start", "freeze_end"),
        "loudness": float(loudness[-1]) if loudness else None,
        "peak": float(peak[-1]) if peak else None,
        "frames": data[: len(data) // size * size].reshape(-1, FRAME_H, FRAME_W),
    }


def sound(media: Media, filters=None) -> np.ndarray:
    "The first audio track as mono samples between -1 and 1, from second 0 of the video; empty when there is none."
    if not media.audio:
        return np.zeros(0, np.float32)
    chain = "aresample=first_pts=0" + (f",{filters}" if filters else "")
    args = ["ffmpeg", "-v", "error", "-i", source(media.path), "-map", f"0:{media.audio['index']}", "-af", chain]
    return np.frombuffer(run([*args, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]).stdout, np.float32)


def decibels(samples) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(samples))) + 1e-9)) if len(samples) else -180.0
