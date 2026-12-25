"""Caption timing: do the captions start and end with the speech?"""

import re
from pathlib import Path

import numpy as np

from .checks import Result, clock, result, runs
from .media import SAMPLE_RATE, Media, MediaError, sound

TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
FRAME = 0.02


def seconds(match) -> float:
    hours, minutes, secs, millis = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(secs) + int(millis.ljust(3, "0")) / 1000


def read_captions(path) -> list:
    "An .srt or .vtt file as (start, end, text), times in seconds."
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise MediaError(f"cannot read the captions {path}: {error.strerror}") from None
    text = None
    for encoding in ("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    cues = []
    for block in re.split(r"\n\s*\n", (text or "").replace("\r\n", "\n").replace("\r", "\n")):
        lines = [line for line in block.strip().split("\n") if line.strip()]
        for i, line in enumerate(lines):
            if "-->" in line:
                start, end = (TIME.search(part) for part in line.split("-->", 1))
                if start and end:
                    cues.append((seconds(start), seconds(end), " ".join(lines[i + 1 :]).strip()))
                break
    if not cues:
        raise MediaError(f"no captions found in {path}; give an .srt or .vtt file")
    return sorted(cues)


def speech_spans(samples, close=0.25, shortest=0.1) -> list:
    """Where somebody speaks, from the loudness of the voice band in steps of 20 ms. Pauses under `close`
    seconds are filled. Loud music hides the speech, so this suits videos where the voice leads."""
    step = int(FRAME * SAMPLE_RATE)
    count = len(samples) // step
    if not count:
        return []
    level = 20 * np.log10(np.sqrt(np.mean(np.square(samples[: count * step].reshape(count, step)), axis=1)) + 1e-9)
    merged = []
    for a, b in runs(level > max(-45.0, float(np.percentile(level, 10)) + 12)):
        if merged and a * FRAME - merged[-1][1] < close:
            merged[-1][1] = b * FRAME
        else:
            merged.append([a * FRAME, b * FRAME])
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= shortest]


def drift(cues, spans, reach=0.75) -> list:
    "For each caption (time, start difference, end difference); None without speech under it. Plus means late."
    out = []
    for start, end, _ in cues:
        near = [(a, b) for a, b in spans if a < end and b > start and b > start - reach and a < end + reach]
        out.append((start, start - near[0][0], end - near[-1][1]) if near else (start, None, None))
    return out


def check_captions(media: Media, cues, offset=0.2, worst=0.5, trend=0.25, early=0.3) -> list[Result]:
    late_cues = [(round(a, 2), round(b, 2)) for a, b, _ in cues if b > media.duration + 0.1]
    results = [
        result(
            "captions-end",
            "captions stay inside the video",
            not late_cues,
            f"{len(late_cues)} after the end" if late_cues else f"{len(cues)} caption{'' if len(cues) == 1 else 's'}",
            late_cues,
            "The caption file belongs to a longer version of the video.",
        )
    ]
    if not media.audio:
        return [*results, Result("captions-start", "captions start with the speech", "skip", "no sound")]
    spoken = speech_spans(sound(media, "highpass=f=300,lowpass=f=3000"))
    if not spoken:
        reason = "no speech stands out from the other sound"
        return [*results, Result("captions-start", "captions start with the speech", "skip", reason)]
    rows = [r for r in drift(cues, spoken) if r[1] is not None]
    if not rows:
        return [
            *results,
            result("captions-start", "captions start with the speech", False, "no speech under any caption", fix="The captions may belong to another video."),
        ]
    times, starts, ends = (np.array(column) for column in zip(*rows, strict=True))
    middle, furthest = float(np.median(starts)), float(starts[np.argmax(np.abs(starts))])
    silent = len(cues) - len(rows)
    results.append(
        result(
            "captions-start",
            "captions start with the speech",
            abs(middle) <= offset and abs(furthest) <= worst,
            f"usually {middle:+.2f} s, at most {furthest:+.2f} s" + (f"; {silent} without speech" if silent else ""),
            [round(float(t), 2) for t, s in zip(times, starts, strict=True) if abs(s) > worst],
            f"Move the captions by {-middle:+.2f} s." if abs(middle) > offset else "Check the captions at these times.",
        )
    )
    grows = float(np.polyfit(times, starts, 1)[0] * np.ptp(times)) if len(times) >= 4 and np.ptp(times) > 0 else 0.0
    results.append(
        result(
            "captions-drift",
            "captions keep their timing to the end",
            abs(grows) <= trend,
            f"{grows:+.2f} s from first to last",
            fix="The captions were made for another frame rate (for example 25 and 23.976).",
        )
    )
    cut = [round(float(t), 2) for t, e in zip(times, ends, strict=True) if e < -early]
    results.append(
        result(
            "captions-cut",
            "captions stay until the words are spoken",
            not cut,
            ", ".join(clock(t) for t in cut[:10]) or "none end early",
            cut,
            "Let these captions stay longer.",
        )
    )
    return results
