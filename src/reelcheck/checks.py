"""The checks. Each one returns a Result: what was checked, pass / fail / look / skip, what was found, where."""

from dataclasses import asdict, dataclass, field

import numpy as np

from .media import SAMPLE_RATE, Media, decibels, parse_rate, scan, sound

EDGE = 0.5  # black or flat pictures this close to the start or end are fades, not mistakes


@dataclass
class Result:
    id: str
    title: str
    status: str  # "pass", "fail", "look" (a person has to decide) or "skip"
    detail: str
    times: list = field(default_factory=list)  # seconds, or (start, end) in seconds
    fix: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def result(id, title, ok, detail, times=(), fix="") -> Result:
    return Result(id, title, "pass" if ok else "fail", detail, list(times), "" if ok else fix)


def clock(seconds: float) -> str:
    seconds = round(seconds, 2)
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def span_text(spans) -> str:
    shown = ", ".join(f"{clock(a)}-{clock(b)}" for a, b in spans[:8])
    return shown + (f" and {len(spans) - 8} more" if len(spans) > 8 else "")


def inside(spans, end) -> list:
    "Only the spans away from the start and the end of the picture."
    return [(round(a, 2), round(b, 2)) for a, b in spans if a > EDGE and b < end - EDGE]


def allowed(span, allow) -> bool:
    return any(a <= span[0] + 0.05 and span[1] - 0.05 <= b for a, b in allow)


# file


def check_plays(found: dict) -> Result:
    errors = found["errors"]
    return result(
        "plays", "plays from start to end", not errors, errors[0][:200] if errors else "no errors", fix="Export the video again; the file is damaged."
    )


def check_format(media: Media) -> Result:
    codec, pixels = media.video.get("codec_name"), media.video.get("pix_fmt")
    if codec in ("vp9", "av1"):
        advice = "New phones and browsers play this, older ones and some editors do not. H.264 is the safe choice."
        return Result("format", "plays on phones and browsers", "look", f"{codec}, {pixels}", fix=advice)
    ok = codec in ("h264", "hevc") and pixels in ("yuv420p", "yuvj420p")
    return result("format", "plays on phones and browsers", ok, f"{codec}, {pixels}", fix="Export as H.264 with 8-bit 4:2:0 colour (yuv420p).")


def check_frame_rate(media: Media) -> Result:
    nominal, average = parse_rate(media.video.get("r_frame_rate")), parse_rate(media.video.get("avg_frame_rate"))
    if not nominal or not average:
        return Result("frame-rate", "steady frame rate", "skip", "the file does not say")
    # joins can shift the average a little; a variable frame rate is off by many frames
    drift = abs(float(average - nominal)) * media.duration
    return result(
        "frame-rate",
        "steady frame rate",
        drift < 0.5,
        f"{float(nominal):.3f} fps, average {float(average):.3f}",
        fix="Export with a constant frame rate; a variable one makes sound drift in editors.",
    )


def check_length(media: Media, shortest, longest) -> Result:
    ok = (shortest is None or media.duration >= shortest) and (longest is None or media.duration <= longest)
    return result("length", "length", ok, f"{media.duration:.2f} s", fix="Shorten or lengthen the edit.")


# picture


def check_black(found: dict, end: float, allow=()) -> Result:
    spans = [s for s in inside(found["black"], end) if not allowed(s, allow)]
    return result(
        "black", "no black frames in the middle", not spans, span_text(spans) or "none", spans, "Close the gap on the timeline, or allow it with --allow."
    )


def flat_spans(frames: np.ndarray, rate: float, shortest=0.5) -> list:
    """Spans where the picture holds nothing: one flat colour, or only grain. Each frame is averaged down to
    16x9 first, so that grain disappears. Something small and clear, like a title, still counts as a picture."""
    if not len(frames):
        return []
    blocks = frames.reshape(len(frames), 9, 4, 16, 4).mean(axis=(2, 4))
    middle = np.median(frames, axis=(1, 2)).astype(np.int16)
    clear = np.maximum(frames.max(axis=(1, 2)) - middle, middle - frames.min(axis=(1, 2))) > 40
    return [(a / rate, b / rate) for a, b in runs((blocks.std(axis=(1, 2)) < 3.0) & ~clear) if (b - a) / rate >= shortest]


def runs(mask) -> list:
    "Start and end index of every stretch of True."
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def check_empty(media: Media, frames, black, allow=()) -> Result:
    spans = [
        s
        for s in inside(flat_spans(frames, media.rate), len(frames) / media.rate)
        if not allowed(s, allow) and not any(a - 0.1 <= s[0] and s[1] <= b + 0.1 for a, b in black)
    ]
    return result(
        "empty",
        "no empty picture in the middle",
        not spans,
        span_text(spans) or "none",
        spans,
        "The picture is one flat colour or only grain there. Fill it, or allow it with --allow.",
    )


def differences(frames: np.ndarray) -> np.ndarray:
    "Mean change between neighbouring frames, worked out in pieces to save memory."
    parts = [np.abs(np.diff(frames[i : i + 2001].astype(np.int16), axis=0)).mean(axis=(1, 2)) for i in range(0, max(len(frames) - 1, 0), 2000)]
    return np.concatenate(parts) if parts else np.zeros(0)


def find_flashes(frames, change, rate, longest=0.25) -> tuple[list, list]:
    """Times of very short shots, as two lists. First: the picture jumps away and comes straight back, inside one
    steady shot. Second: a few frames of something else between two different shots. Counters, typing and
    time-lapses change pixels that stay changed, and fast montages have no calm around them, so they do not count."""
    back, between = [], []
    jumps = np.flatnonzero(change > 10)
    for n, i in enumerate(jumps[:-1]):
        j = jumps[n + 1]
        if (j - i) / rate > longest or j + 1 >= len(frames):
            continue
        calm = 0.25 * min(change[i], change[j])
        around = [change[max(0, i - 3) : i], change[i + 1 : j], change[j + 1 : j + 4]]
        if any(part.max(initial=0) >= calm for part in around):
            continue
        before, during, after = (frames[k].astype(np.float32) for k in (i, i + 1, j + 1))
        moved = np.abs(during - before) > 25
        if moved.mean() < 0.01:
            continue
        time = round((i + 1) / rate, 2)
        if np.abs(after - before)[moved].mean() < 0.3 * np.abs(during - before)[moved].mean():
            back.append(time)
        # between two shots: another picture altogether, and both shots at least half a second long
        elif (
            moved.mean() > 0.3
            and (np.abs(after - during) > 25).mean() > 0.3
            and (n == 0 or i - jumps[n - 1] > rate / 2)
            and (n + 2 == len(jumps) or jumps[n + 2] - j > rate / 2)
        ):
            between.append(time)
    return back, between


def check_flashes(media: Media, frames, change, allow=()) -> Result:
    title = "no stray flash frames"
    back, between = ([t for t in times if not allowed((t, t), allow)] for times in find_flashes(frames, change, media.rate))
    times = sorted(back + between)
    if not times:
        return Result("flash", title, "pass", "none")
    advice = "A few frames of another picture. Trim them, or allow them with --allow if they are on purpose."
    return Result("flash", title, "fail" if back else "look", ", ".join(clock(t) for t in times[:10]), times, advice)


def stuck_spans(media: Media, frozen, frames, change, samples, allow=(), shortest=0.4, longest=2.5) -> list:
    """Freezes that look like a bad cut: the picture stands still, then jumps ahead, while the sound goes on.
    A still that ends on a normal cut has no motion to compare with and does not count."""
    found = []
    rate = media.rate
    for start, end in frozen:
        i = round(end * rate)
        if not shortest <= end - start <= longest or allowed((start, end), allow) or not 1 <= i < len(change) - 1:
            continue
        # the largest change next to the reported end is the jump, the step after it is normal motion
        jump_at = max(range(max(i - 2, 0), min(i + 2, len(change) - 1)), key=lambda k: change[k])
        jump, motion = change[jump_at], change[jump_at + 1]
        playing = decibels(samples[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]) > -45
        if playing and jump >= max(2.0, 3 * motion) and motion > 0.3:
            found.append((round(start, 2), round(end, 2)))
    return found


def check_stuck(media: Media, found, frames, change, samples, allow=()) -> Result:
    if not media.audio:
        return Result("stuck", "picture never sticks while the sound goes on", "skip", "no sound")
    # a black gap also stands still, but check_black reports it
    frozen = [s for s in found["frozen"] if not any(a < s[1] and s[0] < b for a, b in found["black"])]
    spans = stuck_spans(media, frozen, frames, change, samples, allow)
    title = "picture never sticks while the sound goes on"
    if not spans:
        return Result("stuck", title, "pass", "none")
    # a still picture shown on purpose looks the same to a program
    advice = "Look here: a still on purpose is fine. If not, a clip was cut without re-encoding; export it again."
    return Result("stuck", title, "look", span_text(spans), spans, advice)


# sound


def check_loudness(media: Media, found, target=-14.0, tolerance=1.0) -> Result:
    title = f"loudness near {target:g} LUFS"
    level = found["loudness"]
    if not media.audio or level is None:
        return Result("loudness", title, "skip", "no sound")
    if level <= -69:  # ebur128 gives -70 for silence
        return result("loudness", title, False, "the sound track is silent", fix="Check that the audio was exported.")
    return result(
        "loudness",
        title,
        abs(level - target) <= tolerance,
        f"{level:.1f} LUFS",
        fix=f"Change the volume by {target - level:+.1f} dB, then check the peak again.",
    )


def check_peak(media: Media, found, highest=-1.0) -> Result:
    title = f"peaks at or below {highest:g} dBTP"
    peak = found["peak"]
    if not media.audio or peak is None:
        return Result("peak", title, "skip", "no sound")
    return result("peak", title, peak <= highest, f"{peak:.1f} dBTP", fix="Use a limiter; loud peaks crackle after upload.")


def check_ending(media: Media, samples) -> Result:
    if not len(samples):
        return Result("ending", "sound ends cleanly", "skip", "no sound")
    level = decibels(samples[-int(SAMPLE_RATE * 0.03) :])
    return result("ending", "sound ends cleanly", level < -40, f"last 0.03 s at {level:.0f} dB", fix="The sound is cut off. Add a short fade out.")


def check_file(media: Media, *, loudness=-14.0, tolerance=1.0, peak=-1.0, shortest=None, longest=None, allow=()) -> list[Result]:
    "All checks that need only the video itself."
    found = scan(media)
    frames, samples = found["frames"], sound(media)
    change = differences(frames)
    results = [check_plays(found), check_format(media), check_frame_rate(media)]
    if shortest is not None or longest is not None:
        results.append(check_length(media, shortest, longest))
    return results + [
        check_black(found, len(frames) / media.rate, allow),
        check_empty(media, frames, found["black"], allow),
        check_flashes(media, frames, change, allow),
        check_stuck(media, found, frames, change, samples, allow),
        check_loudness(media, found, loudness, tolerance),
        check_peak(media, found, peak),
        check_ending(media, samples),
    ]
