"""Each test makes a short video with one known mistake and expects reelcheck to find that mistake."""

import json
import subprocess

import numpy as np
import pytest

from reelcheck.captions import drift, read_captions
from reelcheck.checks import check_file, runs
from reelcheck.cli import main, time_span
from reelcheck.media import MediaError, open_media, parse_rate

FPS = 25
GOOD_SOUND = "sine=f=440:r=48000:d={d},volume=8.5dB,afade=t=out:st={f}:d=0.3"


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def make(path, picture="testsrc2=s=320x180:r=25:d=6", sound=None, seconds=6, extra=()):
    sound = sound or GOOD_SOUND.format(d=seconds, f=seconds - 0.35)
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        picture,
        "-f",
        "lavfi",
        "-i",
        sound,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        *extra,
        path,
    )
    return path


def failed(path, **options):
    return {r.id: r for r in check_file(open_media(path), **options) if r.status in ("fail", "look")}


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return make(tmp_path_factory.mktemp("good") / "good.mp4")


def test_good_video_passes(good, capsys):
    assert failed(good) == {}
    assert main([str(good)]) == 0
    assert "Ready to send" in capsys.readouterr().out


def test_black_gap(tmp_path):
    path = make(tmp_path / "a.mp4", "testsrc2=s=320x180:r=25:d=6,drawbox=c=black:t=fill:enable='between(t,2,2.6)'")
    problems = failed(path)
    assert set(problems) == {"black"}
    start, end = problems["black"].times[0]
    assert start == pytest.approx(2, abs=0.1) and end == pytest.approx(2.6, abs=0.1)
    assert failed(path, allow=[(1.9, 2.8)]) == {}


def test_fades_at_both_ends_are_fine(tmp_path):
    assert failed(make(tmp_path / "a.mp4", "testsrc2=s=320x180:r=25:d=6,fade=in:d=0.4,fade=out:st=5.6:d=0.4")) == {}


def test_empty_grainy_part(tmp_path):
    path = make(tmp_path / "a.mp4", "testsrc2=s=320x180:r=25:d=6,drawbox=c=0x404040:t=fill:enable='between(t,2,3.5)',noise=alls=20:allf=t")
    assert set(failed(path)) == {"empty"}


@pytest.mark.parametrize("rate", ["25", "30000/1001"])
def test_stray_flash_frame(tmp_path, rate):
    picture = f"color=c=0x336699:s=320x180:r={rate}:d=6,drawgrid=w=40:h=40:c=white,drawbox=c=yellow:t=fill:enable='between(t,3,3.06)'"
    problems = failed(make(tmp_path / "a.mp4", picture))
    assert problems["flash"].times == [pytest.approx(3, abs=0.08)]


def test_a_real_cut_is_not_a_flash(tmp_path):
    picture = "color=c=0x336699:s=320x180:r=25:d=6,drawgrid=w=40:h=40:c=white,drawbox=c=yellow:t=fill:enable='gte(t,3)',drawgrid=w=70:h=50:c=black"
    assert "flash" not in failed(make(tmp_path / "a.mp4", picture))


def test_picture_sticks_while_sound_goes_on(tmp_path):
    # frames 50 to 74 repeat frame 49, then the video goes on where it should be
    path = make(tmp_path / "a.mp4", "testsrc2=s=320x180:r=25:d=6,scroll=h=0.004,select='not(between(n,50,74))',fps=25")
    problems = failed(path)
    assert problems["stuck"].status == "look"
    assert problems["stuck"].times[0][0] == pytest.approx(2, abs=0.15)


def test_a_wanted_still_is_not_stuck(tmp_path):
    picture = "testsrc=s=320x180:r=25:d=6,loop=loop=0,drawbox=c=0x225522:t=fill:enable='between(t,2,4)',drawgrid=w=50:h=50:c=white:enable='between(t,2,4)'"
    assert "stuck" not in failed(make(tmp_path / "a.mp4", picture), allow=[(1.9, 4.1)])


@pytest.mark.parametrize(
    "sound, expected",
    [
        ("sine=f=440:r=48000:d=6,volume=-10dB,afade=t=out:st=5.65:d=0.3", {"loudness"}),
        ("sine=f=440:r=48000:d=6,volume=17.9dB,afade=t=out:st=5.65:d=0.3", {"loudness", "peak"}),
        ("sine=f=440:r=48000:d=6,volume=8.5dB", {"ending"}),
        ("anullsrc=r=48000:d=6", {"loudness"}),
    ],
)
def test_sound(tmp_path, sound, expected):
    assert set(failed(make(tmp_path / "a.mp4", sound=sound))) == expected


def test_other_loudness_target(good):
    assert "loudness" in failed(good, loudness=-23)


def test_no_sound_is_skipped(tmp_path):
    path = tmp_path / "a.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
    results = {r.id: r.status for r in check_file(open_media(path))}
    assert {results[k] for k in ("loudness", "peak", "ending", "stuck")} == {"skip"}


def test_format_and_length(tmp_path):
    path = tmp_path / "a.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=2", "-c:v", "libx264", "-pix_fmt", "yuv444p", path)
    assert {"format", "length"} <= set(failed(path, shortest=5))


def test_damaged_file(good, tmp_path):
    data = bytearray(good.read_bytes())
    middle = len(data) // 2
    data[middle : middle + 4000] = bytes(4000)
    path = tmp_path / "a.mp4"
    path.write_bytes(data)
    assert "plays" in failed(path)


def test_files_that_cannot_be_checked(tmp_path, capsys):
    text = tmp_path / "notes.mp4"
    text.write_text("not a video")
    for path in (text, tmp_path / "missing.mp4"):
        with pytest.raises(MediaError):
            open_media(path)
    assert main([str(text)]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_clear_messages(good, tmp_path, capsys):
    empty, picture = tmp_path / "empty.mp4", tmp_path / "a.png"
    empty.write_bytes(b"")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x36:d=1", "-frames:v", "1", picture)
    for path, words in ((tmp_path, "is a folder"), (tmp_path / "no.mp4", "does not exist"), (empty, "is empty"), (picture, "is a picture")):
        assert main([str(path)]) == 2
        assert words in capsys.readouterr().err
    for path, words in ((tmp_path / "no.srt", "cannot read the captions"), (empty, "no captions found")):
        assert main([str(good), "--captions", str(path)]) == 2
        assert words in capsys.readouterr().err


@pytest.mark.parametrize("name", ["my [error] take.mp4", "-dash.mp4", "देखो é.mp4"])
def test_unusual_names(good, tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    (tmp_path / name).write_bytes(good.read_bytes())
    assert main(["--", name]) == 0
    assert main(["*.mp4"]) == 0  # as Windows shells pass it


def test_picture_that_starts_late(tmp_path):
    plain = make(
        tmp_path / "a.mp4", "testsrc2=s=320x180:r=25:d=6,drawbox=c=gray:t=fill:enable='between(t,2,3)',drawbox=c=black:t=fill:enable='between(t,4,4.6)'"
    )
    late = tmp_path / "late.mp4"
    ffmpeg("-itsoffset", "1.5", "-i", plain, "-i", plain, "-map", "0:v", "-map", "1:a", "-c", "copy", late)
    problems = failed(late)
    assert problems["empty"].times == [pytest.approx((3.5, 4.5), abs=0.1)]
    assert problems["black"].times == [pytest.approx((5.5, 6.1), abs=0.1)]


def test_variable_frame_rate_times(tmp_path):
    picture = "testsrc2=s=320x180:r=30:d=9,select='lt(t,3)+not(mod(n,3))',drawbox=c=gray:t=fill:enable='between(t,6,7)'"
    problems = failed(make(tmp_path / "a.mp4", picture, seconds=9, extra=("-vsync", "vfr")))
    assert problems["empty"].times == [pytest.approx((6, 7), abs=0.15)]
    assert "frame-rate" in problems


def test_leftover_frames_between_two_shots(tmp_path):
    picture = (
        "color=c=0x804020:s=320x180:r=25:d=6,drawgrid=w=40:h=40:c=white,drawbox=c=0x203080:t=fill:enable='gte(t,3)',"
        "drawgrid=w=70:h=50:c=white:enable='gte(t,3)',drawbox=c=0x20ff20:t=fill:enable='between(t,3,3.1)'"
    )
    flash = failed(make(tmp_path / "a.mp4", picture))["flash"]
    assert flash.status == "look" and flash.times == [pytest.approx(3, abs=0.05)]


def test_title_card_is_not_black(tmp_path):
    card = "drawbox=c=black:t=fill:enable='between(t,2,4)',drawbox=x=120:y=80:w=80:h=3:c=white:t=fill:enable='between(t,2,4)'"
    problems = failed(make(tmp_path / "a.mp4", f"testsrc2=s=320x180:r=25:d=6,{card}"))
    assert not {"black", "empty"} & set(problems)


def test_black_after_the_picture_ends(tmp_path):
    path = tmp_path / "a.mp4"
    picture = "testsrc2=s=320x180:r=25:d=6,drawbox=c=black:t=fill:enable='gte(t,5.3)'"
    ffmpeg("-f", "lavfi", "-i", picture, "-f", "lavfi", "-i", GOOD_SOUND.format(d=7, f=6.6), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", path)
    assert "black" not in failed(path)


@pytest.fixture(scope="module")
def spoken(tmp_path_factory):
    "Tones as speech: 1-2 s, 3-4 s, 5-6 s, 7-8 s, 9-10 s."
    sound = "sine=f=800:r=48000:d=11,volume='if(between(mod(t,2),1,2)*lt(t,10),4,0.0001)':eval=frame"
    return make(tmp_path_factory.mktemp("spoken") / "a.mp4", "testsrc2=s=320x180:r=25:d=11", sound, 11)


def captions(path, shift=0.0, stretch=1.0, cut=0.0):
    def stamp(t):
        return f"00:00:{int(t):02d},{round(t % 1 * 1000):03d}"

    cues = [((s * stretch) + shift, ((s + 1) * stretch) + shift - cut) for s in (1, 3, 5, 7, 9)]
    path.write_text("\n\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\nline {i}" for i, (a, b) in enumerate(cues, 1)), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "options, expected",
    [({}, set()), ({"shift": 0.4}, {"captions-start"}), ({"stretch": 1.04, "shift": -0.2}, {"captions-drift"}), ({"cut": 0.5}, {"captions-cut"})],
)
def test_caption_timing(spoken, tmp_path, options, expected, capsys):
    main([str(spoken), "--captions", str(captions(tmp_path / "a.srt", **options)), "--json"])
    checks = json.loads(capsys.readouterr().out)[0]["checks"]
    assert {c["id"] for c in checks if c["status"] == "fail" and c["id"].startswith("captions")} == expected


def test_captions_with_late_sound(spoken, tmp_path, capsys):
    late = tmp_path / "late.mp4"
    ffmpeg("-i", spoken, "-itsoffset", "1.5", "-i", spoken, "-map", "0:v", "-map", "1:a", "-c", "copy", late)
    main([str(late), "--captions", str(captions(tmp_path / "a.srt", shift=1.5)), "--json"])
    checks = {c["id"]: c["status"] for c in json.loads(capsys.readouterr().out)[0]["checks"]}
    assert checks["captions-start"] == checks["captions-cut"] == "pass"


def test_captions_over_steady_sound_are_not_judged(good, tmp_path, capsys):
    main([str(good), "--captions", str(captions(tmp_path / "a.srt")), "--json"])
    checks = {c["id"]: c["status"] for c in json.loads(capsys.readouterr().out)[0]["checks"]}
    assert checks["captions-start"] == "skip"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_caption_files(tmp_path, encoding):
    path = tmp_path / "a.vtt"
    path.write_bytes("WEBVTT\r\n\r\n00:01.500 --> 00:02.000 align:start\r\ncafé\r\n".encode(encoding))
    assert read_captions(path) == [(1.5, 2.0, "café")]


def test_small_helpers():
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert drift([(1, 2, "")], [(5, 6)]) == [(1, None, None)]
    assert parse_rate("0/0") is None
    assert time_span("1:02-1:05.5") == (62, 65.5)
    with pytest.raises(SystemExit):
        main(["a.mp4", "--allow", "5-2"])
