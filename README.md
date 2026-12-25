# reelcheck

[![tests](https://github.com/Necromancer29/reelcheck/actions/workflows/tests.yml/badge.svg)](https://github.com/Necromancer29/reelcheck/actions/workflows/tests.yml)

Find what is wrong with a finished video **before** you send it.

```
$ reelcheck final.mp4 --captions final.srt
final.mp4
  ok    plays from start to end: no errors
  ok    plays on phones and browsers: h264, yuv420p
  ok    steady frame rate: 25.000 fps, average 25.000
  FAIL  no black frames in the middle: 0:12.40-0:12.64
        -> Close the gap on the timeline, or allow it with --allow.
  ...
```

It runs on your computer. Nothing is uploaded, and your video is never changed.

## What it checks

| Check | Finds |
|---|---|
| Plays | damaged files that stop or glitch part of the way |
| Format | files that do not play on some phones and browsers |
| Frame rate | variable frame rates, which make sound drift in editors |
| Black, empty | gaps between clips, flat or grain-only pictures |
| Flash | a few frames of another picture inside a shot, or left between two shots (`look`) |
| Stuck | a picture that freezes and jumps while the sound goes on (`look`) |
| Loudness, peak | too quiet, too loud, or crackling after upload |
| Ending | sound that is cut off at the end |
| Captions | captions that are early, late, drifting, or gone too soon |

`look` means a person has to decide: it can also be done on purpose. It does not count as a failure.

## Install

You need [Python](https://www.python.org/downloads/) 3.10 or newer and [ffmpeg](https://ffmpeg.org/download.html).

```
python -m pip install https://github.com/Necromancer29/reelcheck/archive/refs/heads/main.zip
```

If Python says the environment is "externally managed", use [pipx](https://pipx.pypa.io) with the same link:
`pipx install LINK`. If the command `reelcheck` is not found, `python -m reelcheck` does the same.

## Use

```
reelcheck final.mp4                          # one video
reelcheck *.mp4                              # several
reelcheck final.mp4 --captions final.srt     # with caption timing
reelcheck final.mp4 --loudness -23           # another loudness target
reelcheck final.mp4 --allow 12.5-14          # that part is black or still on purpose
reelcheck final.mp4 --json                   # for scripts
```

The exit code is 0 when all is fine, 1 when something failed and 2 when a file could not be checked.

## Limits

- It cannot judge taste, framing, spelling or colour. Watch your video too.
- Caption timing is measured from the loudness of the voice. Loud music under the voice makes it unreliable.
- The limits suit online video. Broadcast has its own rules.

## Help out

Wrong or missed findings are the most useful reports: see [CONTRIBUTING.md](CONTRIBUTING.md).

Licence: [MIT](LICENSE)
