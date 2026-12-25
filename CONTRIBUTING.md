# Helping with reelcheck

**Wrong result?** Open an issue with the output of `reelcheck VIDEO --json` and what you see in the video at that time.
Do not upload a client's video. A short clip you made yourself helps most.

**Code:**

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

- For anything larger than a bug fix, open an issue first.
- One change per pull request, with a test that fails without it. Tests make their own videos with ffmpeg.
- A check must be quiet on good videos. A false alarm is worse than a missed mistake.
- AI tools are fine. Say that you used them, and only send what you have read, understood and tested.
