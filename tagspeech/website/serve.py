#!/usr/bin/env python3
"""Static server for the viewer, plus an endpoint that slices cut audio.

Why not just symlink the AMI audio tree and let <audio> seek into it: each AMI
meeting is one ~1500s wav (~48 MB at 16 kHz mono), and http.server does not
implement Range, so the browser would download the whole meeting before it could
play a 40s cut. Slicing here sends ~1 MB instead and starts instantly.

    GET /api/audio?cut=<cut_id>[&s=<sec>&e=<sec>]

s/e are offsets *within the cut*, matching the timestamps shown in the page, so
a single reference segment can be auditioned. Omit them to play the whole cut.

The client never supplies a path. Cut ids are looked up in data/audio.json and
anything not in that table is refused, so this cannot be walked into an
arbitrary file read.
"""

import argparse
import io
import json
import logging
import re
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
AUDIO = {}

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


@lru_cache(maxsize=64)
def _info(path):
    import soundfile as sf
    i = sf.info(path)
    return i.samplerate, i.frames


def slice_wav(src, start_s, end_s):
    """PCM16 wav bytes for [start_s, end_s) of src, clamped to the file."""
    import numpy as np
    import soundfile as sf

    sr, frames = _info(src)
    a = max(0, int(round(start_s * sr)))
    b = min(frames, int(round(end_s * sr)))
    if b <= a:
        return None, sr
    data, _ = sf.read(src, start=a, stop=b, dtype="int16", always_2d=True)
    data = data[:, :1]  # AMI SDM is single channel; take the first if more
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), sr


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, fmt, *args):   # keep the console readable
        if "/api/" in (self.path or ""):
            logging.info(fmt % args)

    def end_headers(self):
        # Without this the page has no Cache-Control at all, so browsers fall
        # back to heuristic freshness and can sit on a stale index.html for
        # hours after an edit. no-cache still allows 304s, so it stays cheap.
        # Skipped for /api/, which sets its own max-age on the audio slices.
        if "/api/" not in (self.path or ""):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if urlparse(self.path).path == "/api/audio":
            return self.audio()
        return super().do_GET()

    def audio(self):
        q = parse_qs(urlparse(self.path).query)
        cut_id = (q.get("cut") or [""])[0]
        entry = AUDIO.get(cut_id)
        if entry is None:
            return self.send_error(404, "unknown cut id")

        # offsets are relative to the cut; clamp into it so a bad query cannot
        # read neighbouring speech from the same recording
        try:
            s = float((q.get("s") or ["0"])[0])
            e = float((q.get("e") or [str(entry["dur"])])[0])
        except ValueError:
            return self.send_error(400, "bad s/e")
        s = max(0.0, min(s, entry["dur"]))
        e = max(s, min(e, entry["dur"]))

        try:
            wav, _ = slice_wav(entry["src"], entry["off"] + s, entry["off"] + e)
        except Exception as ex:
            logging.warning(f"{cut_id}: {ex}")
            return self.send_error(500, "audio read failed")
        if wav is None:
            return self.send_error(400, "empty span")

        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(wav)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--bind", default="127.0.0.1")
    args = ap.parse_args()

    if not (HERE / "data" / "corpora.json").exists():
        raise SystemExit("data/ is empty -- run: python3 build_data.py")

    # One audio index per corpus; cut ids are unique across corpora, so the
    # endpoint can serve them from a single merged table.
    audio_files = sorted((HERE / "data").glob("*/audio.json"))
    if audio_files:
        for p in audio_files:
            AUDIO.update(json.loads(p.read_text()))
        try:
            import soundfile  # noqa: F401
            logging.info(f"audio: {len(AUDIO)} cuts playable")
        except ImportError:
            AUDIO.clear()
            logging.warning("soundfile not installed -- playback disabled")
    else:
        logging.warning("no data/*/audio.json -- playback disabled")

    logging.info(f"http://{args.bind}:{args.port}/   (Ctrl-C to stop)")
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
