"""
ws_test_client.py - test client for gpu/server.py (step 4 of the web plan). Not a browser: it sends no Origin header.

Streams a wav file to ws://127.0.0.1:8765/ws in real-time-sized chunks (20 ms of 16 kHz mono int16 PCM), then
silence (the server's silence_ms + 1 s, from its ready message) so the turn ends. Prints every message it receives,
checks each audio header against the binary frame after it (seq order, byte_length), and saves the reply audio to a
wav (default gpu/outputs/ws_reply.wav; gpu/outputs and *.wav are git-ignored). Exits after turn_result + listening,
session_end, or an error that closes the connection.

    python gpu/ws_test_client.py --wav data/my_voice_v2/01_happy.wav --user sathwik --consent
    python gpu/ws_test_client.py --wav data/my_voice_v2/01_happy.wav --user sathwik      (no consent: refused)
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
SAMPLE_RATE = 16000
CHUNK_MS = 20
DEFAULT_OUT = HERE / "outputs" / "ws_reply.wav"


def load_pcm16(path) -> bytes:
    """Any wav -> 16 kHz mono int16 little-endian bytes."""
    import librosa

    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class Receiver(threading.Thread):
    """Reads every message, prints it, pairs each audio header with the binary frame after it."""

    def __init__(self, ws, print_fn=print):
        super().__init__(daemon=True)
        self.ws, self.print = ws, print_fn
        self.ready = threading.Event()      # ready (or a refusal) arrived
        self.done = threading.Event()       # the turn is over, or the connection closed
        self.ready_msg = None
        self.chunks = []                    # (sample_rate, int16 array)
        self.problems = []
        self.got_result = False
        self._expect = None                 # the audio header waiting for its binary frame
        self._next_seq = 0

    def run(self):
        from websockets.exceptions import ConnectionClosed

        try:
            while True:
                msg = self.ws.recv()
                if isinstance(msg, bytes):
                    self._binary(msg)
                    continue
                m = json.loads(msg)
                self._json(m)
                if self.done.is_set():
                    return
        except ConnectionClosed as e:
            self.print(f"[closed] code {e.rcvd.code if e.rcvd else None} {e.rcvd.reason if e.rcvd else ''}")
        finally:
            self.ready.set()
            self.done.set()

    def _json(self, m):
        kind = m.get("type")
        if self._expect is not None:
            self.problems.append(f"{kind} arrived between audio header seq {self._expect['seq']} and its frame")
        if kind == "audio":
            self.print(f"[audio] seq {m['seq']}  {m['sample_rate']} Hz  {m['byte_length']} bytes  text {m['text']!r}")
            if m["seq"] != self._next_seq:
                self.problems.append(f"audio seq {m['seq']}, expected {self._next_seq}")
            self._next_seq = m["seq"] + 1
            self._expect = m
            return
        self.print(f"[{kind}] " + json.dumps({k: v for k, v in m.items() if k != "type"}))
        if kind == "ready":
            self.ready_msg = m
            self.ready.set()
        elif kind == "thinking":
            self._next_seq = 0
        elif kind == "turn_result":
            self.got_result = True
        elif kind == "listening" and self.got_result:
            self.done.set()
        elif kind == "session_end":
            self.done.set()
        elif kind == "error" and not self.ready.is_set():
            self.ready.set()

    def _binary(self, data):
        if self._expect is None:
            self.problems.append(f"binary frame of {len(data)} bytes without an audio header")
            return
        if len(data) != self._expect["byte_length"]:
            self.problems.append(f"seq {self._expect['seq']}: frame is {len(data)} bytes, header said "
                                 f"{self._expect['byte_length']}")
        self.chunks.append((int(self._expect["sample_rate"]), np.frombuffer(data, dtype="<i2")))
        self._expect = None


def save_reply(chunks, out) -> "Path | None":
    """Concatenate the reply chunks (resampled to the first chunk's rate if they differ) into one wav."""
    if not chunks:
        return None
    import soundfile as sf

    sr = chunks[0][0]
    parts = []
    for rate, pcm in chunks:
        y = pcm.astype(np.float32) / 32767.0
        if rate != sr:
            import librosa

            y = librosa.resample(y, orig_sr=rate, target_sr=sr)
        parts.append(y)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), np.concatenate(parts), sr)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stream a wav to gpu/server.py and save the reply audio.")
    ap.add_argument("--wav", required=True, help="the wav to send (any rate; sent as 16 kHz mono int16)")
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--user", required=True, help="user id for the hello")
    ap.add_argument("--consent", action="store_true", help='send "consent": true (without it the server refuses)')
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time; 2.0 = twice as fast")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"reply wav (default {DEFAULT_OUT.relative_to(CODE_DIR)})")
    ap.add_argument("--timeout", type=float, default=180.0, help="give up waiting for the reply after this many s")
    args = ap.parse_args(argv)

    wav = Path(args.wav)
    if not wav.is_absolute() and not wav.is_file():
        wav = CODE_DIR / wav
    if not wav.is_file():
        ap.error(f"wav file not found: {args.wav}")
    if args.speed <= 0:
        ap.error("--speed must be > 0")
    pcm = load_pcm16(wav)
    step = SAMPLE_RATE * CHUNK_MS // 1000 * 2               # bytes per 20 ms chunk
    pause = CHUNK_MS / 1000.0 / args.speed

    from websockets.sync.client import connect

    print(f"connecting to {args.url} ...")
    with connect(args.url, max_size=None) as ws:
        rx = Receiver(ws)
        rx.start()
        ws.send(json.dumps({"type": "hello", "user_id": args.user, "consent": bool(args.consent)}))
        rx.ready.wait(timeout=30)
        if rx.ready_msg is None:
            rx.done.wait(timeout=5)
            print("not accepted by the server (see the messages above)")
            return 1
        silence_ms = float(rx.ready_msg.get("silence_ms", 800)) + 1000.0
        silence = bytes(int(SAMPLE_RATE * silence_ms / 1000) * 2)
        print(f"sending {wav.name}: {len(pcm) / 2 / SAMPLE_RATE:.1f} s of audio + {silence_ms / 1000:.1f} s of silence "
              f"in {CHUNK_MS} ms chunks (speed {args.speed}x)")
        t0 = time.perf_counter()
        for data in (pcm, silence):
            for i in range(0, len(data), step):
                if rx.done.is_set():
                    break
                ws.send(data[i:i + step])
                time.sleep(pause)
        print(f"sent in {time.perf_counter() - t0:.1f} s; waiting for the reply ...")
        if not rx.done.wait(timeout=args.timeout):
            print(f"no reply within {args.timeout:.0f} s")
    for p in rx.problems:
        print(f"PROBLEM: {p}")
    out = save_reply(rx.chunks, args.out)
    if out:
        seconds = sum(len(pcm) / rate for rate, pcm in rx.chunks)
        print(f"saved {len(rx.chunks)} audio chunk(s), {seconds:.1f} s, to {out}")
    else:
        print("no audio received")
    return 0 if rx.got_result and not rx.problems else 1


if __name__ == "__main__":
    sys.exit(main())
