"""
vad_turns.py - voice activity detection that ends a turn after a pause (step 3 of the web plan).

TurnDetector(settings, prob_fn) is a streaming turn detector. It never opens the microphone: feed it 16 kHz mono
audio in blocks of any size (a mic callback, browser audio from a web server, a wav file) and it returns events:
    speech_start   speech has lasted vad.min_speech_ms (shorter bursts never start a turn)
    turn_end       vad.silence_ms of silence after speech, or vad.max_turn_seconds reached (capped=True);
                   carries the turn's audio: pre-roll (vad.preroll_ms before the first speech window) + speech +
                   up to vad.preroll_ms of the following silence (so a soft last sound is not clipped)

prob_fn(window) -> speech probability for one 512-sample window (32 ms at 16 kHz, Silero's fixed window size), with
an optional prob_fn.reset(). load_silero() gives the real one (Silero VAD, ONNX, CPU); tests pass a fake.
Hysteresis as in Silero's own VADIterator: a window is speech at p >= vad.threshold and silence at
p < vad.neg_threshold; a window in between counts as neither (it neither starts speech nor extends a pause).

Settings: the vad: block of gpu/gpu_config.yaml (VadSettings.from_config; a missing key is an error).

Barge-in profile (step 7 of the web plan): TurnDetector(settings, prob_fn, barge_in=BargeInSettings) also has a
"strict" profile for while the agent's own voice is playing (gpu/server.py), so echo, a cough or an "mm-hm" does not
interrupt it. set_profile("strict" | "normal") only changes the rules; it never resets the detector, so the speech
that started a barge-in (and its pre-roll) stays in the turn. reset() forgets everything and goes back to "normal".
Strict rules change only how a turn STARTS:
    a window is speech at p >= vad.barge_in.threshold (not vad.threshold)
    vad.barge_in.min_speech_ms of speech is needed (not vad.min_speech_ms)
    while a candidate has not reached that, a run of non-speech windows (silence or in between) of
    vad.barge_in.max_gap_ms drops it (the count starts over), so scattered echo spikes never add up
Once a turn has started, it ends by the normal rules (vad.silence_ms, vad.max_turn_seconds) in either profile.
speech_start carries profile="strict" when it was decided under the strict rules. take_stats() returns and clears
the highest speech probability seen and the strict candidates dropped (the server logs them as echo diagnostics).

This module imports no torch, no sounddevice and nothing from gpu/ at import time:
    load_silero()  imports torch + silero_vad (silero_vad sets torch's global thread count to 1 when imported; the
                   count is saved before the import and restored after it, so the other CPU models keep theirs)
    MicStream      imports sounddevice + soxr when opened; it is only for the command line (the --demo below and
                   live_agent_gpu.py --vad). The detector itself never touches the microphone.

Demo (prints only: loads no Whisper / emotion model / LLM / TTS and writes no consent record, log, memory or audio):
    python gpu/vad_turns.py --demo [--preset NAME]        Ctrl+C quits
"""

import argparse
import math
import queue
import sys
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512                                   # Silero VAD's fixed window at 16 kHz
WINDOW_MS = 1000.0 * WINDOW / SAMPLE_RATE      # 32 ms
CONFIG_KEYS = ("threshold", "neg_threshold", "silence_ms", "min_speech_ms", "max_turn_seconds", "preroll_ms")
BARGE_IN_KEYS = ("threshold", "min_speech_ms", "max_gap_ms")
IDLE, CANDIDATE, SPEECH = "idle", "candidate", "speech"
NORMAL, STRICT = "normal", "strict"


# ---------------------------------------------------------------------------------------------
# Settings and events
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class VadSettings:
    threshold: float          # a window is speech at or above this probability
    neg_threshold: float      # ... and silence below this one (in between: neither)
    silence_ms: float         # this much silence after speech ends the turn
    min_speech_ms: float      # speech must last this long before a turn starts (shorter bursts are ignored)
    max_turn_seconds: float   # a turn is force-ended (capped) at this length
    preroll_ms: float         # audio kept before the first speech window (and after the last one)

    @classmethod
    def from_config(cls, cfg) -> "VadSettings":
        """From the vad: block of a loaded config (device.load_config). Every key is required."""
        vad = (cfg or {}).get("vad")
        if not isinstance(vad, dict):
            raise ValueError("config has no vad: block (see base.vad in gpu/gpu_config.yaml)")
        missing = [k for k in CONFIG_KEYS if k not in vad]
        if missing:
            raise ValueError(f"vad config is missing {missing} (see base.vad in gpu/gpu_config.yaml)")
        s = cls(**{k: float(vad[k]) for k in CONFIG_KEYS})
        if not 0.0 < s.neg_threshold <= s.threshold < 1.0:
            raise ValueError(f"vad: need 0 < neg_threshold <= threshold < 1, got {s.neg_threshold}, {s.threshold}")
        if min(s.silence_ms, s.min_speech_ms, s.max_turn_seconds) <= 0 or s.preroll_ms < 0:
            raise ValueError("vad: silence_ms, min_speech_ms and max_turn_seconds must be > 0, preroll_ms >= 0")
        return s

    def windows(self, ms) -> int:
        """Whole 32 ms windows needed to cover ms (at least 1)."""
        return max(1, math.ceil(ms / WINDOW_MS - 1e-9))


@dataclass(frozen=True)
class BargeInSettings:
    """The strict profile: the vad.barge_in: block (used only while the agent's voice is playing)."""
    threshold: float          # a window counts as speech at or above this probability (strict)
    min_speech_ms: float      # this much speech is needed before a barge-in starts
    max_gap_ms: float         # a candidate is dropped after this much non-speech in a row

    @classmethod
    def from_config(cls, cfg) -> "BargeInSettings":
        """From vad.barge_in of a loaded config. Every key is required; the strict threshold must be at least
        vad.threshold (it is the stricter of the two) and below 1."""
        vad = (cfg or {}).get("vad")
        block = vad.get("barge_in") if isinstance(vad, dict) else None
        if not isinstance(block, dict):
            raise ValueError("config has no vad.barge_in: block (see base.vad.barge_in in gpu/gpu_config.yaml)")
        missing = [k for k in BARGE_IN_KEYS if k not in block]
        if missing:
            raise ValueError(f"vad.barge_in config is missing {missing} (see base.vad.barge_in in gpu/gpu_config.yaml)")
        b = cls(**{k: float(block[k]) for k in BARGE_IN_KEYS})
        normal = float(vad.get("threshold", 0.0))
        if not normal <= b.threshold < 1.0:
            raise ValueError(f"vad.barge_in: need vad.threshold ({normal}) <= threshold < 1, got {b.threshold}")
        if b.min_speech_ms <= 0 or b.max_gap_ms <= 0:
            raise ValueError("vad.barge_in: min_speech_ms and max_gap_ms must be > 0")
        return b


@dataclass
class VadEvent:
    """kind "speech_start" or "turn_end". Times are seconds of stream time (audio fed since the last reset).
    t       when the event was decided (end of the window that decided it)
    start   first speech window of the turn
    turn_end only: audio (float32, 16 kHz, pre-roll included), audio_start (stream time of audio[0]),
                   end (stream time where audio stops), capped, speech_seconds (windows scored as speech).
    profile "strict" on a speech_start decided under the barge-in rules, else "normal"."""
    kind: str
    t: float
    start: float
    audio: "np.ndarray | None" = None
    audio_start: "float | None" = None
    end: "float | None" = None
    capped: bool = False
    speech_seconds: "float | None" = None
    profile: str = NORMAL

    @property
    def duration(self) -> "float | None":
        return None if self.audio is None else self.audio.size / SAMPLE_RATE


# ---------------------------------------------------------------------------------------------
# The detector (no microphone, no torch)
# ---------------------------------------------------------------------------------------------

def _as_float32(samples) -> np.ndarray:
    y = np.asarray(samples)
    if np.issubdtype(y.dtype, np.integer):                  # int PCM -> [-1, 1]
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1:
        raise ValueError(f"feed 16 kHz MONO audio as a 1-D array, got shape {y.shape}")
    return y


class TurnDetector:
    """Streaming turn detector. feed(samples) -> [VadEvent]; flush() ends a turn in progress; reset() starts over.
    barge_in: BargeInSettings for the strict profile (set_profile("strict")); None = normal profile only."""

    def __init__(self, settings: VadSettings, prob_fn, barge_in: "BargeInSettings | None" = None):
        self.s = settings
        self.b = barge_in
        self.prob_fn = prob_fn
        self.silence_windows = settings.windows(settings.silence_ms)
        self.min_speech_windows = settings.windows(settings.min_speech_ms)
        self.preroll_samples = int(round(settings.preroll_ms * SAMPLE_RATE / 1000))
        self.max_turn_samples = int(round(settings.max_turn_seconds * SAMPLE_RATE))
        if barge_in is not None:
            self.strict_min_speech_windows = settings.windows(barge_in.min_speech_ms)
            self.max_gap_windows = settings.windows(barge_in.max_gap_ms)
        self.reset()

    # -- state --

    def set_profile(self, profile):
        """"strict" (barge-in rules, needs barge_in settings) or "normal". Changes the rules only: nothing is reset,
        so a turn being collected (and its pre-roll) carries on under the new rules."""
        if profile not in (NORMAL, STRICT):
            raise ValueError(f"profile must be {NORMAL!r} or {STRICT!r}, got {profile!r}")
        if profile == STRICT and self.b is None:
            raise ValueError("strict profile needs barge_in settings (TurnDetector(..., barge_in=BargeInSettings))")
        self.profile = profile

    def take_stats(self) -> dict:
        """{"peak_prob": highest speech probability since the last call (None if no window), "rejected_candidates":
        strict candidates dropped since the last call}; both are cleared."""
        out = {"peak_prob": None if self._peak is None else round(self._peak, 4), "rejected_candidates": self._rejected}
        self._peak, self._rejected = None, 0
        return out

    def reset(self):
        """Forget everything (state, buffers, stream clock, stats) and reset prob_fn's own state if it has one.
        The profile goes back to "normal"."""
        if hasattr(self.prob_fn, "reset"):
            self.prob_fn.reset()
        self.profile = NORMAL
        self._peak, self._rejected = None, 0
        self.state = IDLE
        self.pos = 0                                   # stream samples processed (whole windows)
        self._buf = np.zeros(0, dtype=np.float32)      # samples not yet making a whole window
        self._history = np.zeros(0, dtype=np.float32)  # idle: the last preroll_samples heard (the next pre-roll)
        self._clear_turn()

    def _clear_turn(self):
        self._pre = np.zeros(0, dtype=np.float32)      # pre-roll of the turn being collected
        self._wins = []                                 # windows since the first speech window
        self._start = None                              # stream sample of the first speech window
        self._speech = 0                                # windows scored as speech
        self._silence_run = 0                           # silence windows in a row
        self._gap_run = 0                               # non-speech windows in a row (strict candidates only)
        self._last_speech = 0                           # windows up to and including the last speech window

    @property
    def in_turn(self) -> bool:
        return self.state == SPEECH

    # -- input --

    def feed(self, samples) -> list:
        """16 kHz mono samples (any block size; int PCM is scaled to [-1, 1]). Returns the events they caused."""
        y = _as_float32(samples)
        self._buf = np.concatenate([self._buf, y]) if self._buf.size else y.copy()
        events = []
        n = self._buf.size // WINDOW
        for i in range(n):
            events += self._window(self._buf[i * WINDOW:(i + 1) * WINDOW])
        self._buf = self._buf[n * WINDOW:].copy()
        return events

    def flush(self) -> list:
        """End of the stream (e.g. a web client stopped sending): a turn in progress ends now (not capped);
        a candidate shorter than min_speech_ms is dropped. Samples short of a whole window are discarded."""
        events = [self._end_turn(capped=False)] if self.state == SPEECH else []
        if self.state == CANDIDATE:
            self._to_idle(np.concatenate([self._pre, *self._wins]))
        self._buf = np.zeros(0, dtype=np.float32)
        return events

    # -- one window --

    def _window(self, x) -> list:
        p = float(self.prob_fn(x))
        self.pos += WINDOW
        self._peak = p if self._peak is None else max(self._peak, p)
        strict = self.profile == STRICT and self.state != SPEECH     # strict rules only decide whether a turn starts
        is_speech = p >= (self.b.threshold if strict else self.s.threshold)
        is_silence = p < self.s.neg_threshold

        if self.state == IDLE:
            if is_speech:
                self.state = CANDIDATE
                self._pre = self._history[-self.preroll_samples:] if self.preroll_samples else self._pre
                self._start = self.pos - WINDOW
                self._wins, self._speech, self._silence_run, self._last_speech = [x.copy()], 1, 0, 1
                self._gap_run = 0
                return self._promote_if_ready(strict)
            self._remember(x)
            return []

        self._wins.append(x.copy())
        if is_speech:
            self._speech += 1
            self._silence_run = 0
            self._gap_run = 0
            self._last_speech = len(self._wins)
        else:
            self._gap_run += 1
            if is_silence:
                self._silence_run += 1

        if self.state == CANDIDATE:
            if (self._silence_run >= self.silence_windows or self._turn_samples() >= self.max_turn_samples
                    or (strict and self._gap_run >= self.max_gap_windows)):
                if strict:
                    self._rejected += 1
                self._to_idle(np.concatenate([self._pre, *self._wins]))      # a short burst: ignored
                return []
            return self._promote_if_ready(strict)

        # SPEECH
        if self._silence_run >= self.silence_windows:
            return [self._end_turn(capped=False)]
        if self._turn_samples() >= self.max_turn_samples:
            return [self._end_turn(capped=True)]
        return []

    def _turn_samples(self) -> int:
        return len(self._wins) * WINDOW

    def _promote_if_ready(self, strict=False) -> list:
        if self._speech < (self.strict_min_speech_windows if strict else self.min_speech_windows):
            return []
        self.state = SPEECH
        return [VadEvent("speech_start", t=self.pos / SAMPLE_RATE, start=self._start / SAMPLE_RATE,
                         profile=STRICT if strict else NORMAL)]

    def _remember(self, x):
        if self.preroll_samples:
            self._history = np.concatenate([self._history, x])[-self.preroll_samples:]

    def _to_idle(self, heard):
        self.state = IDLE
        self._history = heard[-self.preroll_samples:] if self.preroll_samples else np.zeros(0, dtype=np.float32)
        self._clear_turn()

    def _end_turn(self, capped) -> VadEvent:
        wins = np.concatenate(self._wins) if self._wins else np.zeros(0, dtype=np.float32)
        if capped:
            body, rest = wins, np.zeros(0, dtype=np.float32)
        else:
            speech_end = self._last_speech * WINDOW
            post = min(self.preroll_samples, wins.size - speech_end)
            body, rest = wins[:speech_end + post], wins[speech_end + post:]
        audio = np.concatenate([self._pre, body]).astype(np.float32)
        audio_start = (self._start - self._pre.size) / SAMPLE_RATE
        ev = VadEvent("turn_end", t=self.pos / SAMPLE_RATE, start=self._start / SAMPLE_RATE, audio=audio,
                      audio_start=audio_start, end=audio_start + audio.size / SAMPLE_RATE, capped=capped,
                      speech_seconds=round(self._speech * WINDOW / SAMPLE_RATE, 3))
        self._to_idle(rest if not capped else np.zeros(0, dtype=np.float32))
        return ev


# ---------------------------------------------------------------------------------------------
# Silero VAD (the real prob_fn)
# ---------------------------------------------------------------------------------------------

class SileroScorer:
    """prob_fn for TurnDetector: Silero's speech probability for one 512-sample window; reset() clears its state."""

    def __init__(self, model):
        self.model = model

    def __call__(self, window) -> float:
        import torch

        x = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))
        with torch.no_grad():
            return float(self.model(x, SAMPLE_RATE))

    def reset(self):
        self.model.reset_states()


def load_silero(onnx=True) -> SileroScorer:
    """Silero VAD from the installed silero-vad package (model files ship inside it: no download, no cache folder).
    onnx=True (default) runs it on onnxruntime (already pinned for chroma); onnx=False uses the TorchScript model
    (torch.jit.load, deprecated in torch 2.15). silero_vad/model.py calls torch.set_num_threads(1) when it is first
    imported, which would slow every other CPU model in the process: the thread count is restored here."""
    import torch

    threads = torch.get_num_threads()
    try:
        import silero_vad   # noqa: PLC0415  (sets torch's thread count to 1 on first import)

        model = silero_vad.load_silero_vad(onnx=onnx)
    finally:
        torch.set_num_threads(threads)
    return SileroScorer(model)


# ---------------------------------------------------------------------------------------------
# Microphone (command line only: the --demo below and live_agent_gpu.py --vad)
# ---------------------------------------------------------------------------------------------

class MicStream:
    """The default microphone as 16 kHz mono float32 blocks: recorded at the mic's own rate (always supported, like
    scripts/record.py) and resampled with soxr's streaming resampler (no clicks at block edges).
        with MicStream() as mic:
            block = mic.read()      # None if nothing arrived within the timeout (keeps Ctrl+C responsive)
    The stream is open only inside the with block. sd = a sounddevice-like module (tests pass a fake)."""

    def __init__(self, sd=None, block_ms=32, timeout=0.1):
        self.sd, self.block_ms, self.timeout = sd, block_ms, timeout
        self.stream = self.resampler = None
        self.mic_sr = None
        self.overflows = 0
        self._q = queue.Queue()

    def __enter__(self):
        if self.sd is None:
            import sounddevice as sd

            self.sd = sd
        self.mic_sr = int(self.sd.query_devices(kind="input")["default_samplerate"])
        if self.mic_sr != SAMPLE_RATE:
            import soxr

            self.resampler = soxr.ResampleStream(self.mic_sr, SAMPLE_RATE, 1, dtype="float32")
        self.stream = self.sd.InputStream(samplerate=self.mic_sr, channels=1, dtype="float32",
                                          blocksize=max(1, int(self.mic_sr * self.block_ms / 1000)),
                                          callback=self._callback)
        self.stream.start()
        return self

    def _callback(self, indata, frames, time_info, status):
        if status:
            self.overflows += 1
        self._q.put(np.asarray(indata, dtype=np.float32).reshape(-1).copy())

    def read(self):
        try:
            block = self._q.get(timeout=self.timeout)
        except queue.Empty:
            return None
        return self.resampler.resample_chunk(block) if self.resampler is not None else block

    def __exit__(self, *exc):
        if self.stream is not None:
            try:
                self.stream.stop()
            finally:
                self.stream.close()
            self.stream = None
        return False


def listen_turn(detector, mic=None, on_speech=None) -> VadEvent:
    """Open the mic, feed the detector until a turn ends, close the mic, return the turn_end event.
    detector.reset() first, so every turn starts clean (the mic was closed in between). mic: a MicStream-like
    context manager (default MicStream()); on_speech(event) is called on speech_start."""
    detector.reset()
    with (mic if mic is not None else MicStream()) as m:
        while True:
            block = m.read()
            if block is None or not len(block):
                continue
            for ev in detector.feed(block):
                if ev.kind == "speech_start" and on_speech is not None:
                    on_speech(ev)
                elif ev.kind == "turn_end":
                    return ev


# ---------------------------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------------------------

def demo(preset=None, print_fn=print, listen_fn=None, scorer=None) -> int:
    """Real mic -> detector -> printed events, until Ctrl+C. Loads only the config and Silero; writes nothing."""
    from device import load_config

    cfg = load_config(preset)
    settings = VadSettings.from_config(cfg)
    detector = TurnDetector(settings, scorer if scorer is not None else load_silero())
    listen_fn = listen_fn or (lambda: listen_turn(detector, on_speech=lambda ev: print_fn(
        f"  speech start   (at {ev.start:.2f} s, reported {ev.t:.2f} s)")))
    print_fn(f"VAD demo (preset {cfg['preset']}): threshold {settings.threshold}, neg_threshold "
             f"{settings.neg_threshold}, silence_ms {settings.silence_ms:g}, min_speech_ms {settings.min_speech_ms:g}, "
             f"max_turn_seconds {settings.max_turn_seconds:g}, preroll_ms {settings.preroll_ms:g}")
    print_fn("Talk; a pause ends the turn. Nothing is recorded to disk. Ctrl+C quits.")
    turns = 0
    try:
        while True:
            print_fn("\n[listening]")
            ev = listen_fn()
            turns += 1
            print_fn(f"  turn end       length {ev.duration:.2f} s (speech {ev.speech_seconds:.2f} s, pre-roll "
                     f"{ev.start - ev.audio_start:.2f} s)" + ("   CAPPED at max_turn_seconds" if ev.capped else ""))
    except KeyboardInterrupt:
        print_fn(f"\nStopped after {turns} turn(s).")
        return 0


def _main():
    ap = argparse.ArgumentParser(description="Silero VAD turn detector (step 3 of the web plan).")
    ap.add_argument("--demo", action="store_true", help="real mic, print speech start / turn end; Ctrl+C quits")
    ap.add_argument("--preset", help="preset name (default: $AGENT_PRESET, else smoke_cpu); only vad: is used")
    args = ap.parse_args()
    if not args.demo:
        ap.print_help()
        return 0
    try:
        return demo(args.preset)
    except (ValueError, ImportError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_main())
