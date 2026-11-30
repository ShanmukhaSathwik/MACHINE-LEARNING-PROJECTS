"""
test_vad_turns.py - step 3 of the web plan: gpu/vad_turns.py (Silero VAD turn detector), live_agent_gpu --vad,
and the emotion model keeping the LAST ser.max_seconds of a long turn.

No microphone, no GPU, no model download (Silero's model files ship inside the silero-vad package).
  - Timing logic: a fake prob_fn that calls a window speech when it is loud, so silence + tone bursts give exact,
    repeatable timings (real Silero rightly scores tones and noise as non-speech, so it cannot be driven by them).
  - Real Silero: silence / noise / tones never start a turn; the thread-count guard; real speech from
    data/my_voice_v2 (not tracked in git: those tests skip with a reason when the clips are missing).
  - Command line: MicStream on a fake sounddevice at 48 kHz, listen_turn, vad_loop on the test_live_agent stubs,
    and the --demo on fakes.
"""
import dataclasses
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import live_agent_gpu
import vad_turns
from device import load_config
from vad_turns import SAMPLE_RATE as SR, WINDOW, BargeInSettings, TurnDetector, VadEvent, VadSettings

CODE_DIR = Path(__file__).resolve().parent.parent
CLIPS = CODE_DIR / "data" / "my_voice_v2"
CLIP_A, CLIP_B = CLIPS / "02_happy.wav", CLIPS / "05_sad.wav"
SETTINGS = dataclasses.replace(VadSettings.from_config(load_config("smoke_cpu")), silence_ms=800.0)
# the timing tests below are written for an 800 ms pause; the config's own value is checked in
# test_settings_are_read_from_the_config_file


# ---------------------------------------------------------------- synthetic audio + fake prob_fn

def sil(ms):
    return np.zeros(int(ms * SR / 1000), dtype=np.float32)


def tone(ms, amp=0.3, hz=220.0):
    t = np.arange(int(ms * SR / 1000)) / SR
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def cat(*parts):
    return np.concatenate(parts).astype(np.float32)


class LoudProb:
    """Fake Silero: loud window (RMS > 0.05) -> 0.95 speech; quiet hum (RMS > 0.005) -> 0.40, between the two
    thresholds; silence -> 0.02. Counts reset() calls."""

    def __init__(self):
        self.resets = 0

    def __call__(self, x):
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        return 0.95 if rms > 0.05 else 0.40 if rms > 0.005 else 0.02

    def reset(self):
        self.resets += 1


def detector(**overrides):
    return TurnDetector(dataclasses.replace(SETTINGS, **overrides), LoudProb())


def run(det, y, chunk=None, flush=False):
    events = []
    if chunk is None:
        events += det.feed(y)
    else:
        for i in range(0, len(y), chunk):
            events += det.feed(y[i:i + chunk])
    if flush:
        events += det.flush()
    return events


def ends(events):
    return [e for e in events if e.kind == "turn_end"]


def at(seconds):
    return int(round(seconds * SR))


# Times below are multiples of one window (32 ms), so every boundary is exact.

def test_pause_longer_than_silence_ms_ends_the_turn_at_the_right_place_with_preroll():
    y = cat(sil(640), tone(960), sil(1280))                     # speech 0.640 - 1.600 s
    events = run(detector(), y)
    assert [e.kind for e in events] == ["speech_start", "turn_end"]
    start, end = events
    assert start.start == pytest.approx(0.640)
    assert start.t == pytest.approx(0.640 + 0.320)               # reported once min_speech_ms (10 windows) is reached
    assert end.t == pytest.approx(1.600 + 0.800)                 # ends silence_ms after the last speech window
    assert end.capped is False and end.speech_seconds == pytest.approx(0.960)
    assert end.audio_start == pytest.approx(0.640 - 0.300)       # pre-roll: 300 ms before speech
    assert end.end == pytest.approx(1.600 + 0.300)               # ... and 300 ms after it
    assert np.array_equal(end.audio, y[at(0.340):at(1.900)])     # exactly that stretch of the stream
    assert not end.audio[:at(0.300)].any() and end.audio[at(0.300) + 1] != 0   # first sample of speech is kept


def test_pause_shorter_than_silence_ms_does_not_end_the_turn():
    y = cat(sil(640), tone(960), sil(768), tone(640), sil(1280))  # 768 ms pause < 800 ms
    turns = ends(run(detector(), y))
    assert len(turns) == 1
    assert turns[0].start == pytest.approx(0.640) and turns[0].end == pytest.approx(0.640 + 0.960 + 0.768 + 0.640 + 0.3)
    assert np.array_equal(turns[0].audio, y[at(0.340):at(3.308)])


def test_pause_of_exactly_silence_ms_ends_the_turn():
    y = cat(sil(640), tone(960), sil(800), tone(640), sil(1280))
    assert len(ends(run(detector(), y))) == 2


@pytest.mark.parametrize("burst_ms, turns", [(192, 0), (288, 0), (320, 1)])
def test_burst_shorter_than_min_speech_ms_is_ignored(burst_ms, turns):
    events = run(detector(), cat(sil(640), tone(burst_ms), sil(1280)))
    assert len(ends(events)) == turns
    assert len([e for e in events if e.kind == "speech_start"]) == turns   # an ignored burst emits nothing at all


def test_ignored_burst_still_serves_as_preroll_for_the_next_turn():
    y = cat(sil(640), tone(128), sil(1280), tone(640), sil(1280))
    turns = ends(run(detector(), y))
    assert len(turns) == 1 and turns[0].start == pytest.approx(2.048)
    assert turns[0].audio_start == pytest.approx(2.048 - 0.300)


def test_continuous_speech_past_max_turn_seconds_is_force_ended_and_capped():
    y = cat(sil(640), tone(61_000), sil(1280))                    # default max_turn_seconds 60
    events = run(detector(), y, chunk=16_000, flush=True)
    turns = ends(events)
    assert turns[0].capped is True
    assert turns[0].start == pytest.approx(0.640) and turns[0].t == pytest.approx(60.640)
    assert turns[0].duration == pytest.approx(60.0 + 0.3)          # pre-roll + exactly max_turn_seconds of speech
    assert len(turns) == 2 and turns[1].capped is False             # the user kept talking: a new turn follows
    assert turns[1].start == pytest.approx(60.640) and turns[1].audio_start == pytest.approx(60.640)  # no overlap


def test_cap_follows_the_setting():
    turns = ends(run(detector(max_turn_seconds=2), cat(tone(3200), sil(1280))))
    # rounded up to whole 32 ms windows: 2 s = 62.5 windows -> 63 windows = 2.016 s (60 s is exactly 1875 windows)
    assert turns[0].capped and turns[0].duration == pytest.approx(63 * WINDOW / SR)


def test_any_block_size_gives_the_same_events():
    y = cat(sil(500), tone(900), sil(400), tone(700), sil(1500), tone(100), sil(900), tone(2000), sil(1000))
    whole = run(detector(), y)
    for chunk in (37, 160, 512, 1000, 4096):
        got = run(detector(), y, chunk=chunk)
        assert [(e.kind, e.t, e.start, e.capped) for e in got] == [(e.kind, e.t, e.start, e.capped) for e in whole]
        assert all(np.array_equal(a.audio, b.audio) for a, b in zip(ends(got), ends(whole)))


def test_in_between_probabilities_neither_start_nor_end_speech():
    hum = lambda ms: tone(ms, amp=0.01)                            # noqa: E731  (fake p = 0.40)
    assert run(detector(), cat(hum(2000), sil(1280))) == []         # never starts a turn
    turns = ends(run(detector(), cat(tone(640), hum(1600), tone(640), sil(1280))))
    assert len(turns) == 1                                          # 1.6 s of "maybe" does not end it


def test_int16_input_flush_and_reset():
    y16 = (cat(sil(640), tone(960)) * 32767).astype(np.int16)
    det = detector()
    assert [e.kind for e in det.feed(y16)] == ["speech_start"] and det.in_turn
    flushed = det.flush()                                           # stream stopped mid-turn
    assert len(flushed) == 1 and flushed[0].kind == "turn_end" and not flushed[0].capped
    det.feed(tone(160))                                             # a candidate only
    assert det.flush() == []
    resets = det.prob_fn.resets
    det.reset()
    assert det.prob_fn.resets == resets + 1 and det.pos == 0 and det.state == "idle"
    with pytest.raises(ValueError, match="MONO"):
        det.feed(np.zeros((512, 2), dtype=np.float32))


# ---------------------------------------------------------------- settings from the config file

def test_settings_are_read_from_the_config_file():
    raw = yaml.safe_load((CODE_DIR / "gpu" / "gpu_config.yaml").read_text(encoding="utf-8"))["base"]["vad"]
    raw = {k: v for k, v in raw.items() if k != "barge_in"}        # step 7's strict profile: its own test below
    assert raw == {"threshold": 0.5, "neg_threshold": 0.35, "silence_ms": 3000, "min_speech_ms": 300,
                   "max_turn_seconds": 60, "preroll_ms": 300}
    for preset in ("smoke_cpu", "gpu_12gb", "gpu_16gb", "gpu_24gb"):
        s = VadSettings.from_config(load_config(preset))
        assert dataclasses.asdict(s) == {k: float(v) for k, v in raw.items()}
    det = TurnDetector(VadSettings.from_config(load_config("smoke_cpu")), LoudProb())
    assert (det.silence_windows, det.min_speech_windows, det.preroll_samples, det.max_turn_samples) == \
        (94, 10, 4800, 960_000)


def test_a_config_value_changes_the_behaviour():
    cfg = load_config("smoke_cpu")
    cfg["vad"] = {**cfg["vad"], "silence_ms": 320}
    det = TurnDetector(VadSettings.from_config(cfg), LoudProb())
    turns = ends(run(det, cat(sil(640), tone(960), sil(480), tone(640), sil(1280))))
    assert len(turns) == 2                                          # a 480 ms pause now ends the turn


def test_bad_or_missing_settings_are_refused():
    cfg = load_config("smoke_cpu")
    with pytest.raises(ValueError, match="missing"):
        VadSettings.from_config({**cfg, "vad": {k: v for k, v in cfg["vad"].items() if k != "silence_ms"}})
    with pytest.raises(ValueError, match="no vad"):
        VadSettings.from_config({k: v for k, v in cfg.items() if k != "vad"})
    with pytest.raises(ValueError, match="neg_threshold"):
        VadSettings.from_config({**cfg, "vad": {**cfg["vad"], "neg_threshold": 0.7}})
    with pytest.raises(ValueError, match="> 0"):
        VadSettings.from_config({**cfg, "vad": {**cfg["vad"], "max_turn_seconds": 0}})


# ---------------------------------------------------------------- barge-in: the strict profile (step 7)

BARGE = BargeInSettings.from_config(load_config("smoke_cpu"))


class ProbSeq:
    """Fake Silero driven by a list: the n-th window gets probs[n] (then 0.02). Feed it zeros or any signal."""

    def __init__(self, probs):
        self.probs, self.n, self.resets = list(probs), 0, 0

    def __call__(self, x):
        p = self.probs[self.n] if self.n < len(self.probs) else 0.02
        self.n += 1
        return p

    def reset(self):
        self.resets += 1


def strict_detector(probs, profile="strict", **overrides):
    det = TurnDetector(dataclasses.replace(SETTINGS, **overrides), ProbSeq(probs), barge_in=BARGE)
    det.set_profile(profile)
    return det


def windows_of(probs):
    """A signal of len(probs) windows whose samples are their own stream index (so audio slices can be checked)."""
    return (np.arange(len(probs) * WINDOW, dtype=np.float32) / 1e7)


def starts(events):
    return [e for e in events if e.kind == "speech_start"]


def test_barge_in_settings_are_read_from_the_config_file():
    raw = yaml.safe_load((CODE_DIR / "gpu" / "gpu_config.yaml").read_text(encoding="utf-8"))["base"]["vad"]["barge_in"]
    assert raw == {"threshold": 0.8, "min_speech_ms": 500, "max_gap_ms": 200}
    for preset in ("smoke_cpu", "gpu_12gb", "gpu_16gb", "gpu_24gb"):
        assert dataclasses.asdict(BargeInSettings.from_config(load_config(preset))) == \
            {"threshold": 0.8, "min_speech_ms": 500.0, "max_gap_ms": 200.0}
    det = TurnDetector(VadSettings.from_config(load_config("smoke_cpu")), LoudProb(), barge_in=BARGE)
    assert (det.strict_min_speech_windows, det.max_gap_windows) == (16, 7)     # 500 ms -> 16 windows, 200 ms -> 7
    assert det.profile == "normal"                                              # strict only when asked for


def test_bad_or_missing_barge_in_settings_are_refused():
    cfg = load_config("smoke_cpu")
    block = cfg["vad"]["barge_in"]
    with_block = lambda b: {**cfg, "vad": {**cfg["vad"], "barge_in": b}}       # noqa: E731
    with pytest.raises(ValueError, match="no vad.barge_in"):
        BargeInSettings.from_config({**cfg, "vad": {k: v for k, v in cfg["vad"].items() if k != "barge_in"}})
    with pytest.raises(ValueError, match="missing"):
        BargeInSettings.from_config(with_block({k: v for k, v in block.items() if k != "max_gap_ms"}))
    with pytest.raises(ValueError, match="vad.threshold"):
        BargeInSettings.from_config(with_block({**block, "threshold": 0.4}))   # looser than the normal 0.5
    with pytest.raises(ValueError, match="vad.threshold"):
        BargeInSettings.from_config(with_block({**block, "threshold": 1.0}))
    with pytest.raises(ValueError, match="> 0"):
        BargeInSettings.from_config(with_block({**block, "min_speech_ms": 0}))
    with pytest.raises(ValueError, match="> 0"):
        BargeInSettings.from_config(with_block({**block, "max_gap_ms": -5}))
    assert tuple(dataclasses.asdict(VadSettings.from_config(cfg))) == vad_turns.CONFIG_KEYS   # normal: block ignored


def test_set_profile_refuses_unknown_names_and_strict_without_settings():
    with pytest.raises(ValueError, match="needs barge_in"):
        detector().set_profile("strict")
    det = strict_detector([], profile="normal")
    with pytest.raises(ValueError, match="profile must be"):
        det.set_profile("loud")
    det.set_profile("strict")
    assert det.profile == "strict"


def test_echo_between_the_two_thresholds_interrupts_only_in_the_normal_profile():
    echo = [0.6] * 94                                                           # 3 s at p = 0.6
    assert strict_detector(echo).feed(np.zeros(94 * WINDOW, dtype=np.float32)) == []
    normal = strict_detector(echo, profile="normal").feed(np.zeros(94 * WINDOW, dtype=np.float32))
    assert [e.kind for e in normal] == ["speech_start"] and normal[0].profile == "normal"


@pytest.mark.parametrize("n_windows, started", [(13, False), (15, False), (16, True), (20, True)])
def test_strict_needs_min_speech_ms_of_confident_speech(n_windows, started):
    probs = [0.02] * 10 + [0.9] * n_windows + [0.02] * 10                       # 13 = 416 ms, 15 = 480, 16 = 512
    events = strict_detector(probs).feed(np.zeros(len(probs) * WINDOW, dtype=np.float32))
    assert len(starts(events)) == int(started)
    if started:
        ev = starts(events)[0]
        assert ev.profile == "strict"
        assert ev.start == pytest.approx(10 * WINDOW / SR)                       # first speech window
        assert ev.t == pytest.approx((10 + 16) * WINDOW / SR)                    # decided at the 16th one


def test_scattered_spikes_with_gaps_of_max_gap_ms_never_add_up_in_strict():
    # 3 confident windows, then 7 quiet ones (224 ms >= max_gap_ms), ten times: 30 speech windows in all
    probs = ([0.9] * 3 + [0.1] * 7) * 10
    det = strict_detector(probs)
    assert det.feed(np.zeros(len(probs) * WINDOW, dtype=np.float32)) == []
    assert det.take_stats()["rejected_candidates"] == 10
    # the normal profile has no gap rule: the same spikes start a turn (that is what the strict rule prevents)
    normal = strict_detector(probs, profile="normal").feed(np.zeros(len(probs) * WINDOW, dtype=np.float32))
    assert len(starts(normal)) == 1


def test_gaps_shorter_than_max_gap_ms_are_tolerated_and_in_between_windows_count_as_gap():
    short_gaps = ([0.9] * 4 + [0.1] * 6) * 4 + [0.02] * 10                      # 192 ms gaps: 16 speech windows
    assert len(starts(strict_detector(short_gaps).feed(np.zeros(len(short_gaps) * WINDOW, dtype=np.float32)))) == 1
    hum_gaps = ([0.9] * 4 + [0.6] * 7) * 4 + [0.02] * 10                        # 0.6 is not speech in strict
    det = strict_detector(hum_gaps)
    assert starts(det.feed(np.zeros(len(hum_gaps) * WINDOW, dtype=np.float32))) == []
    assert det.take_stats()["rejected_candidates"] == 4


def test_set_profile_does_not_reset_so_the_barge_in_turn_keeps_its_preroll_and_first_words():
    # 20 quiet windows (the pre-roll comes from these), 16 confident (barge-in), then talk on at p = 0.6 (speech by
    # the normal rules), then 800 ms of silence ends the turn
    probs = [0.02] * 20 + [0.9] * 16 + [0.6] * 10 + [0.02] * 30
    y = windows_of(probs)
    det = strict_detector(probs)
    first = det.feed(y[:36 * WINDOW])
    assert [e.kind for e in first] == ["speech_start"] and first[0].profile == "strict"
    pos, resets = det.pos, det.prob_fn.resets
    det.set_profile("normal")                                                   # what the server does next
    assert (det.pos, det.state, det.prob_fn.resets) == (pos, "speech", resets)  # nothing was reset
    turn = ends(det.feed(y[36 * WINDOW:]))
    assert len(turn) == 1
    ev = turn[0]
    assert ev.start == pytest.approx(20 * WINDOW / SR)
    assert ev.audio_start == pytest.approx(20 * WINDOW / SR - 0.300)            # 300 ms pre-roll kept
    assert ev.end == pytest.approx(46 * WINDOW / SR + 0.300)                    # the 0.6 windows are speech now
    assert np.array_equal(ev.audio, y[at(20 * WINDOW / SR - 0.300):at(46 * WINDOW / SR + 0.300)])


def test_a_started_turn_ends_by_the_normal_rules_even_if_the_profile_stays_strict():
    probs = [0.9] * 16 + [0.6] * 10 + [0.4] * 40 + [0.02] * 25 + [0.02] * 10
    det = strict_detector(probs)                                                # never switched back
    events = det.feed(np.zeros(len(probs) * WINDOW, dtype=np.float32))
    assert [e.kind for e in events] == ["speech_start", "turn_end"]
    # 0.6 extends speech (normal threshold 0.5), 0.4 is in between (no pause), then 25 windows = 800 ms of silence
    assert events[1].t == pytest.approx((16 + 10 + 40 + 25) * WINDOW / SR)
    assert events[1].speech_seconds == pytest.approx(26 * WINDOW / SR)


def test_with_barge_in_settings_the_normal_profile_behaves_exactly_as_before():
    y = cat(sil(500), tone(900), sil(400), tone(700), sil(1500), tone(100), sil(900), tone(2000), sil(1000))
    old = run(detector(), y)
    new = run(TurnDetector(SETTINGS, LoudProb(), barge_in=BARGE), y)
    assert [(e.kind, e.t, e.start, e.capped, e.profile) for e in new] == \
        [(e.kind, e.t, e.start, e.capped, e.profile) for e in old]
    assert all(np.array_equal(a.audio, b.audio) for a, b in zip(ends(new), ends(old)))


def test_take_stats_reports_and_clears_the_peak_and_reset_goes_back_to_normal():
    det = strict_detector([0.3, 0.7, 0.5] + [0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert det.take_stats() == {"peak_prob": None, "rejected_candidates": 0}    # no window yet
    det.feed(np.zeros(3 * WINDOW, dtype=np.float32))
    assert det.take_stats() == {"peak_prob": 0.7, "rejected_candidates": 0}
    assert det.take_stats() == {"peak_prob": None, "rejected_candidates": 0}    # cleared
    det.feed(np.zeros(8 * WINDOW, dtype=np.float32))                            # one strict candidate, dropped
    assert det.take_stats() == {"peak_prob": 0.9, "rejected_candidates": 1}
    det.feed(np.zeros(WINDOW, dtype=np.float32))
    det.reset()
    assert det.profile == "normal" and det.take_stats() == {"peak_prob": None, "rejected_candidates": 0}


def test_build_vad_detector_gives_the_strict_profile_from_the_preset(monkeypatch):
    monkeypatch.setattr(vad_turns, "load_silero", lambda: LoudProb())
    det = live_agent_gpu.build_vad_detector("smoke_cpu")
    assert det.b == BARGE and det.s == VadSettings.from_config(load_config("smoke_cpu"))
    det.set_profile("strict")
    assert det.profile == "strict"


# ---------------------------------------------------------------- real Silero

# find_spec, not import: importing silero_vad here would set torch's thread count to 1 for the whole test session
needs_silero = pytest.mark.skipif(importlib.util.find_spec("silero_vad") is None,
                                  reason="silero-vad not installed (pin in gpu/requirements_gpu.txt)")


@pytest.fixture(scope="module")
def scorer():
    if importlib.util.find_spec("silero_vad") is None:
        pytest.skip("silero-vad not installed (pin in gpu/requirements_gpu.txt)")
    return vad_turns.load_silero()


def _threads_after(code):
    out = subprocess.run([sys.executable, "-c", code], cwd=CODE_DIR, capture_output=True, text=True, timeout=120,
                         env={**__import__("os").environ, "PYTHONPATH": str(CODE_DIR / "gpu")})
    assert out.returncode == 0, out.stderr[-2000:]
    return int(out.stdout.strip().splitlines()[-1])


@needs_silero
def test_loading_silero_keeps_torchs_thread_count():
    """silero_vad sets torch.set_num_threads(1) on first import; load_silero restores the count. Fresh processes,
    because the import only has that effect the first time."""
    raw = "import torch; torch.set_num_threads(3); import silero_vad; print(torch.get_num_threads())"
    guarded = ("import torch; torch.set_num_threads(3); import vad_turns; vad_turns.load_silero(); "
               "print(torch.get_num_threads())")
    assert _threads_after(raw) == 1                                 # the side effect is real ...
    assert _threads_after(guarded) == 3                             # ... and load_silero undoes it


def test_real_silero_silence_noise_and_tones_never_start_a_turn(scorer):
    rng = np.random.default_rng(0)
    for name, y in {"silence": sil(3000), "noise": rng.normal(0, 0.03, 3 * SR).astype(np.float32),
                    "tone": tone(3000), "tone bursts": cat(*(cat(tone(300), sil(300)) for _ in range(5)))}.items():
        det = TurnDetector(SETTINGS, scorer)
        assert det.feed(y) == [] and det.flush() == [], name


def _clip(path):
    import librosa
    import soundfile as sf

    if not path.is_file():
        pytest.skip(f"{path.relative_to(CODE_DIR)} not found (data/ is not in git; recorded clips are local only)")
    y, sr = sf.read(str(path), dtype="float32")
    y = librosa.resample(y if y.ndim == 1 else y.mean(axis=1), orig_sr=sr, target_sr=SR)
    return librosa.effects.trim(y, top_db=30)[0].astype(np.float32)   # the clip's own leading/trailing silence off


def test_real_speech_long_pause_gives_two_turns_with_preroll(scorer):
    a, b = _clip(CLIP_A), _clip(CLIP_B)
    y = cat(sil(1000), a, sil(1500), b, sil(1500))
    turns = ends(TurnDetector(SETTINGS, scorer).feed(y))
    assert len(turns) == 2
    first, second = turns
    assert first.start == pytest.approx(1.0, abs=0.2)                       # Silero hears the first word
    assert first.start - first.audio_start == pytest.approx(0.300, abs=1e-6)  # full 300 ms pre-roll kept
    assert np.array_equal(first.audio, y[at(first.audio_start):at(first.end)])
    b_start = (1000 + 1500) / 1000 + a.size / SR
    assert second.start == pytest.approx(b_start, abs=0.2) and second.audio_start < b_start
    assert first.end < b_start                                              # turn 1 holds none of clip B


def test_real_speech_short_pause_stays_one_turn(scorer):
    a, b = _clip(CLIP_A), _clip(CLIP_B)
    turns = ends(TurnDetector(SETTINGS, scorer).feed(cat(sil(1000), a, sil(400), b, sil(1500))))
    assert len(turns) == 1 and turns[0].duration > (a.size + b.size) / SR


# ---------------------------------------------------------------- microphone plumbing (fake sounddevice)

class FakeSD:
    """sounddevice stand-in: InputStream.start() delivers `signal` (at `rate`) to the callback in blocks."""

    def __init__(self, signal, rate=48000):
        self.signal, self.rate, self.streams = signal, rate, []

    def query_devices(self, kind=None):
        return {"default_samplerate": float(self.rate)}

    def InputStream(self, samplerate, channels, dtype, blocksize, callback):   # noqa: N802
        sd = self

        class Stream:
            open = False

            def start(self):
                self.open = True
                for i in range(0, len(sd.signal), blocksize):
                    block = sd.signal[i:i + blocksize].reshape(-1, 1)
                    callback(block, len(block), None, None)

            def stop(self):
                pass

            def close(self):
                self.open = False

        s = Stream()
        assert (samplerate, channels, dtype) == (self.rate, 1, "float32")
        self.streams.append(s)
        return s


def test_mic_stream_resamples_to_16k_and_closes():
    t = np.arange(48000 * 2) / 48000
    sig = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sd = FakeSD(sig)
    with vad_turns.MicStream(sd=sd, timeout=0.01) as mic:
        assert sd.streams[0].open and mic.mic_sr == 48000
        blocks = []
        while (b := mic.read()) is not None:
            blocks.append(b)
    assert not sd.streams[0].open
    got = np.concatenate(blocks)
    assert got.dtype == np.float32 and abs(got.size - 2 * SR) < 0.05 * SR   # 2 s at 16 kHz (minus resampler delay)


def test_listen_turn_from_a_48k_mic_returns_the_turn_and_closes_the_mic():
    sig16 = cat(sil(640), tone(960), sil(1280))
    import librosa

    sd = FakeSD(librosa.resample(sig16, orig_sr=SR, target_sr=48000).astype(np.float32))
    heard = []
    ev = vad_turns.listen_turn(detector(), mic=vad_turns.MicStream(sd=sd, timeout=0.01), on_speech=heard.append)
    assert ev.kind == "turn_end" and len(heard) == 1 and not sd.streams[0].open
    assert ev.start == pytest.approx(0.640, abs=0.04) and ev.duration == pytest.approx(1.560, abs=0.07)


# ---------------------------------------------------------------- live agent --vad (no mic: fake listen_fn)

def _turn_event(audio=None, capped=False):
    audio = np.zeros(SR, dtype=np.float32) if audio is None else audio
    return VadEvent("turn_end", t=1.0, start=0.3, audio=audio, audio_start=0.0, end=audio.size / SR, capped=capped,
                    speech_seconds=0.5)


def test_vad_loop_runs_turns_mic_is_off_while_the_agent_speaks_and_ends_after_deletion(tmp_path):
    from test_live_agent import World

    w = World(tmp_path)
    mic = {"open": False, "open_while_speaking": 0}
    real_speak = w.voice.speak

    def speak(*a, **k):
        mic["open_while_speaking"] += mic["open"]
        return real_speak(*a, **k)

    w.voice.speak = speak
    texts = iter(["My exam is on Monday.", "delete all my data", "Yes."])

    def listen():
        mic["open"] = True                   # listen_vad opens the mic ...
        w.asr.text = next(texts)
        ev = _turn_event(capped=(w.asr.text == "My exam is on Monday."))
        mic["open"] = False                  # ... and closes it before returning
        return ev

    printed = []
    assert live_agent_gpu.vad_loop(w.agent, "alice", listen, print_fn=printed.append) == 0
    assert mic["open_while_speaking"] == 0 and len(w.voice.spoken) == 3
    assert any("turn cut at the 1 s cap" in p for p in printed)
    assert any(p.startswith("[delete_confirm]") for p in printed)
    assert printed[-1].startswith("Your data was deleted")


def test_vad_loop_ctrl_c_quits_and_refusal_ends(tmp_path):
    from test_live_agent import World

    w = World(tmp_path)

    def interrupted():
        raise KeyboardInterrupt

    printed = []
    assert live_agent_gpu.vad_loop(w.agent, "alice", interrupted, print_fn=printed.append) == 0
    assert printed[-1] == "\nStopped."
    w.asr.text = "Hello."
    assert live_agent_gpu.vad_loop(w.agent, "bob", lambda: _turn_event(), print_fn=lambda *a: None) == 1


def test_listen_vad_prints_when_speech_starts():
    sd = FakeSD(cat(sil(640), tone(960), sil(1280)), rate=SR)          # a 16 kHz mic: no resampling
    printed = []
    ev = live_agent_gpu.listen_vad(detector(), mic=vad_turns.MicStream(sd=sd, timeout=0.01), print_fn=printed.append)
    assert printed == ["  (hearing you...)"] and ev.start == pytest.approx(0.640)


def test_push_to_talk_is_still_the_default_and_vad_is_opt_in():
    out = subprocess.run([sys.executable, "gpu/live_agent_gpu.py", "--help"], cwd=CODE_DIR, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0 and "--vad" in out.stdout and "--live" in out.stdout
    import inspect

    assert inspect.signature(live_agent_gpu.live_loop).parameters["record_fn"].default is \
        live_agent_gpu.record_push_to_talk


# ---------------------------------------------------------------- demo

def test_demo_prints_events_and_loads_nothing_else():
    """In a fresh process: demo() on a fake listen_fn and scorer. None of the heavy parts are imported."""
    code = (
        "import sys, numpy as np, vad_turns\n"
        "from vad_turns import VadEvent\n"
        "evs = iter([VadEvent('turn_end', 2.0, 0.6, np.zeros(24000, np.float32), 0.3, 1.8, False, 1.0),\n"
        "            VadEvent('turn_end', 70.0, 5.0, np.zeros(964800, np.float32), 4.7, 65.0, True, 60.0)])\n"
        "def listen():\n"
        "    try:\n"
        "        return next(evs)\n"
        "    except StopIteration:\n"
        "        raise KeyboardInterrupt\n"
        "rc = vad_turns.demo('smoke_cpu', listen_fn=listen, scorer=lambda x: 0.0)\n"
        "heavy = [m for m in ('asr_gpu', 'ser_gpu', 'llm_gpu', 'tts_gpu', 'live_agent_gpu', 'transformers',\n"
        "                     'memory_manager', 'safety', 'sounddevice') if m in sys.modules]\n"
        "print('RC', rc, 'HEAVY', heavy)\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=CODE_DIR, capture_output=True, text=True, timeout=120,
                         env={**__import__("os").environ, "PYTHONPATH": str(CODE_DIR / "gpu")})
    assert out.returncode == 0, out.stderr[-2000:]
    assert "turn end       length 1.50 s (speech 1.00 s, pre-roll 0.30 s)" in out.stdout
    assert "CAPPED at max_turn_seconds" in out.stdout and "Stopped after 2 turn(s)." in out.stdout
    assert out.stdout.strip().endswith("RC 0 HEAVY []")


def test_vad_turns_cli_help():
    out = subprocess.run([sys.executable, "gpu/vad_turns.py", "--help"], cwd=CODE_DIR, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0 and "--demo" in out.stdout


# ---------------------------------------------------------------- the emotion model keeps the LAST max_seconds

def test_emotion_model_keeps_the_last_max_seconds_of_a_long_turn():
    from ser_gpu import SERModel

    y = np.linspace(-0.5, 0.5, 5 * SR, dtype=np.float32)            # 5 s ramp: every sample is distinct
    out = SERModel.preprocess(SimpleNamespace(max_seconds=2), y, SR, trim=False)
    assert np.array_equal(out, y[-2 * SR:])                          # the most recent 2 s
    short = SERModel.preprocess(SimpleNamespace(max_seconds=20), y, SR, trim=False)
    assert np.array_equal(short, y)                                  # shorter than the cap: untouched
