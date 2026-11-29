"""
test_latency.py - step 6 of the web plan: per-turn latency on one monotonic clock (time.perf_counter).
  - run_turn(..., t_end_of_speech=None) is optional and keyword-only; existing callers are unchanged
  - an ok turn logs every mark, in order, relative to the end of speech; the derived numbers are the differences
  - without t_end_of_speech everything is relative to the turn start; a crisis turn has no SER / LLM marks
  - refused / repeat / delete turns log nothing (as before) and carry no latency
  - the first audio comes from the on_audio callback (stamped, then passed on unchanged) or, with no callback,
    from the voice's own time_to_first_audio
  - end_of_speech_time: the VAD's decision minus the pause it waited for; vad_loop passes it to run_turn
  - the command-line debug view gains one latency line
CPU only, on the stubs of test_live_agent.py (temporary files only).
"""
import inspect
import time

import numpy as np
import pytest

import live_agent_gpu
import safety
import server
from live_agent_gpu import LATENCY_KEYS, debug_view, end_of_speech_time, latency_record
from test_live_agent import REPLY, StubLLM, World
from vad_turns import VadEvent

DERIVED = ("time_to_first_audio_s", "first_audio_after_turn_start_s", "reference")


class SlowLLM(StubLLM):
    """StubLLM that takes a little time per sentence and stamps its first token like llm_gpu.LLM does."""

    def stream_reply(self, system_prompt, history, user_text, strategy):
        self.last_stream_timing = timing = {"t_first_token": None}
        for s in super().stream_reply(system_prompt, history, user_text, strategy):
            time.sleep(0.01)
            if timing["t_first_token"] is None:
                timing["t_first_token"] = time.perf_counter()
            time.sleep(0.01)
            yield s


class StreamingVoice:
    """A voice with the play / on_audio interface: one chunk per sentence, each after a short 'synthesis'."""

    def __init__(self):
        self.chunks = []

    def speak(self, sentences, strategy, crisis=False, play=None, on_audio=None):
        items = [sentences] if isinstance(sentences, str) else list(sentences)
        n = 0
        for text in items:
            time.sleep(0.01)
            audio = np.zeros(240, dtype=np.float32)
            self.chunks.append(audio)
            if on_audio is not None:
                on_audio(audio, 24000, text)
            n += 1
        return {"path": "csm", "error": None, "stats": {"time_to_first_audio": 0.01}, "audio_produced": n > 0,
                "audio_chunks": n, "on_audio_error": None}


def slow_world(tmp_path):
    w = World(tmp_path)
    w.llm = w.agent.llm = SlowLLM(w.events)
    w.voice = w.agent.voice = StreamingVoice()
    return w


def turn(w, text, **kw):
    w.asr.text = text
    return w.agent.run_turn("alice", np.zeros(16000, dtype=np.float32), 16000, **kw)


def assert_in_order(lat, keys):
    values = [lat[k] for k in keys]
    assert all(v is not None for v in values), lat
    assert values == sorted(values), lat


# ---------------------------------------------------------------- the argument

def test_t_end_of_speech_is_an_optional_keyword_only_argument_everywhere():
    for fn in (live_agent_gpu.LiveAgent.run_turn, server.StubAgent.run_turn):
        p = inspect.signature(fn).parameters["t_end_of_speech"]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is None


def test_a_bad_t_end_of_speech_is_refused(tmp_path):
    w = World(tmp_path)
    with pytest.raises(ValueError, match="perf_counter"):
        turn(w, "Hello there.", t_end_of_speech="yesterday")
    with pytest.raises(TypeError):
        w.agent.run_turn("alice", np.zeros(16000, np.float32), 16000, None, None, 1.0)   # not positional


# ---------------------------------------------------------------- an ok turn

def test_an_ok_turn_logs_every_mark_in_order_relative_to_the_end_of_speech(tmp_path):
    w = slow_world(tmp_path)
    got = []
    t_eos = time.perf_counter() - 3.0                    # the user stopped 3 s ago (the VAD pause)
    r = turn(w, "Today was a long day.", play=False, on_audio=lambda a, sr, t: got.append((a, sr, t)),
             t_end_of_speech=t_eos)
    assert r["status"] == "ok"
    lat = w.log_lines()[-1]["latency"]
    assert lat == r["latency"]                            # the log line and run_turn's result agree
    assert set(lat) == set(LATENCY_KEYS) | set(DERIVED) and lat["reference"] == "end_of_speech"
    assert lat["t_end_of_speech"] == 0.0 and 2.99 < lat["t_turn_start"] < 3.5
    assert_in_order(lat, LATENCY_KEYS)
    assert lat["time_to_first_audio_s"] == pytest.approx(lat["t_first_audio"] - lat["t_end_of_speech"], abs=0.002)
    assert lat["first_audio_after_turn_start_s"] == pytest.approx(lat["t_first_audio"] - lat["t_turn_start"],
                                                                  abs=0.002)
    assert lat["t_first_sentence"] - lat["t_llm_first_token"] >= 0.009   # the stub's 10 ms after its first token
    # the callback still got every chunk, unchanged and in order
    assert [t for _, _, t in got] == list(REPLY) and all(a is b for (a, _, _), b in zip(got, w.voice.chunks))
    assert all(sr == 24000 for _, sr, _ in got)


def test_without_an_end_of_speech_everything_is_relative_to_the_turn_start(tmp_path):
    w = slow_world(tmp_path)
    r = turn(w, "Today was a long day.", on_audio=lambda *a: None)
    lat = r["latency"]
    assert lat["reference"] == "turn_start" and lat["t_turn_start"] == 0.0
    assert lat["t_end_of_speech"] is None and lat["time_to_first_audio_s"] is None
    assert lat["first_audio_after_turn_start_s"] == lat["t_first_audio"] > 0
    assert_in_order(lat, LATENCY_KEYS[1:])


def test_with_no_callback_the_first_audio_comes_from_the_voices_own_measure(tmp_path):
    w = World(tmp_path)                                   # StubVoice: no on_audio, time_to_first_audio 0.5 s
    r = turn(w, "Today was a long day.", t_end_of_speech=time.perf_counter())
    lat = r["latency"]
    assert lat["t_first_audio"] is not None and lat["first_audio_after_turn_start_s"] >= 0.5
    assert lat["t_llm_first_token"] is None               # StubLLM does not stamp one: n/a, never invented


def test_a_voice_that_makes_no_audio_leaves_the_first_audio_empty(tmp_path):
    w = World(tmp_path)

    def printed_only(sentences, strategy, crisis=False):
        list(sentences) if not isinstance(sentences, str) else None
        return {"path": "text", "error": None, "stats": None}

    w.voice.speak = printed_only
    lat = turn(w, "Today was a long day.")["latency"]
    assert lat["t_first_audio"] is None and lat["first_audio_after_turn_start_s"] is None
    assert lat["t_turn_done"] is not None


def test_an_llm_failing_mid_reply_still_ends_the_turn_cleanly_and_logs_it(tmp_path):
    w = World(tmp_path, llm_fail="mid")
    r = turn(w, "Today was a long day.", t_end_of_speech=time.perf_counter())
    assert r["status"] == "ok" and r["reply"] == REPLY[0] and "out of memory" in r["llm_error"]
    line = w.log_lines()[-1]
    assert line["latency"]["t_first_sentence"] is not None and line["latency"]["t_turn_done"] is not None


# ---------------------------------------------------------------- other kinds of turn

def test_a_crisis_turn_has_no_emotion_or_llm_marks(tmp_path):
    w = slow_world(tmp_path)
    r = turn(w, "I want to kill myself.", on_audio=lambda *a: None, t_end_of_speech=time.perf_counter())
    assert r["status"] == "crisis"
    lat = w.log_lines()[-1]["latency"]
    assert lat["t_ser_done"] is None and lat["t_llm_first_token"] is None and lat["t_first_sentence"] is None
    assert_in_order(lat, ("t_end_of_speech", "t_turn_start", "t_asr_done", "t_first_audio", "t_turn_done"))


def test_refused_repeat_and_delete_turns_carry_no_latency_and_log_nothing(tmp_path):
    w = World(tmp_path, consent=())
    assert turn(w, "Hello there.", t_end_of_speech=time.perf_counter())["latency"] is None
    (tmp_path / "b").mkdir()
    w = World(tmp_path / "b")
    w.asr.skipped = True
    assert turn(w, "", t_end_of_speech=time.perf_counter())["latency"] is None
    w.asr.skipped = False
    r = turn(w, safety.DELETE_PHRASE.capitalize() + ".", t_end_of_speech=time.perf_counter())
    assert r["status"] == "delete" and r["latency"] is None
    assert w.log_lines() == []


# ---------------------------------------------------------------- end of speech from the VAD

def test_end_of_speech_is_the_decision_minus_the_pause_the_vad_waited_for():
    # stopped at 7.0 s of stream time; post-roll 0.3 s -> audio ends at 7.3; decided after 3 s of silence at 10.0
    ev = VadEvent("turn_end", t=10.0, start=1.0, audio=np.zeros(10), audio_start=0.7, end=7.3, capped=False)
    assert end_of_speech_time(ev, 100.0, preroll_ms=300, silence_ms=3000) == pytest.approx(97.0)
    capped = VadEvent("turn_end", t=61.0, start=1.0, audio=np.zeros(10), audio_start=0.7, end=61.0, capped=True)
    assert end_of_speech_time(capped, 100.0, preroll_ms=300, silence_ms=3000) == pytest.approx(100.0)
    # post-roll is never longer than the pause itself
    short = VadEvent("turn_end", t=10.0, start=1.0, audio=np.zeros(10), audio_start=0.7, end=10.0, capped=False)
    assert end_of_speech_time(short, 100.0, preroll_ms=300, silence_ms=200) == pytest.approx(99.8)
    assert end_of_speech_time(object(), 42.0, 300, 3000) == 42.0          # not a VAD event: the decision time


def test_vad_loop_passes_the_end_of_speech_to_run_turn(tmp_path):
    w = World(tmp_path)
    seen = []
    real = w.agent.run_turn

    def spy(user_id, audio, sr=None, **kw):
        seen.append((time.perf_counter(), kw))
        return real(user_id, audio, sr, **kw)

    w.agent.run_turn = spy
    w.asr.text = "Hello there, I had a good day."
    events = iter([VadEvent("turn_end", t=4.0, start=0.3, audio=np.zeros(16000, np.float32), audio_start=0.0,
                            end=1.3, capped=False)])

    def listen():
        try:
            return next(events)
        except StopIteration:
            raise KeyboardInterrupt from None

    assert live_agent_gpu.vad_loop(w.agent, "alice", listen, print_fn=lambda *a: None) == 0
    t_call, kw = seen[0]
    pause = 4.0 - (1.3 - w.cfg["vad"]["preroll_ms"] / 1000)                # 3.0 s
    assert 0 < t_call - kw["t_end_of_speech"] - pause < 0.5
    assert w.log_lines()[-1]["latency"]["reference"] == "end_of_speech"


def test_latency_record_rounds_to_milliseconds_and_marks_what_is_missing():
    rec = latency_record({"t_end_of_speech": 10.0, "t_turn_start": 13.0004, "t_first_audio": 14.2346})
    assert rec["t_turn_start"] == 3.0 and rec["t_first_audio"] == 4.235 and rec["t_asr_done"] is None
    assert rec["time_to_first_audio_s"] == 4.235 and rec["first_audio_after_turn_start_s"] == 1.234


# ---------------------------------------------------------------- the command line

def test_the_debug_view_gains_one_latency_line(tmp_path):
    w = slow_world(tmp_path)
    r = turn(w, "Today was a long day.", on_audio=lambda *a: None, t_end_of_speech=time.perf_counter() - 3.0)
    lines = debug_view(r).splitlines()
    lat = [line for line in lines if line.startswith("latency")]
    assert len(lat) == 1
    a, b = r["latency"]["time_to_first_audio_s"], r["latency"]["first_audio_after_turn_start_s"]
    assert lat[0] == f"latency    : first audio {a:.2f} s after you stopped ({b:.2f} s after the turn started)"
    no_eos = debug_view(turn(w, "Today was a long day.", on_audio=lambda *a: None))
    assert "first audio n/a after you stopped (" in no_eos
    assert [line for line in lines if not line.startswith("latency")] == \
        debug_view({**r, "latency": None}).splitlines()                 # the rest of the view is unchanged
