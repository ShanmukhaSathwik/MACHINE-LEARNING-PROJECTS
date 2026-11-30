"""
test_turn_api.py - step 2 of the web plan: LiveAgent.run_turn as a reusable "audio in -> reply text + audio out" call.
  - AgentVoice.speak / run_turn take play=None (construction setting) and on_audio=None per call
  - every exit path of run_turn returns exactly RESULT_FIELDS
  - with no override and no callback, everything is called exactly as before
CPU only: the LiveAgent runs on the stubs of test_live_agent.py, CSM is a CSMVoice on a fake TTS, and playback is
patched so a test fails if anything would reach an audio device. No GPU, no model download, no network.
"""
import numpy as np
import pytest

import fallback_tts
import live_agent_gpu
import safety
import tts_gpu
from live_agent_gpu import RESULT_FIELDS, STATUSES, AgentVoice, debug_view, status_label
from test_live_agent import AUDIO, REPLY, SR, World, csm_voice


# ---------------------------------------------------------------- helpers

class Chunks:
    """An on_audio callback that keeps what it receives."""

    def __init__(self):
        self.got = []

    def __call__(self, audio, sr, text):
        self.got.append({"audio": audio, "sr": sr, "text": text})

    @property
    def texts(self):
        return [c["text"] for c in self.got]


@pytest.fixture
def no_speakers(monkeypatch):
    """Fail the test if anything is played: no Player is created, no clip reaches sounddevice, pyttsx3 is never used."""
    played = []

    class NoPlayer:
        def __init__(self, *a, **k):
            raise AssertionError("a Player was created: something would be played or waited on")

    def no_speak(text):
        raise AssertionError(f"pyttsx3 fallback used for {text!r}")

    monkeypatch.setattr(tts_gpu, "Player", NoPlayer)
    monkeypatch.setattr(tts_gpu, "_play_blocking", lambda audio, sr: played.append(sr))
    monkeypatch.setattr(fallback_tts, "speak", no_speak)
    return played


@pytest.fixture
def recorded_playback(monkeypatch):
    """Playback goes through the real Player thread, but each clip is recorded instead of reaching a device."""
    played = []
    monkeypatch.setattr(tts_gpu, "_play_blocking", lambda audio, sr: played.append((audio.size, sr)))
    return played


def csm_world(tmp_path, play=True, fail_on=None):
    """A World whose voice is the real AgentVoice -> tts_gpu -> CSMVoice chain on a fake TTS."""
    w = World(tmp_path)
    order = []
    w.agent.voice = AgentVoice(csm_voice(tmp_path, order, fail_on=fail_on), play=play)
    w.order = order
    return w


def turn(w, text, user="alice", fact="NONE", skipped=False, **kw):
    w.asr.text, w.asr.skipped, w.llm.fact = text, skipped, fact
    return w.agent.run_turn(user, AUDIO, **kw)


# ---------------------------------------------------------------- 1. audio out, per call

def test_on_audio_gets_one_chunk_per_sentence_in_order_and_nothing_is_played(tmp_path, no_speakers):
    w = csm_world(tmp_path, play=True)           # built to play: the per-call play=False must win
    got = Chunks()
    r = turn(w, "Today was a long day.", play=False, on_audio=got)
    assert r["status"] == "ok" and r["reply"] == " ".join(REPLY)
    assert got.texts == list(REPLY)                                   # one chunk per sentence, in order
    assert all(c["sr"] == SR and isinstance(c["audio"], np.ndarray) and c["audio"].size > 0 for c in got.got)
    assert r["audio_produced"] is True and r["audio_chunks"] == len(REPLY) and r["on_audio_error"] is None
    assert r["voice_path"] == "csm" and no_speakers == []
    assert w.agent.voice.csm.last_stream["played_live"] is False


def test_on_audio_is_called_as_soon_as_each_sentence_exists(tmp_path, no_speakers):
    """Sentence 1's audio reaches the callback before sentence 2 is generated (streaming, not batched)."""
    order = []
    voice = AgentVoice(csm_voice(tmp_path, order), play=True)
    voice.speak(iter(["First one here.", "Second one here."]), "CALM", play=False,
                on_audio=lambda audio, sr, text: order.append(("audio", text)))
    assert order == [("synth", "First one here."), ("audio", "First one here."),
                     ("synth", "Second one here."), ("audio", "Second one here.")]


def test_on_audio_for_a_plain_string_reply_and_tags_removed(tmp_path, no_speakers):
    got = Chunks()
    voice = AgentVoice(csm_voice(tmp_path, []), play=False)
    rec = voice.speak("<sigh> I'm sorry. That is hard.", "VALIDATE", on_audio=got)
    assert got.texts == ["I'm sorry.", "That is hard."]               # the text actually spoken
    assert rec["path"] == "csm" and rec["audio_chunks"] == 2 and rec["audio_produced"] is True


def test_per_call_play_true_overrides_a_silent_voice(tmp_path, recorded_playback):
    voice = AgentVoice(csm_voice(tmp_path, []), play=False)
    voice.speak("One here. Two here.", "NEUTRAL", play=True)
    assert len(recorded_playback) == 2


# ---------------------------------------------------------------- 2. pass-through and fallbacks

def test_no_csm_with_play_false_prints_instead_of_pyttsx3_and_says_no_audio(tmp_path, no_speakers, monkeypatch):
    shown = []
    monkeypatch.setattr(fallback_tts, "show", lambda text: shown.append(text) or "text")
    w = World(tmp_path)
    w.agent.voice = AgentVoice(None, play=True)
    got = Chunks()
    r = turn(w, "Today was a long day.", play=False, on_audio=got)
    assert r["status"] == "ok" and r["voice_path"] == "text" and shown == [" ".join(REPLY)]
    assert r["audio_produced"] is False and r["audio_chunks"] == 0 and got.got == []


def test_no_csm_without_override_still_uses_pyttsx3_as_before(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(fallback_tts, "speak", lambda text: said.append(text) or "pyttsx3")
    monkeypatch.setattr(fallback_tts, "show", lambda text: pytest.fail("show() used without play=False"))
    w = World(tmp_path)
    w.agent.voice = AgentVoice(None, play=False)                      # --no-play: pyttsx3 still speaks (as today)
    r = turn(w, "Today was a long day.")
    assert r["voice_path"] == "pyttsx3" and said == [" ".join(REPLY)] and r["audio_produced"] is False


def test_csm_failure_mid_reply_with_play_false(tmp_path, no_speakers, monkeypatch):
    shown = []
    monkeypatch.setattr(fallback_tts, "show", lambda text: shown.append(text) or "text")
    w = csm_world(tmp_path, fail_on="heaviest")
    got = Chunks()
    r = turn(w, "Today was a long day.", play=False, on_audio=got)
    assert got.texts == [REPLY[0]] and shown == [REPLY[1]]            # the rest is printed, nothing repeated
    assert r["voice_path"] == "text" and "CUDA error" in r["voice_error"]
    assert r["audio_produced"] is True and r["audio_chunks"] == 1     # partial audio: voice_path says the rest is text


def test_voice_crash_with_play_false_prints(tmp_path, monkeypatch):
    class CrashVoice:
        def speak(self, sentences, strategy, crisis=False, **kw):
            raise RuntimeError("voice gone (stub)")

    shown = []
    monkeypatch.setattr(fallback_tts, "speak", lambda text: pytest.fail("pyttsx3 used with play=False"))
    monkeypatch.setattr(fallback_tts, "show", lambda text: shown.append(text) or "text")
    w = World(tmp_path)
    w.agent.voice = CrashVoice()
    r = turn(w, "Today was a long day.", play=False)
    assert r["voice_path"] == "text" and "voice crashed" in r["voice_error"] and shown == [" ".join(REPLY)]
    assert r["audio_produced"] is False


def test_fallback_show_prints_and_never_speaks(capsys, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "pyttsx3", None)   # importing pyttsx3 would fail
    assert fallback_tts.show("  Hello   there. ") == "text"
    assert "Hello there." in capsys.readouterr().out
    assert fallback_tts.show("") == "none" and fallback_tts.show(None) == "none"


def test_broken_callback_never_triggers_the_fallback_or_aborts_the_turn(tmp_path, no_speakers, monkeypatch):
    monkeypatch.setattr(fallback_tts, "show", lambda text: pytest.fail("fallback used for a callback error"))
    w = csm_world(tmp_path)
    calls = []

    def broken(audio, sr, text):
        calls.append(text)
        raise ConnectionError("web socket closed (stub)")

    r = turn(w, "My exam is on Monday.", play=False, on_audio=broken, fact="The user has an exam on Monday.")
    assert calls == [REPLY[0]]                                        # not called again after the first error
    assert r["status"] == "ok" and r["voice_path"] == "csm" and r["voice_error"] is None
    assert "ConnectionError" in r["on_audio_error"]
    assert r["audio_chunks"] == len(REPLY)                            # every sentence was still generated
    assert r["reply"] == " ".join(REPLY) and r["stored_memory_id"]   # the rest of the turn ran
    assert len(w.log_lines()) == 1 and w.log_lines()[0]["voice_path"] == "csm"


# ---------------------------------------------------------------- 3. uniform return shape

def _all_paths(w, **kw):
    """ok, crisis, repeat, refused, delete confirm / cancelled / confirm / done - in a sequence that reaches each."""
    out = {}
    out["ok"] = turn(w, "My exam is on Monday.", fact="The user has an exam on Monday.", **kw)
    out["crisis"] = turn(w, "I want to kill myself.", **kw)
    out["repeat"] = turn(w, "", skipped=True, **kw)
    out["refused"] = turn(w, "Hello.", user="bob", **kw)              # bob never consented
    out["delete_confirm"] = turn(w, "delete all my data", **kw)
    out["delete_cancelled"] = turn(w, "No.", **kw)
    turn(w, "delete all my data", **kw)
    out["deleted"] = turn(w, "Yes.", **kw)
    return out


@pytest.mark.parametrize("kind", ["stub voice, no override", "csm voice, play=False + on_audio"])
def test_every_exit_path_returns_exactly_the_same_keys(tmp_path, no_speakers, kind):
    if kind.startswith("stub"):
        w, kw = World(tmp_path), {}
    else:
        w, kw = csm_world(tmp_path), {"play": False, "on_audio": Chunks()}
    results = _all_paths(w, **kw)
    for name, r in results.items():
        assert set(r) == set(RESULT_FIELDS), (name, set(r) ^ set(RESULT_FIELDS))
        assert r["status"] in STATUSES and r["user_id"] in ("alice", "bob")
    assert {n: r["status"] for n, r in results.items()} == {
        "ok": "ok", "crisis": "crisis", "repeat": "repeat", "refused": "refused",
        "delete_confirm": "delete", "delete_cancelled": "delete", "deleted": "delete"}
    assert [results[n]["delete_step"] for n in ("delete_confirm", "delete_cancelled", "deleted")] == \
        ["confirm", "cancelled", "done"]
    assert results["deleted"]["report"]["memories_removed"] == 1 and results["delete_confirm"]["report"] is None
    # not logged -> no turn_id, no log file; ok and crisis keep theirs
    for n in ("repeat", "refused", "delete_confirm", "delete_cancelled", "deleted"):
        assert results[n]["turn_id"] is None and results[n]["log_file"] is None, n
    assert results["ok"]["turn_id"] and results["ok"]["log_file"]
    assert results["crisis"]["turn_id"] and results["crisis"]["log_file"]
    # fields that do not apply are empty
    assert results["repeat"]["asr_reason"] == "silence" and results["ok"]["asr_reason"] is None
    assert results["refused"]["reason"].startswith("no consent") and results["refused"]["voice_path"] is None
    assert results["refused"]["audio_produced"] is False and results["refused"]["audio_chunks"] == 0
    assert results["repeat"]["emotion_probs"] is None and results["repeat"]["retrieved_memories"] == []
    if kw:
        assert all(results[n]["audio_produced"] for n in results if n != "refused")
        texts = kw["on_audio"].texts
        assert safety.DELETE_CONFIRM_PROMPT.split(".")[0] in " ".join(texts)   # delete prompts reach on_audio too


def test_logging_is_unchanged_repeat_and_delete_turns_are_not_logged(tmp_path):
    w = World(tmp_path)
    turn(w, "My exam is on Monday.")
    turn(w, "", skipped=True)
    turn(w, "delete all my data")
    turn(w, "No.")
    lines = w.log_lines()
    assert len(lines) == 1 and set(lines[0]) == set(live_agent_gpu.LOG_FIELDS)    # no new key reaches the log


# ---------------------------------------------------------------- 4. default behaviour unchanged

class RecordingVoice:
    def __init__(self):
        self.calls = []

    def speak(self, sentences, strategy, crisis=False):           # the old signature: no play / on_audio
        text = sentences if isinstance(sentences, str) else " ".join(sentences)
        self.calls.append({"text": text, "strategy": strategy, "crisis": crisis})
        return {"path": "csm", "error": None, "stats": {"time_to_first_audio": 0.1}}


def test_run_turn_without_override_calls_the_voice_exactly_as_before(tmp_path):
    w = World(tmp_path)
    w.agent.voice = RecordingVoice()
    for text in ("My exam is on Monday.", "I want to kill myself.", "delete all my data", "No."):
        assert turn(w, text)["voice_path"] == "csm"
    turn(w, "", skipped=True)
    assert [c["text"] for c in w.agent.voice.calls] == [
        " ".join(REPLY), safety.SAFE_RESPONSE, safety.DELETE_CONFIRM_PROMPT, safety.DELETE_CANCELLED,
        live_agent_gpu.REPEAT_PROMPT]
    assert [c["crisis"] for c in w.agent.voice.calls] == [False, True, False, False, False]


@pytest.mark.parametrize("play", [True, False])
def test_agent_voice_without_override_passes_exactly_todays_arguments(monkeypatch, play):
    seen = []
    monkeypatch.setattr(tts_gpu, "speak_with_fallback", lambda *a, **k: seen.append(("str", a, k)) or {})
    monkeypatch.setattr(tts_gpu, "speak_iter_with_fallback", lambda *a, **k: seen.append(("iter", a, k)) or {})
    csm = object()
    voice = AgentVoice(csm, play=play)
    voice.speak("Hello there.", "CALM")
    voice.speak(iter(["Hi."]), "NEUTRAL", crisis=True)
    assert seen[0][0] == "str" and seen[0][1] == ("Hello there.", "CALM")
    assert seen[0][2] == {"voice": csm, "crisis": False, "play": play}
    assert seen[1][0] == "iter" and seen[1][2] == {"voice": csm, "crisis": True, "play": play}


def test_agent_voice_without_override_still_plays_through_the_player(tmp_path, recorded_playback):
    voice = AgentVoice(csm_voice(tmp_path, []), play=True)
    rec = voice.speak("One here. Two here.", "NEUTRAL")
    assert rec["path"] == "csm" and len(recorded_playback) == 2       # played, and speak waited for it
    assert voice.csm.last_stream["played"] == 2 and voice.csm.last_stream["played_live"] is True


def test_cli_still_shows_the_old_delete_labels(tmp_path):
    w = World(tmp_path)
    turn(w, "My exam is on Monday.", fact="The user has an exam on Monday.")
    r1 = turn(w, "delete all my data")
    r2 = turn(w, "Yes.")
    assert status_label(r1) == "delete_confirm" and status_label(r2) == "deleted"
    assert debug_view(r1).startswith("[delete_confirm] heard: 'delete all my data'")
    assert debug_view(r2).startswith("[deleted] heard: 'Yes.'") and "memories removed 1" in debug_view(r2)
    assert status_label({"status": "ok"}) == "ok" and status_label({"status": "repeat"}) == "repeat"


def test_live_loop_still_ends_after_a_deletion(tmp_path):
    w = World(tmp_path)
    texts = iter(["My exam is on Monday.", "delete all my data", "Yes."])
    keys = iter(["", "", "", "q"])
    printed = []

    def record(max_seconds, input_fn=None):
        w.asr.text = next(texts)
        return AUDIO[0]

    code = live_agent_gpu.live_loop(w.agent, "alice", 20, input_fn=lambda prompt="": next(keys),
                                    record_fn=record, print_fn=printed.append)
    assert code == 0 and printed[-1].startswith("Your data was deleted")
    assert any(p.startswith("[delete_confirm]") for p in printed)


# ---------------------------------------------------------------- 5. step 7: cancel, defer_finish, finish_turn

from live_agent_gpu import TurnCancel, estimate_heard  # noqa: E402
from test_live_agent import StubLLM  # noqa: E402

LONG = ("One is here.", "Two is here.", "Three is here.", "Four is here.", "Five is here.")


class LongLLM(StubLLM):
    """Five sentences; records whether its cancellable stream was used and closed, and how far it was pulled."""

    def __init__(self, events):
        super().__init__(events, reply=LONG)
        self.cancel_seen, self.closed, self.pulled = None, False, 0

    def stream_reply_cancellable(self, system_prompt, history, user_text, strategy, cancel):
        self.cancel_seen = cancel
        try:
            for s in self.stream_reply(system_prompt, history, user_text, strategy):
                self.pulled += 1
                yield s
        finally:
            self.closed = True


def long_world(tmp_path):
    w = csm_world(tmp_path)
    w.llm = w.agent.llm = LongLLM(w.events)
    return w


@pytest.fixture
def no_fallback(monkeypatch, no_speakers):
    monkeypatch.setattr(fallback_tts, "show", lambda text: pytest.fail(f"fallback used for {text!r}"))
    return no_speakers


def cut_at(token, n, reason="barge_in"):
    """on_audio that cancels the turn as soon as the n-th clip has been handed over (like the server would)."""
    got = Chunks()

    def on_audio(audio, sr, text):
        got(audio, sr, text)
        if len(got.got) == n:
            token.cancel(reason)

    on_audio.got = got
    return on_audio


def test_turn_cancel_first_reason_wins_and_bad_reasons_are_refused():
    t = TurnCancel()
    assert not t.is_set() and t.reason is None
    with pytest.raises(ValueError, match="cancel reason"):
        t.cancel("bored")
    assert t.cancel("timeout") is True and t.is_set() and t.reason == "timeout"
    assert t.cancel("barge_in") is False and t.reason == "timeout"
    assert t.protect_from_voice() is False                           # already cancelled
    p = TurnCancel()
    assert p.protect_from_voice() is True
    assert p.cancel("barge_in") is False and not p.is_set()          # a crisis reply: voice cannot cut it
    assert p.cancel("stop_button") is True and p.reason == "stop_button"


def test_cancel_mid_reply_keeps_order_stops_the_llm_and_never_uses_the_fallback(tmp_path, no_fallback):
    w = long_world(tmp_path)
    token = TurnCancel()
    on_audio = cut_at(token, 2)
    r = turn(w, "My exam is on Monday.", fact="The user has an exam on Monday.", play=False, on_audio=on_audio,
             cancel=token)
    assert on_audio.got.texts == list(LONG[:2])                      # exactly sentences 1-2, in order
    assert [t for kind, t in w.order if kind == "synth"] == list(LONG[:2])   # sentence 3 was never synthesised
    assert w.llm.cancel_seen is token and w.llm.closed and w.llm.pulled <= 3  # LLM stream closed early
    assert r["status"] == "ok" and r["voice_path"] == "csm" and r["voice_error"] is None
    assert r["reply"] == " ".join(LONG[:2]) and r["interrupted"] is True and r["interrupt_reason"] == "barge_in"
    assert r["sentences_generated"] == 2 and r["audio_chunks"] == 2
    assert r["stored_memory_id"] and "extract" in w.events           # barge-in keeps fact extraction
    line = w.log_lines()[-1]                                          # not deferred: logged at once
    assert line["reply"] == " ".join(LONG[:2]) and line["interrupted"] is True
    assert LONG[2] not in w.logger.path_for("alice").read_text(encoding="utf-8")
    assert list(w.agent._users["alice"]["history"]) == [("My exam is on Monday.", " ".join(LONG[:2]))]


def test_a_clip_finished_after_the_cut_never_reaches_on_audio(tmp_path, no_fallback):
    w = long_world(tmp_path)
    token = TurnCancel()
    tts = w.agent.voice.csm.tts
    real_synth = tts.synth

    def synth(text, ref_text, ref_audio_24k):                         # the cut lands while sentence 3 is made
        out = real_synth(text, ref_text, ref_audio_24k)
        if text == LONG[2]:
            token.cancel("barge_in")
        return out

    tts.synth = synth
    got = Chunks()
    r = turn(w, "Today was a long day.", play=False, on_audio=got, cancel=token)
    assert got.texts == list(LONG[:2]) and r["audio_chunks"] == 3   # made, but dropped
    assert r["sentences_generated"] == 2 and r["reply"] == " ".join(LONG[:2])


def test_a_timeout_after_the_mood_update_skips_fact_extraction_only(tmp_path, no_fallback):
    w = long_world(tmp_path)
    token = TurnCancel()
    r = turn(w, "My exam is on Monday.", fact="The user has an exam on Monday.", play=False,
             on_audio=cut_at(token, 1, reason="timeout"), cancel=token)
    assert r["status"] == "ok" and r["interrupt_reason"] == "timeout" and r["reply"] == LONG[0]
    assert "extract" not in w.events and r["stored_memory_id"] is None and r["fact"] is None
    assert "mood" in w.events and w.log_lines()[-1]["interrupt_reason"] == "timeout"


@pytest.mark.parametrize("where", ["asr", "emotion"])
def test_a_cancel_before_the_mood_update_stores_nothing(tmp_path, where):
    w = World(tmp_path)
    turn(w, "My exam is on Monday.", fact="The user has an exam on Monday.")       # turn 1, normal
    mood_before = w.agent._users["alice"]["mood"].get_mood_vector()
    facts_before = w.memory.list_user_facts("alice")
    token = TurnCancel()
    stage, name = (w.asr, "transcribe") if where == "asr" else (w.emotion, "predict_array")
    real = getattr(stage, name)

    def cut(*a, **k):
        out = real(*a, **k)
        token.cancel("timeout")
        return out

    setattr(stage, name, cut)
    w.events.clear()
    r = turn(w, "I passed my driving test.", fact="The user passed a driving test.", cancel=token)
    assert set(r) == set(RESULT_FIELDS) and r["status"] == "cancelled" and r["status"] in STATUSES
    assert r["turn_id"] is None and r["log_file"] is None and r["interrupt_reason"] == "timeout"
    assert not {"mood", "memory", "llm", "tts", "extract", "log"} & set(w.events)
    assert w.agent._users["alice"]["mood"].get_mood_vector() == mood_before
    assert w.memory.list_user_facts("alice") == facts_before and len(w.log_lines()) == 1
    assert len(w.agent._users["alice"]["history"]) == 1
    setattr(stage, name, real)
    nxt = turn(w, "Hello again.")
    assert nxt["turn_id"].endswith("-2")                              # no gap: the cancelled turn never counted


def test_a_cancel_before_the_first_sentence_speaks_nothing_and_uses_no_template(tmp_path):
    w = World(tmp_path)
    token = TurnCancel()
    real = w.memory.retrieve_relevant

    def cut(*a, **k):                                                  # after the mood update, before the LLM
        token.cancel("stop_button")
        return real(*a, **k)

    w.memory.retrieve_relevant = cut
    r = turn(w, "My exam is on Monday.", play=False, on_audio=Chunks(), cancel=token)
    assert r["status"] == "ok" and r["reply"] == "" and r["interrupted"] is True
    assert "tts" not in w.events and w.voice.spoken == []             # the voice was never called
    assert r["sentences_generated"] == 0 and w.log_lines()[-1]["reply"] == ""


def test_a_crisis_reply_cannot_be_cut_by_voice(tmp_path, no_fallback):
    w = csm_world(tmp_path)
    token = TurnCancel()
    refused = []
    got = Chunks()

    def on_audio(audio, sr, text):
        got(audio, sr, text)
        refused.append(token.cancel("barge_in"))

    r = turn(w, "I want to kill myself.", play=False, on_audio=on_audio, cancel=token)
    whole = tts_gpu.split_sentences(safety.SAFE_RESPONSE)
    assert r["status"] == "crisis" and got.texts == whole and not any(refused)
    assert r["interrupted"] is False and r["reply"] == safety.SAFE_RESPONSE


def test_the_stop_button_still_cuts_a_crisis_reply_and_is_logged(tmp_path, no_fallback):
    w = csm_world(tmp_path)
    token = TurnCancel()
    on_audio = cut_at(token, 1, reason="stop_button")
    r = turn(w, "I want to kill myself.", play=False, on_audio=on_audio, cancel=token)
    first = tts_gpu.split_sentences(safety.SAFE_RESPONSE)[0]
    assert on_audio.got.texts == [first] and r["reply"] == first
    line = w.log_lines()[-1]
    assert line["crisis"] is True and line["interrupted"] is True and line["interrupt_reason"] == "stop_button"


def test_defer_finish_logs_and_keeps_only_the_heard_sentences(tmp_path, no_fallback):
    w = long_world(tmp_path)
    r = turn(w, "My exam is on Monday.", fact="The user has an exam on Monday.", play=False, on_audio=Chunks(),
             defer_finish=True)
    assert r["status"] == "ok" and r["reply"] == " ".join(LONG) and r["log_file"] is None
    assert w.log_lines() == [] and list(w.agent._users["alice"]["history"]) == []   # waiting for finish_turn
    assert r["stored_memory_id"]                                      # memory is written in run_turn as usual
    assert w.agent.pending_turn("alice") == r["turn_id"]
    done = w.agent.finish_turn("alice", r["turn_id"], heard_sentences=2, interrupted=True, reason="barge_in",
                               heard_seconds=0.15)
    assert done["log_file"] and w.agent.pending_turn("alice") is None
    line = w.log_lines()[-1]
    assert line["reply"] == " ".join(LONG[:2]) and line["interrupted"] is True
    assert (line["interrupt_reason"], line["sentences_generated"], line["sentences_heard"], line["heard_seconds"],
            line["heard_estimated"]) == ("barge_in", 5, 2, 0.15, False)
    raw = w.logger.path_for("alice").read_text(encoding="utf-8")
    assert all(s not in raw for s in LONG[2:])                        # unspoken text never reaches the log
    assert list(w.agent._users["alice"]["history"]) == [("My exam is on Monday.", " ".join(LONG[:2]))]
    assert w.agent.finish_turn("alice", r["turn_id"], 5) is None      # already finished: nothing happens


def test_defer_finish_when_everything_was_heard_keeps_the_reply_as_written(tmp_path, no_fallback):
    w = long_world(tmp_path)
    r = turn(w, "Today was a long day.", play=False, on_audio=Chunks(), defer_finish=True)
    w.agent.finish_turn("alice", r["turn_id"], heard_sentences=5, heard_seconds=0.5)
    line = w.log_lines()[-1]
    assert line["reply"] == " ".join(LONG) and line["interrupted"] is False and line["interrupt_reason"] is None
    assert line["sentences_heard"] == 5 and line["heard_seconds"] == 0.5


def test_a_disconnect_logs_that_nothing_was_heard(tmp_path, no_fallback):
    w = long_world(tmp_path)
    r = turn(w, "Today was a long day.", play=False, on_audio=Chunks(), defer_finish=True)
    w.agent.finish_turn("alice", r["turn_id"], heard_sentences=0, interrupted=True, reason="disconnect")
    line = w.log_lines()[-1]
    assert line["reply"] == "" and line["interrupt_reason"] == "disconnect" and line["sentences_heard"] == 0
    assert list(w.agent._users["alice"]["history"]) == [("Today was a long day.", "")]


def test_a_deferred_crisis_turn_is_logged_at_finish_and_never_goes_to_history(tmp_path, no_fallback):
    w = csm_world(tmp_path)
    r = turn(w, "I want to kill myself.", play=False, on_audio=Chunks(), defer_finish=True)
    assert r["status"] == "crisis" and w.log_lines() == []
    w.agent.finish_turn("alice", r["turn_id"], heard_sentences=5)
    assert w.log_lines()[-1]["reply"] == safety.SAFE_RESPONSE
    assert list(w.agent._users["alice"]["history"]) == []


def test_safety_net_finishes_an_unfinished_turn_first_with_an_estimate(tmp_path, no_fallback):
    w = long_world(tmp_path)
    r1 = turn(w, "My exam is on Monday.", play=False, on_audio=Chunks(), defer_finish=True)
    r2 = turn(w, "Hello again.", play=False, on_audio=Chunks())       # nobody called finish_turn for r1
    lines = w.log_lines()
    assert [ln["turn_id"] for ln in lines] == [r1["turn_id"], r2["turn_id"]]   # r1 first
    assert lines[0]["heard_estimated"] is True and 1 <= lines[0]["sentences_heard"] <= 5
    assert lines[0]["reply"] in (" ".join(LONG[:n]) for n in range(1, 6))
    hist = list(w.agent._users["alice"]["history"])
    assert hist[0] == ("My exam is on Monday.", lines[0]["reply"]) and len(hist) == 2
    assert w.llm.calls[-1]["history"] == hist[:1]                      # r2's LLM saw r1's heard text only


def test_finish_turn_refuses_bad_reasons_and_unknown_turns(tmp_path):
    w = World(tmp_path)
    with pytest.raises(ValueError, match="reason"):
        w.agent.finish_turn("alice", "x", 0, reason="bored")
    assert w.agent.finish_turn("alice", "nope", 0) is None
    r = turn(w, "Today was a long day.", defer_finish=True)
    w.agent.delete_user_data("alice")                                 # deleted while pending: never logged
    assert w.agent.finish_turn("alice", r["turn_id"], 1) is None and w.log_lines() == []


def test_without_cancel_or_defer_the_new_log_fields_are_empty(tmp_path):
    w = World(tmp_path)
    turn(w, "Today was a long day.")
    line = w.log_lines()[-1]
    assert (line["interrupted"], line["interrupt_reason"], line["sentences_generated"], line["sentences_heard"],
            line["heard_seconds"], line["heard_estimated"]) == (False, None, None, None, None, None)
    assert line["reply"] == " ".join(REPLY)


def test_estimate_heard_counts_clips_that_had_started():
    clips = [1.0, 2.0, 0.5]
    assert estimate_heard(clips, None, 10.0) == (0, 0.0)
    assert estimate_heard([], 0.0, 10.0) == (0, 0.0)
    assert estimate_heard(clips, 10.0, 10.0) == (1, 0.0)              # clip 1 starts at once
    assert estimate_heard(clips, 10.0, 10.9) == (1, 0.9)
    assert estimate_heard(clips, 10.0, 11.0) == (2, 1.0)              # clip 2 starts at 1.0 s
    assert estimate_heard(clips, 10.0, 13.2) == (3, 3.2)
    assert estimate_heard(clips, 10.0, 99.0) == (3, 3.5)              # capped at the total


def test_cancel_must_be_a_turn_cancel(tmp_path):
    w = World(tmp_path)
    with pytest.raises(ValueError, match="TurnCancel"):
        turn(w, "Hello.", cancel=object())


def test_finish_turn_logs_the_echo_diagnostics_it_is_given(tmp_path, no_fallback):
    w = long_world(tmp_path)
    r = turn(w, "Today was a long day.", play=False, on_audio=Chunks(), defer_finish=True)
    w.agent.finish_turn("alice", r["turn_id"], heard_sentences=5, heard_seconds=0.5, echo_peak_prob=0.4237,
                        rejected_strict_starts=2)
    line = w.log_lines()[-1]
    assert line["echo_peak_prob"] == 0.4237 and line["rejected_strict_starts"] == 2
    r2 = turn(w, "And another thing.", play=False, on_audio=Chunks(), defer_finish=True)
    w.agent.finish_turn("alice", r2["turn_id"], heard_sentences=1, interrupted=True, reason="barge_in")
    line2 = w.log_lines()[-1]
    assert line2["echo_peak_prob"] is None and line2["rejected_strict_starts"] is None   # not measured: None


def test_the_command_line_logs_no_echo_numbers(tmp_path):
    w = World(tmp_path)
    turn(w, "Today was a long day.")
    line = w.log_lines()[-1]
    assert set(line) == set(live_agent_gpu.LOG_FIELDS)
    assert line["echo_peak_prob"] is None and line["rejected_strict_starts"] is None


# ---------------------------------------------------------------- step 8: the "What I remember" page (agent side)

def _facts(w):
    ids = {}
    for user, fact in (("alice", "The user has an exam on Monday."), ("alice", "The user likes pizza."),
                       ("bob", "The user plays chess.")):
        ids[fact] = w.memory.store(user, fact, None, {}, 0.5)
    return ids


def test_list_memories_shows_only_this_users_facts_newest_first(tmp_path):
    w = World(tmp_path)
    ids = _facts(w)
    got = w.agent.list_memories("alice")
    assert [g["fact"] for g in got] == ["The user likes pizza.", "The user has an exam on Monday."]
    assert all(set(g) == {"memory_id", "fact", "timestamp"} for g in got)     # no mood snapshot, no importance
    assert ids["The user plays chess."] not in {g["memory_id"] for g in got}
    assert w.agent.list_memories("carol") == []
    with pytest.raises(ValueError):
        w.agent.list_memories("../alice")


def test_forget_deletes_only_this_users_fact_and_it_is_never_retrieved_again(tmp_path):
    w = World(tmp_path)
    ids = _facts(w)
    exam = ids["The user has an exam on Monday."]
    assert [h["memory_id"] for h in w.memory.retrieve_relevant("alice", "my exam on Monday")] == [exam]
    assert w.agent.forget("alice", ids["The user plays chess."]) is False             # bob's fact: refused
    assert [f["fact"] for f in w.memory.list_user_facts("bob")] == ["The user plays chess."]
    assert w.agent.forget("alice", exam) is True
    assert w.agent.forget("alice", exam) is False                                     # already gone
    assert w.agent.forget("alice", "") is False and w.agent.forget("alice", None) is False
    assert w.memory.retrieve_relevant("alice", "my exam on Monday") == []
    r = turn(w, "My exam on Monday is close.")                                        # a turn that used to recall it
    assert r["retrieved_memories"] == [] and exam not in w.logger.path_for("alice").read_text(encoding="utf-8")
