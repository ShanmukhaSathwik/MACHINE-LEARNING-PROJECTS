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
