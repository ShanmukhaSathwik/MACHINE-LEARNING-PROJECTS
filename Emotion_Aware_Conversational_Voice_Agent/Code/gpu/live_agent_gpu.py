"""
live_agent_gpu.py - the live agent turn loop (GPU demo build, step 9a). No microphone yet (step 9b).

LiveAgent(cfg, asr=, emotion=, llm=, voice=, memory=, logger=, safety=, mood_factory=, extract_fn=)
Every part is injected, so tests run on stubs. This module imports no torch, no model and nothing from gpu/
at import time: load_real_parts() is the only place that does (and AgentVoice imports tts_gpu on first use).

run_turn(user_id, audio) - one fixed, deterministic order; the LLM never picks a tool or a step:
     0 consent    once per session per user (safety.consent_given). No consent -> refused: nothing is run,
                  recorded, logged or stored.
     1 asr        audio -> transcript. Silence-gated by ASR (asr.min_speech_seconds) or no word characters ->
                  the user is asked to repeat (REPEAT_PROMPT); no text is invented, nothing is stored or logged.
     2 safety     safety.check_crisis(transcript). Match -> SAFE_RESPONSE with SAFE_STRATEGY's voice (crisis=True);
                  emotion, mood, memory, LLM and fact extraction are skipped; no memory; the turn IS logged.
     3 emotion    probabilities (4 classes); confidence = top-1, margin = top-1 minus top-2.
     4 abstain    confidence < brain.tau_conf (gpu_config.yaml; the MoodManagerV2 built from it holds the value).
     5 mood       MoodManagerV2.update: on abstain the mood holds, and after brain.check_in_after abstains in a
                  row outside DEFAULT it raises check_in. -> strategy, check_in, reason, tts_tags (strategy only).
     6 memory     memory.retrieve_relevant(user_id, transcript, memory.top_k): this user's facts only.
                  Backend from memory.backend (build_memory): chroma (MiniLM, facts below memory.min_similarity are
                  never recalled) or JSON; if chroma fails to load at startup the agent warns and uses JSON
                  ("json-fallback"). Every log line records memory_backend and min_similarity (None unless chroma).
     7 prompt     response_generator.build_system_prompt(strategy, facts, check_in). The per-turn emotion label and
                  the probabilities never reach the LLM (P3).
     8 llm        llm.stream_reply(...) sentence by sentence (the "llm" stage times the first sentence); if it
                  fails before any sentence, response_generator.generate_reply_template (strategy, check_in).
     9 tts        voice.speak(stream, strategy): the remaining LLM sentences feed CSM as they arrive
                  (tts_gpu.speak_iter_with_fallback); CSM failure -> pyttsx3 -> printed text. Voice code receives
                  the strategy only (P6).
    10 extract    fact_extractor.extract_fact(USER transcript, llm_fn, emotional_spike) - never the reply (P5);
                  stored with source "user_turn" and the turn_id. importance from memory_manager.importance_from_turn
                  (an abstained turn counts as intensity 0, so it does not raise importance).
    11 log        one JSONL line (LOG_FIELDS) in results/logs/session_<user_id>_<stamp>.jsonl
                  (memory_manager.session_log_filename, so delete_all_my_data finds it).

Per-user isolation: mood state, conversation history, consent check, turn counter, memory and log file are all
keyed by user_id. delete_user_data(user_id) = memory_manager.delete_all_my_data (memories, consent record, that
user's session logs) + this session's state for that user.

run_turn(user_id, audio, sr=None, *, play=None, on_audio=None) (step 2 of the web plan):
    Every exit path returns exactly RESULT_FIELDS; status is ok / refused / repeat / delete / crisis (a delete turn
    says which step in delete_step; status_label() gives the old delete_confirm / deleted / delete_cancelled labels
    the command line and bench_gpu still show). play / on_audio go to AgentVoice.speak for this turn only: play=False
    plays nothing and waits on nothing; on_audio(audio, sr, sentence_text) gets each CSM sentence as soon as it exists.
    audio_produced says whether any audio was made (pyttsx3 / printed text never make any). Logging is unchanged.

Step 9b:
    Emotion model =ser.checkpoint (T3) through ser_gpu.load_ser_with_fallback; the pretrained ser.model only if the
    checkpoint is missing or fails to load (one warning). Every log line records ser_model {name, fallback}.
    Delete all my data by voice: safety.DELETE_PHRASE -> "say yes to confirm" -> next turn: yes deletes
    (delete_user_data), anything else cancels. Neither turn is logged, stored, added to history or fed to the mood.
    A crisis phrase still wins over everything (and cancels a pending deletion).
    Push-to-talk (--live): Enter starts, Enter stops (sounddevice, mic's own rate -> 16 kHz mono like
    scripts/record.py), capped at ser.max_seconds (the emotion model reads no more than that). q quits.
    Scripted mode (--script): several wav files as one conversation for one user, debug view per turn.
    Hands-free (--vad, step 3 of the web plan): gpu/vad_turns.py (Silero VAD) ends a turn after vad.silence_ms of
    silence (vad.max_turn_seconds cap, flagged); no Enter presses. The mic is open only while listening, never while
    the agent speaks (no barge-in). Push-to-talk (--live) is unchanged.
    latency (step 6 of the web plan): run_turn(..., t_end_of_speech=None) (keyword-only, optional) and one
    time.perf_counter clock: t_end_of_speech, t_turn_start, t_asr_done, t_ser_done, t_llm_first_token,
    t_first_sentence, t_first_audio, t_turn_done (seconds after the end of speech, or after turn start without it),
    time_to_first_audio_s and first_audio_after_turn_start_s, in the log line's latency field (and run_turn's
    result; the server's WebSocket turn_result does not carry it). --vad and gpu/server.py pass the end of speech
    (end_of_speech_time: the VAD's decision minus the silence it waited for).
    build_vad_detector / build_live_agent (step 4 of the web plan): the --vad detector and the real agent, built the
    same way for the command line and for gpu/server.py (the localhost WebSocket server).
    Barge-in and turn timeout (step 7 of the web plan; only gpu/server.py uses them, the command line and bench
    behave exactly as before): run_turn(..., cancel=TurnCancel(), defer_finish=True) and finish_turn(user_id,
    turn_id, heard_sentences, interrupted, reason). A cancel before the mood update gives status "cancelled"
    (nothing logged or stored); after it the reply simply ends at the cut. With defer_finish the history append
    and the log line wait for finish_turn, which keeps only the sentences that started playing: text the user
    never heard is never logged or added to history. Log fields: interrupted, interrupt_reason,
    sentences_generated, sentences_heard, heard_seconds, heard_estimated, echo_peak_prob, rejected_strict_starts.

CLI (consent is asked once, before anything is loaded and before the mic opens):
    python gpu/live_agent_gpu.py --wav data/my_voice_v2/01_neutral.wav --user sathwik --preset gpu_24gb
    python gpu/live_agent_gpu.py --live --user sathwik --preset gpu_24gb
    python gpu/live_agent_gpu.py --vad --user sathwik --preset gpu_24gb        (hands-free; Ctrl+C quits)
    python gpu/live_agent_gpu.py --script rehearsal.yaml --preset gpu_24gb [--user NAME] [--no-play]
    python gpu/live_agent_gpu.py --wav some.wav --user test --preset smoke_cpu --no-play
--script file: YAML {user: NAME (optional), turns: [{wav: PATH, label: LABEL (optional)}, ...]} or a list of
those, or a text/CSV file with one "PATH[,LABEL]" per line (# comments, an optional "wav,label" header).
Relative paths are taken from Code/, else from the script file's folder. Labels are printed, never given to the agent.
"""

import argparse
import json
import re
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
# scripts/ only: none of these import torch or anything from gpu/
import fact_extractor  # noqa: E402
import fallback_tts  # noqa: E402
import response_generator  # noqa: E402  (loads Code/.env; never prints it)
import safety as safety_module  # noqa: E402
from memory_manager import (  # noqa: E402
    MemoryManager,
    importance_from_turn,
    load_memory_config,
    make_memory_manager,
    session_log_filename,
)
from mood_manager import MoodManagerV2, tts_tags_for  # noqa: E402

STAGES = ("consent", "asr", "safety", "emotion", "abstain", "mood", "memory", "prompt", "llm", "tts", "extract", "log")
REPEAT_PROMPT = "Sorry, I didn't catch that. Could you say it again?"
REPEAT_STRATEGY = "NEUTRAL"
USER_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")   # becomes part of a log file name: no path separators
MIC_TARGET_SR = 16000          # same as scripts/record.py TARGET_SR (a test checks)
CODE_DIR = HERE.parent

LOG_FIELDS = (
    "user_id", "session_id", "turn_id", "timestamp", "status", "transcript", "crisis", "crisis_phrase",
    "emotion_probs", "confidence", "margin", "abstained", "mood_scores", "turns_above", "mode", "strategy",
    "check_in", "reason", "mood_params", "retrieved_memories", "system_prompt", "llm_backend", "llm_model",
    "llm_fell_back", "llm_error", "reply", "voice_path", "voice_error", "time_to_first_audio", "tts_tags",
    "stored_memory_id", "fact", "timings", "ser_model", "memory_backend", "min_similarity",
    "latency",
    "interrupted", "interrupt_reason", "sentences_generated", "sentences_heard", "heard_seconds", "heard_estimated",
    "echo_peak_prob", "rejected_strict_starts",
)
# step 7 of the web plan (barge-in, Stop button, turn timeout; see run_turn / finish_turn):
#   interrupted         True if the reply was cut (cancelled, or the browser left: "disconnect"), else False
#   interrupt_reason    one of FINISH_REASONS, or None
#   sentences_generated audio clips handed to on_audio (what the listener could have heard); None without on_audio
#   sentences_heard     clips that STARTED playing (finish_turn); None when not known (command line, bench)
#   heard_seconds       seconds of reply audio played, as reported to finish_turn; None when not known
#   heard_estimated     True when sentences_heard / heard_seconds were estimated from the clock (estimate_heard),
#                       False when reported, None when not known
#   echo_peak_prob      highest speech probability the barge-in detector heard while this reply played with no
#                       barge-in (gpu/server.py, vad_turns.take_stats): echo of the agent's voice + room; None when
#                       not measured (command line, bench, or the reply was interrupted)
#   rejected_strict_starts  strict (barge-in) speech starts dropped while it played (same conditions); None if not
CANCEL_REASONS = ("barge_in", "stop_button", "timeout")
FINISH_REASONS = CANCEL_REASONS + ("disconnect",)
# latency (step 6 of the web plan): one monotonic clock (time.perf_counter) across the turn. Each t_* is seconds after
# the reference (t_end_of_speech when the caller gave it, else t_turn_start), None if that point was not reached.
LATENCY_KEYS = ("t_end_of_speech", "t_turn_start", "t_asr_done", "t_ser_done", "t_llm_first_token",
                "t_first_sentence", "t_first_audio", "t_turn_done")
# run_turn returns exactly these keys on every exit path (LOG_FIELDS + fields that are never logged).
#   status          "ok" | "refused" | "repeat" | "delete" | "crisis" | "cancelled" (cancelled before the mood update:
#                   nothing logged or stored, mood unchanged; step 7)
#   delete_step     "confirm" | "done" | "cancelled" on a delete turn, else None
#   report          delete_all_my_data's report on delete_step "done", else None
#   asr_reason      why the user was asked to repeat ("silence", "empty", "no words in the transcript"), else None
#   audio_produced  True if the voice made audio (CSM); False for pyttsx3 / printed text / no voice call
#   audio_chunks    CSM clips made (one per spoken sentence); on_audio_error: the on_audio callback's first error
#   log_file        the session log written to (ok and crisis turns only), else None
#   retrieved_detail  step 8 (the page's debug panel): [{memory_id, fact, similarity, score}] for the facts retrieved
#                   this turn ([] = retrieval ran and found none), None when retrieval did not run. NEVER logged:
#                   fact text stays out of the session log (retrieved_memories there has no fact text).
RESULT_FIELDS = LOG_FIELDS + ("log_file", "asr_reason", "report", "delete_step", "audio_produced", "audio_chunks",
                              "on_audio_error", "retrieved_detail")
STATUSES = ("ok", "refused", "repeat", "delete", "crisis", "cancelled")
# The labels the command line, scripted runs and bench_gpu CSVs show for a delete turn (unchanged from step 9b).
DELETE_STATUS_LABELS = {"confirm": "delete_confirm", "done": "deleted", "cancelled": "delete_cancelled"}


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------

def check_user_id(user_id) -> str:
    if not isinstance(user_id, str) or not USER_ID_RE.fullmatch(user_id):
        raise ValueError(f"user_id must be letters, digits, '_', '.' or '-' (not starting with '.', '_' or '-'), "
                         f"got {user_id!r}")
    return user_id


def status_label(r) -> str:
    """The status as the command line has always shown it: a delete turn is shown by its step
    (delete_confirm / deleted / delete_cancelled); every other status as it is."""
    if r.get("status") == "delete":
        return DELETE_STATUS_LABELS.get(r.get("delete_step"), "delete")
    return r.get("status")


def end_of_speech_time(event, t_detected, preroll_ms, silence_ms) -> float:
    """time.perf_counter() value at which the user stopped talking, for a vad_turns turn_end event that was decided
    at t_detected (also perf_counter). The detector decides silence_ms after the last speech window; event.end is
    that last window plus the post-roll (min(preroll_ms, the pause), and the pause is at least silence_ms). A capped
    turn was cut while the user was still talking: its end is the end of speech. Accurate to one 32 ms window."""
    t, end = getattr(event, "t", None), getattr(event, "end", None)
    if not isinstance(t, (int, float)) or not isinstance(end, (int, float)):
        return t_detected
    post = 0.0 if getattr(event, "capped", False) else min(float(preroll_ms), float(silence_ms)) / 1000.0
    return t_detected - max(0.0, t - (end - post))


def latency_record(marks) -> dict:
    """The latency log field from perf_counter marks (LATENCY_KEYS): seconds after the reference, rounded to 1 ms,
    plus time_to_first_audio_s (after the end of speech: what the user waits, VAD pause included) and
    first_audio_after_turn_start_s (the part the pipeline controls)."""
    eos, start = marks.get("t_end_of_speech"), marks.get("t_turn_start")
    ref = eos if eos is not None else start
    out = {k: (round(marks[k] - ref, 3) if marks.get(k) is not None and ref is not None else None)
           for k in LATENCY_KEYS}
    first = marks.get("t_first_audio")
    out["time_to_first_audio_s"] = round(first - eos, 3) if first is not None and eos is not None else None
    out["first_audio_after_turn_start_s"] = (round(first - start, 3) if first is not None and start is not None
                                             else None)
    out["reference"] = "end_of_speech" if eos is not None else "turn_start"
    return out


def top1_margin(probs) -> tuple:
    """(confidence = top-1 probability, margin = top-1 minus top-2)."""
    ranked = sorted((float(v) for v in probs.values()), reverse=True)
    return ranked[0], ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)


def has_words(text) -> bool:
    return bool(re.search(r"\w", str(text or "")))


def _json_default(o):
    if hasattr(o, "item"):           # numpy scalar
        return o.item()
    if hasattr(o, "tolist"):         # numpy array
        return o.tolist()
    return str(o)


def _load_audio(audio, sr=None):
    """(array, sr) from a wav path, an (array, sr) tuple, or an array plus sr."""
    if isinstance(audio, (str, Path)):
        import soundfile as sf

        y, sr = sf.read(str(audio), dtype="float32")
        return y, sr
    if isinstance(audio, tuple) and len(audio) == 2:
        return audio
    if sr is None:
        raise ValueError("sr is required when audio is an array")
    return audio, sr


class TurnCancel:
    """Cancel token for one turn (step 7). cancel(reason) may be called from any thread; the first accepted reason
    wins and later calls return False. reason: one of CANCEL_REASONS. A crisis reply is protected from voice:
    run_turn calls protect_from_voice() on a crisis turn, after which cancel("barge_in") is refused (False), so the
    helpline text is always heard in full; "stop_button" and "timeout" still cancel it.
    is_set() is what llm_gpu's StopWhenClosed and run_turn's checks read."""

    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()
        self.reason = None
        self.voice_protected = False

    def cancel(self, reason) -> bool:
        if reason not in CANCEL_REASONS:
            raise ValueError(f"cancel reason must be one of {CANCEL_REASONS}, got {reason!r}")
        with self._lock:
            if self._event.is_set() or (reason == "barge_in" and self.voice_protected):
                return False
            self.reason = reason
            self._event.set()
            return True

    def protect_from_voice(self) -> bool:
        """From now on a barge-in cannot cancel this turn. False if it was already cancelled."""
        with self._lock:
            if self._event.is_set():
                return False
            self.voice_protected = True
            return True

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout=None) -> bool:
        return self._event.wait(timeout)


def _until_cancelled(sentences, cancel):
    """Yields sentences until cancel is set, then closes the source (so the LLM stops generating) and RETURNS.
    It never raises: speak_iter_with_fallback would take an exception for a CSM failure and speak the rest through
    the fallback voice. A sentence that arrives after the cancel is dropped."""
    it = iter(sentences)
    try:
        while not cancel.is_set():
            try:
                s = next(it)
            except StopIteration:
                return
            if cancel.is_set():
                return
            yield s
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            close()


def _fed(sentences, fed):
    """Passes sentences through, keeping each one in fed (the sentences the voice actually took). Closing it closes
    the source too (so the LLM stream is closed when the turn is cut)."""
    try:
        for s in sentences:
            fed.append(s)
            yield s
    finally:
        close = getattr(sentences, "close", None)
        if close is not None:
            close()


def estimate_heard(clip_seconds, t_first_audio, now) -> tuple:
    """(sentences that had started playing, seconds played) by the clock, when nobody reported it: playback assumed
    to start at t_first_audio (perf_counter of the first clip handed over) and run back to back. An ESTIMATE: logged
    with heard_estimated True. No clip handed over -> (0, 0.0)."""
    if t_first_audio is None or not clip_seconds:
        return 0, 0.0
    elapsed = max(0.0, float(now) - float(t_first_audio))
    started, start = 0, 0.0
    for seconds in clip_seconds:
        if start > elapsed:
            break
        started += 1
        start += float(seconds)
    return started, round(min(elapsed, sum(float(s) for s in clip_seconds)), 3)


class Stages:
    """Seconds per stage in the order they ran (a dict keeps insertion order)."""

    def __init__(self):
        self.times = {}

    @contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] = round(time.perf_counter() - t0, 4)


class TurnLogger:
    """One JSONL file per user per session: <log_dir>/session_<user_id>_<session stamp>.jsonl."""

    def __init__(self, log_dir, session_start=None):
        self.log_dir = Path(log_dir)
        self.session_start = session_start or datetime.now(timezone.utc)
        self.session_id = self.session_start.strftime("%Y%m%dT%H%M%SZ")

    def path_for(self, user_id) -> Path:
        return self.log_dir / session_log_filename(user_id, self.session_start)

    def log(self, user_id, record) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(user_id)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        return path


def build_memory(cfg_memory, memory_file, vector_store_dir, warn=None, embedding_function=None) -> tuple:
    """(memory, backend label) from memory.backend. "json" -> MemoryManager(memory_file), label "json".
    "chroma" -> ChromaMemoryManager(vector_store_dir), embedder loaded here once (warm_up), label "chroma".
    If chroma fails to load (chromadb missing, model cannot load, store cannot open) this warns and returns the
    JSON MemoryManager with label "json-fallback" - it never raises for that. An unknown backend still raises."""
    warn = warn or (lambda m: print(m, file=sys.stderr))
    conf = {"memory": dict(cfg_memory), "memory_file": Path(memory_file),
            "vector_store_dir": Path(vector_store_dir) if vector_store_dir else None}
    if conf["memory"].get("backend", "json") != "chroma":
        return make_memory_manager(conf), "json"
    memory = None
    try:
        memory = make_memory_manager(conf, embedding_function)
        memory.warm_up()
        return memory, "chroma"
    except Exception as e:  # noqa: BLE001 - any chroma failure falls back to JSON
        if memory is not None:
            try:
                memory.close()
            except Exception:  # noqa: BLE001
                pass
        warn(f"WARNING: chroma memory backend failed to load ({type(e).__name__}: {str(e)[:300]}); "
             f"falling back to the JSON memory file {conf['memory_file']} (logged as memory_backend json-fallback).")
        return MemoryManager(conf["memory_file"], cfg_memory), "json-fallback"


class AgentVoice:
    """Voice port: speak(text or iterable of sentences, strategy, crisis=False, play=None, on_audio=None)
    -> {"path", "error", "stats", "audio_produced", "audio_chunks", "on_audio_error", ...}.
    gpu/tts_gpu is imported on first use: a string goes to speak_with_fallback, a stream to speak_iter_with_fallback.
    csm = a loaded tts_gpu.CSMVoice, or None (fallback voice only). Receives the strategy only, never emotion (P6).

    play=None uses the play setting given at construction (as before). play=False for this call: nothing goes to the
    speakers and nothing waits on playback - CSM audio is only generated, and if the fallback is needed it prints the
    text instead of speaking it with pyttsx3. play=True plays even if the voice was built with play=False.
    on_audio(audio, sample_rate, sentence_text) is called once per CSM sentence as soon as its audio exists; its
    errors are recorded (on_audio_error), never raised. pyttsx3 / printed text make no audio and never call it."""

    def __init__(self, csm=None, play=True):
        self.csm = csm
        self.play = bool(play)

    def speak(self, sentences, strategy, crisis=False, play=None, on_audio=None) -> dict:
        import tts_gpu

        kw = {"voice": self.csm, "crisis": crisis, "play": self.play if play is None else bool(play)}
        if on_audio is not None:
            kw["on_audio"] = on_audio
        if play is False:
            kw["fallback_voice"] = False
        if isinstance(sentences, str):
            return tts_gpu.speak_with_fallback(sentences, strategy, **kw)
        return tts_gpu.speak_iter_with_fallback(sentences, strategy, **kw)


# ---------------------------------------------------------------------------------------------
# LiveAgent
# ---------------------------------------------------------------------------------------------

class LiveAgent:
    def __init__(self, cfg, *, asr, emotion, llm, voice, memory, logger, safety=safety_module,
                 mood_factory=None, consent_path=None, extract_fn=fact_extractor.extract_fact, ser_model=None,
                 memory_backend=None):
        self.cfg = cfg
        # "chroma", "json" or "json-fallback" (build_memory); min_similarity is logged only when chroma applies it
        self.memory_backend = memory_backend or getattr(memory, "backend", None)
        self.min_similarity = (float(memory.cfg["min_similarity"])
                               if self.memory_backend == "chroma" and "min_similarity" in getattr(memory, "cfg", {})
                               else None)
        # {name, fallback} of the emotion model actually loaded (ser_gpu.load_ser_with_fallback); in every log line
        self.ser_model = ({"name": ser_model.get("name"), "fallback": bool(ser_model.get("fallback"))}
                          if ser_model else None)
        self.asr, self.emotion, self.llm, self.voice = asr, emotion, llm, voice
        self.memory, self.logger, self.safety = memory, logger, safety
        self.mood_factory = mood_factory or (lambda: MoodManagerV2.from_config(cfg["brain"]))
        self.consent_path = consent_path or getattr(safety, "DEFAULT_CONSENT_PATH", None)
        self.extract_fn = extract_fn
        self.top_k = int(cfg["memory"]["top_k"])
        self.history_turns = int(cfg["llm"]["history_turns"])
        self.session_id = getattr(logger, "session_id", None) or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._users = {}

    # -- per-user state --

    def _state(self, user_id) -> dict:
        if user_id not in self._users:
            self._users[user_id] = {"mood": self.mood_factory(), "history": deque(maxlen=self.history_turns),
                                    "turns": 0, "consented": False, "pending_delete": False,
                                    "pending": None}       # a defer_finish turn waiting for finish_turn (step 7)
        return self._users[user_id]

    def _consent_ok(self, user_id) -> bool:
        """Checked against the consent file once per session; a refusal is re-checked next turn."""
        st = self._users.get(user_id)
        if st and st["consented"]:
            return True
        if not self.safety.consent_given(user_id, self.consent_path):
            return False
        self._state(user_id)["consented"] = True
        return True

    def delete_user_data(self, user_id) -> dict:
        """Memories, consent record and session logs (memory_manager.delete_all_my_data), plus this session's mood,
        history and consent state for the user. Returns delete_all_my_data's report."""
        check_user_id(user_id)
        report = self.memory.delete_all_my_data(user_id, self.logger.log_dir, self.consent_path)
        self._users.pop(user_id, None)
        return report

    # -- the "What I remember" page (step 8 of the web plan) --

    MEMORY_VIEW_KEYS = ("memory_id", "fact", "timestamp")

    def list_memories(self, user_id) -> list:
        """This user's facts for the page, newest first: [{memory_id, fact, timestamp}] (memory.list_user_facts; no
        mood snapshot or importance). Never another user's facts."""
        check_user_id(user_id)
        return [{k: r.get(k) for k in self.MEMORY_VIEW_KEYS} for r in self.memory.list_user_facts(user_id)]

    def forget(self, user_id, memory_id) -> bool:
        """Delete one of this user's facts for real (memory.delete). False for an unknown id or another user's
        fact. A forgotten fact is never retrieved again. The session's conversation history is not changed."""
        check_user_id(user_id)
        if not isinstance(memory_id, str) or not memory_id:
            return False
        return bool(self.memory.delete(user_id, memory_id))

    def _delete_by_voice(self, user_id, st, transcript, play=None, on_audio=None):
        """safety.DELETE_PHRASE -> ask for a spoken yes; the NEXT turn confirms (yes) or cancels (anything else).
        Returns the turn's result for these turns (status "delete", delete_step confirm / done / cancelled), None
        for an ordinary turn. Nothing here is logged or stored."""
        wants = getattr(self.safety, "wants_delete_all", safety_module.wants_delete_all)
        is_yes = getattr(self.safety, "is_spoken_yes", safety_module.is_spoken_yes)
        text = lambda name: getattr(self.safety, name, getattr(safety_module, name))  # noqa: E731

        def answer(step, reply, report=None):
            voice_rec = self._speak(reply, REPEAT_STRATEGY, play=play, on_audio=on_audio)
            r = self._record(user_id, None, transcript, "delete")
            r.update(delete_step=step, reply=reply, report=report)
            self._voice_fields(r, voice_rec)
            return r

        if st.get("pending_delete"):
            st["pending_delete"] = False
            if is_yes(transcript):
                report = self.delete_user_data(user_id)
                return answer("done", text("DELETE_DONE"), report)
            return answer("cancelled", text("DELETE_CANCELLED"))
        if wants(transcript):
            st["pending_delete"] = True
            return answer("confirm", text("DELETE_CONFIRM_PROMPT"))
        return None

    # -- speaking --

    def _speak(self, text_or_stream, strategy, crisis=False, play=None, on_audio=None) -> dict:
        """voice.speak, and if the voice itself raises (it should not), the fallback voice directly.
        play / on_audio are passed on only when given, so the call is exactly as before without them.
        play=False: the fallback prints the text instead of speaking it (nothing goes to the speakers)."""
        if isinstance(text_or_stream, str):
            text, stream = text_or_stream, None
        else:
            spoken = []
            stream = (spoken.append(s) or s for s in text_or_stream)
        kw = {k: v for k, v in (("play", play), ("on_audio", on_audio)) if v is not None}
        try:
            rec = self.voice.speak(text_or_stream if stream is None else stream, strategy, crisis=crisis, **kw)
            return dict(rec or {})
        except Exception as e:  # noqa: BLE001
            if stream is not None:
                for _ in stream:                 # drain: each item lands in `spoken` once
                    pass
                text = " ".join(spoken)
            path = fallback_tts.show(text) if play is False else fallback_tts.speak(text)
            return {"path": path, "error": f"voice crashed: {type(e).__name__}: {e}", "stats": None}

    # -- reply --

    def _llm_fn(self):
        return self.llm.as_llm_fn() if hasattr(self.llm, "as_llm_fn") else self.llm.complete

    def _reply_sentences(self, system_prompt, history, transcript, strategy, check_in, info, cancel=None):
        """LLM sentences; the template if the LLM fails (or says nothing) before its first sentence. Never raises.
        cancel (step 7): the LLM's stream_reply_cancellable is used when it has one (llm_gpu: stops at the next
        token); once the cancel is set there is no template either."""
        t0 = time.perf_counter()
        got = False
        stream = None
        try:
            cancellable = getattr(self.llm, "stream_reply_cancellable", None) if cancel is not None else None
            if cancellable is not None:
                stream = cancellable(system_prompt, history, transcript, strategy, cancel)
            else:
                stream = self.llm.stream_reply(system_prompt, history, transcript, strategy)
            for s in stream:
                got = True
                info["sentences"].append(s)
                yield s
            last = getattr(self.llm, "last_reply", None) or {}
            info.update(backend=last.get("backend"), model=last.get("model"), fell_back=bool(last.get("fell_back")))
            if last.get("errors"):
                info["error"] = "; ".join(str(e.get("error", e)) for e in last["errors"])
        except Exception as e:  # noqa: BLE001
            info["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            if got:                          # part of the reply is already out: stop, do not start over
                info["fell_back"] = True
        finally:
            # closed early (or failed): close the LLM stream too, so its generation thread stops (llm_gpu)
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        if not got and not (cancel is not None and cancel.is_set()):
            text = response_generator.generate_reply_template(strategy, transcript, check_in)
            info.update(backend="template", model=None, fell_back=True)
            info["sentences"].append(text)
            yield text
        info["seconds"] = round(time.perf_counter() - t0, 3)

    # -- the turn --

    def _record(self, user_id, turn_id, transcript, status) -> dict:
        """The result of every exit path: all RESULT_FIELDS, None / empty / False where a field does not apply.
        Only the LOG_FIELDS part is ever written to the log (ok and crisis turns, in _finish)."""
        rec = {k: None for k in RESULT_FIELDS}
        rec.update(user_id=user_id, session_id=self.session_id, turn_id=turn_id, status=status,
                   timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), transcript=transcript,
                   crisis=False, abstained=False, check_in=False, retrieved_memories=[], tts_tags=[],
                   ser_model=self.ser_model, memory_backend=self.memory_backend, min_similarity=self.min_similarity,
                   audio_produced=False, audio_chunks=0, interrupted=False)
        return rec

    def _voice_fields(self, rec, voice_rec):
        stats = voice_rec.get("stats") or {}
        rec.update(voice_path=voice_rec.get("path"), voice_error=voice_rec.get("error"),
                   time_to_first_audio=stats.get("time_to_first_audio") if isinstance(stats, dict) else None,
                   audio_produced=bool(voice_rec.get("audio_produced", False)),
                   audio_chunks=int(voice_rec.get("audio_chunks") or 0),
                   on_audio_error=voice_rec.get("on_audio_error"))

    @staticmethod
    def _mark_first_audio(marks, t_tts, voice_rec):
        """No on_audio callback to stamp the first chunk (command line): the voice's own time_to_first_audio,
        measured inside the tts stage, from t_tts. None if no audio was made (pyttsx3 / printed text)."""
        if marks.get("t_first_audio") is not None:
            return
        stats = voice_rec.get("stats") if isinstance(voice_rec, dict) else None
        ttfa = stats.get("time_to_first_audio") if isinstance(stats, dict) else None
        if isinstance(ttfa, (int, float)):
            marks["t_first_audio"] = t_tts + float(ttfa)

    def _finish(self, rec, stages, t_start, marks=None) -> dict:
        self._close_timings(rec, stages, t_start, marks)
        return self._write_log(rec, stages)

    @staticmethod
    def _close_timings(rec, stages, t_start, marks=None):
        if marks is not None:
            marks["t_turn_done"] = time.perf_counter()
            rec["latency"] = latency_record(marks)
        rec["timings"] = {**stages.times, "total": round(time.perf_counter() - t_start, 4)}   # "log" itself not in it

    def _write_log(self, rec, stages) -> dict:
        with stages("log"):
            path = self.logger.log(rec["user_id"], {k: rec[k] for k in LOG_FIELDS})
        rec["log_file"] = str(path) if path else None
        return rec

    # -- step 7: cancelled and deferred turns --

    @staticmethod
    def _is_cut(cancel) -> bool:
        return cancel is not None and cancel.is_set()

    def _cancelled_record(self, user_id, transcript, cancel, stages) -> dict:
        """status "cancelled": the turn stopped before the mood update. Nothing logged or stored, mood unchanged."""
        rec = self._record(user_id, None, transcript or None, "cancelled")
        rec.update(reason=f"turn cancelled ({cancel.reason}) before anything was stored", interrupted=True,
                   interrupt_reason=cancel.reason, timings=dict(stages.times))
        return rec

    @staticmethod
    def _cut_fields(rec, cancel, spoken, on_audio, fed=None):
        """interrupted / interrupt_reason / sentences_generated, and on a cut reply the reply is only what was handed
        over (on_audio), else what the voice took (fed): never the text the LLM wrote after the cut."""
        cut = cancel is not None and cancel.is_set()
        rec.update(interrupted=cut, interrupt_reason=cancel.reason if cut else None,
                   sentences_generated=len(spoken) if on_audio is not None else None)
        if cut and on_audio is not None:
            rec["reply"] = " ".join(t for t, _ in spoken if t)
        elif cut and fed is not None:
            rec["reply"] = " ".join(fed)

    def _defer(self, st, rec, stages, transcript, spoken, marks, history) -> dict:
        """defer_finish=True: keep the turn for finish_turn (history append + log line); return the result now."""
        st["pending"] = {"turn_id": rec["turn_id"], "rec": rec, "stages": stages, "transcript": transcript,
                         "spoken": list(spoken), "full_reply": rec["reply"], "history": history,
                         "t_first_audio": marks.get("t_first_audio")}
        rec["log_file"] = None
        return rec

    def _finish_pending(self, user_id):
        """Safety net: a deferred turn nobody finished is finished now, with heard estimated from the clock."""
        p = (self._users.get(user_id) or {}).get("pending")
        if p:
            heard, seconds = estimate_heard([s for _, s in p["spoken"]], p["t_first_audio"], time.perf_counter())
            self.finish_turn(user_id, p["turn_id"], heard, heard_seconds=seconds, estimated=True)

    def pending_turn(self, user_id):
        """turn_id of the deferred turn waiting for finish_turn, or None."""
        p = (self._users.get(user_id) or {}).get("pending")
        return p["turn_id"] if p else None

    def finish_turn(self, user_id, turn_id, heard_sentences, interrupted=False, reason=None, heard_seconds=None,
                    estimated=False, echo_peak_prob=None, rejected_strict_starts=None):
        """Finish a turn that run_turn(..., defer_finish=True) left open (step 7): append the HEARD reply to history
        (ok turns; crisis turns never go to history) and write its one log line. heard_sentences = clips that
        started playing (clamped to those handed over). The reply logged and kept is only those sentences, unless all
        of them were heard and nothing was cut (then the reply as written). Text never heard is not logged or kept.
        interrupted / reason (one of FINISH_REASONS) add to what run_turn recorded (a cancel inside the turn already
        set them). heard_seconds as reported; estimated=True marks an estimate (estimate_heard).
        echo_peak_prob / rejected_strict_starts: the server's echo diagnostics for a reply that played without a
        barge-in (None = not measured); logged as given, for tuning vad.barge_in.
        A turn that made no audio (pyttsx3 / printed text) and was not cut keeps its reply text and sentences_heard
        None (nothing was played, so nothing can be counted); a cut one keeps nothing (sentences_heard 0).
        Returns the logged result, or None if turn_id is not this user's pending turn (already finished, deleted)."""
        check_user_id(user_id)
        if reason is not None and reason not in FINISH_REASONS:
            raise ValueError(f"reason must be one of {FINISH_REASONS} or None, got {reason!r}")
        st = self._users.get(user_id)
        p = st.get("pending") if st else None
        if not p or p["turn_id"] != turn_id:
            return None
        st["pending"] = None
        rec, spoken = p["rec"], p["spoken"]
        cut = bool(rec.get("interrupted")) or bool(interrupted) or reason is not None
        rec.update(interrupted=cut, interrupt_reason=reason or rec.get("interrupt_reason"),
                   echo_peak_prob=None if echo_peak_prob is None else round(float(echo_peak_prob), 4),
                   rejected_strict_starts=None if rejected_strict_starts is None else int(rejected_strict_starts))
        if spoken or (cut and rec.get("sentences_generated") == 0):     # cut before any clip: nothing was heard
            k = max(0, min(int(heard_sentences), len(spoken)))
            if cut or k < len(spoken):
                rec["reply"] = " ".join(t for t, _ in spoken[:k] if t)
            rec.update(sentences_heard=k, heard_estimated=bool(estimated),
                       heard_seconds=None if heard_seconds is None else round(float(heard_seconds), 3))
        if p["history"]:
            st["history"].append((p["transcript"], rec["reply"] or ""))
        return self._write_log(rec, p["stages"])

    def run_turn(self, user_id, audio, sr=None, *, play=None, on_audio=None, t_end_of_speech=None, cancel=None,
                 defer_finish=False) -> dict:
        """One turn (order in the module docstring). Returns a dict with exactly RESULT_FIELDS on every path.
        play / on_audio go to the voice for everything spoken this turn (see AgentVoice.speak); None = as before.
        t_end_of_speech: time.perf_counter() value at which the user stopped talking (end_of_speech_time), so the
        latency log field can say how long the user waited; None (wav files, scripts) = measured from turn start.

        Step 7 (gpu/server.py; the command line and bench pass neither, so nothing changes for them):
        cancel: a TurnCancel. Checked after ASR and after emotion (before the mood update): either gives status
            "cancelled" with nothing logged or stored and the mood unchanged. During the reply the LLM stops at the
            next token (llm_gpu), the voice gets no further sentence (_until_cancelled returns, never raises, so the
            fallback voice is never used for a cut) and clips finished after the cut never reach on_audio. Then the
            turn ends normally with only what was handed over as the reply; fact extraction (from the USER
            transcript) still runs, except after a "timeout". A crisis reply is protected from a barge-in.
        defer_finish: ok and crisis turns keep their history append and log line for finish_turn (heard sentences
            from the browser); everything else (mood, memory, fact) happens here as usual. An unfinished turn is
            finished first when the same user's next turn starts (heard estimated, heard_estimated True)."""
        check_user_id(user_id)
        if cancel is not None and not (callable(getattr(cancel, "is_set", None)) and hasattr(cancel, "reason")):
            raise ValueError(f"cancel must be a TurnCancel (is_set() and reason), got {cancel!r}")
        self._finish_pending(user_id)
        t_start = time.perf_counter()
        stages = Stages()
        if t_end_of_speech is not None and not isinstance(t_end_of_speech, (int, float)):
            raise ValueError(f"t_end_of_speech must be a time.perf_counter() value, got {t_end_of_speech!r}")
        marks = {"t_end_of_speech": t_end_of_speech, "t_turn_start": t_start}
        spoken = []                                    # (sentence text, clip seconds) of each clip handed over
        if on_audio is not None:                       # stamp the first chunk handed over, then pass it on unchanged
            user_on_audio = on_audio

            def on_audio(audio_chunk, chunk_sr, text):
                if cancel is not None and cancel.is_set():
                    return None                        # cut: a clip finished after the cancel is never handed over
                marks.setdefault("t_first_audio", time.perf_counter())
                n = getattr(audio_chunk, "size", None)
                spoken.append((text, (len(audio_chunk) if n is None else int(n)) / float(chunk_sr or 1)))
                return user_on_audio(audio_chunk, chunk_sr, text)

        # 0. consent
        with stages("consent"):
            consented = self._consent_ok(user_id)
        if not consented:
            rec = self._record(user_id, None, None, "refused")
            rec["reason"] = "no consent on record: nothing was recorded or stored"
            return rec
        st = self._state(user_id)

        # 1. ASR
        with stages("asr"):
            y, sr = _load_audio(audio, sr)
            asr_out = self.asr.transcribe(y, sr=sr)
            transcript = " ".join(str(asr_out.get("text") or "").split())
        marks["t_asr_done"] = time.perf_counter()
        if self._is_cut(cancel):                            # step 7: nothing has changed yet
            return self._cancelled_record(user_id, transcript, cancel, stages)
        if asr_out.get("skipped") or not has_words(transcript):
            voice_rec = self._speak(REPEAT_PROMPT, REPEAT_STRATEGY, play=play, on_audio=on_audio)
            rec = self._record(user_id, None, transcript or None, "repeat")
            rec.update(reply=REPEAT_PROMPT, asr_reason=asr_out.get("reason") or "no words in the transcript",
                       timings=dict(stages.times))
            self._voice_fields(rec, voice_rec)
            return rec

        # 2. crisis check (first, always: it also cancels a pending deletion)
        with stages("safety"):
            crisis = self.safety.check_crisis(transcript)
        if crisis.get("matched"):
            st["pending_delete"] = False
        else:
            handled = self._delete_by_voice(user_id, st, transcript, play=play, on_audio=on_audio)
            if handled is not None:
                return handled                              # not logged, not stored, mood untouched

        st["turns"] += 1
        turn_id = f"{self.session_id}-{st['turns']}"
        if crisis.get("matched"):
            rec = self._record(user_id, turn_id, transcript, "crisis")
            strategy = self.safety.SAFE_STRATEGY
            if cancel is not None:
                cancel.protect_from_voice()                 # the helpline text is always heard in full
            rec.update(crisis=True, crisis_phrase=crisis.get("phrase"), strategy=strategy,
                       reason=f"crisis phrase {crisis.get('phrase')!r} matched: fixed safe response, "
                              "emotion / mood / memory / LLM skipped",
                       reply=self.safety.SAFE_RESPONSE, tts_tags=tts_tags_for(strategy))
            t_tts = time.perf_counter()
            with stages("tts"):
                voice_rec = self._speak(self.safety.SAFE_RESPONSE, strategy, crisis=True, play=play,
                                        on_audio=on_audio)
            self._voice_fields(rec, voice_rec)
            self._mark_first_audio(marks, t_tts, voice_rec)
            if cancel is not None or on_audio is not None:
                self._cut_fields(rec, cancel, spoken, on_audio)
            if defer_finish:
                self._close_timings(rec, stages, t_start, marks)
                return self._defer(st, rec, stages, transcript, spoken, marks, history=False)
            return self._finish(rec, stages, t_start, marks)      # no memory, no history

        rec = self._record(user_id, turn_id, transcript, "ok")

        # 3. emotion
        with stages("emotion"):
            emo = self.emotion.predict_array(y, sr)
            probs = {c: float(v) for c, v in emo["probs"].items()}
            confidence, margin = top1_margin(probs)
        marks["t_ser_done"] = time.perf_counter()
        if self._is_cut(cancel):                            # step 7: before the mood update, nothing is stored
            st["turns"] -= 1                                # this turn never happened: no gap in the turn ids
            return self._cancelled_record(user_id, transcript, cancel, stages)

        # 4. abstain gate (threshold: brain.tau_conf, held by the MoodManagerV2 built from the config)
        mood = st["mood"]
        with stages("abstain"):
            abstained = confidence < float(mood.tau_conf)

        # 5. mood (holds on abstain; check_in after brain.check_in_after abstains outside DEFAULT)
        with stages("mood"):
            profile = mood.update(probs, confidence)
            if bool(mood.abstained) != abstained:
                raise RuntimeError("abstain gate and MoodManagerV2 disagree; they must use the same tau_conf")
        vector = mood.get_mood_vector()
        strategy, check_in = profile["strategy"], profile["check_in"]
        rec.update(emotion_probs=probs, confidence=confidence, margin=margin, abstained=abstained,
                   mood_scores=vector, turns_above=vector.get("turns_on_target"), mode=profile["mode"],
                   strategy=strategy, check_in=check_in, reason=profile["reason"], tts_tags=profile["tts_tags"],
                   mood_params={k: getattr(mood, k, None) for k in MoodManagerV2.CONFIG_KEYS})

        # 6. memory (this user's facts only)
        with stages("memory"):
            hits = self.memory.retrieve_relevant(user_id, transcript, self.top_k)
        rec["retrieved_memories"] = [{k: h[k] for k in ("memory_id", "similarity", "importance", "score")}
                                     for h in hits]
        rec["retrieved_detail"] = [{k: h[k] for k in ("memory_id", "fact", "similarity", "score")}   # never logged
                                   for h in hits]

        # 7. prompt: strategy, facts, check_in - never the emotion label or probabilities
        with stages("prompt"):
            system_prompt = response_generator.build_system_prompt(strategy, [h["fact"] for h in hits] or None,
                                                                    check_in)
        rec["system_prompt"] = system_prompt

        # 8. LLM (first sentence) -> 9. TTS (the rest of the stream feeds the voice as it arrives)
        info = {"sentences": [], "backend": None, "model": None, "fell_back": False, "error": None, "seconds": None}
        fed = []                                        # sentences the voice took (step 7: a cut reply)
        with stages("llm"):
            sentences = self._reply_sentences(system_prompt, list(st["history"]), transcript, strategy, check_in,
                                              info, cancel=cancel)
            if cancel is not None:                      # stops handing sentences over once cancelled; never raises
                sentences = _fed(_until_cancelled(sentences, cancel), fed)
            # never None without a cancel (the template stands in); None = cancelled before the first sentence
            first = next(sentences, None)
        marks["t_first_sentence"] = time.perf_counter()
        # set by llm_gpu.LLM.stream_reply for this reply (None for the template, or an LLM without it)
        marks["t_llm_first_token"] = (getattr(self.llm, "last_stream_timing", None) or {}).get("t_first_token")
        t_tts = time.perf_counter()
        with stages("tts"):
            voice_rec = ({} if first is None else
                         self._speak(chain([first], sentences), strategy, play=play, on_audio=on_audio))
            for _ in sentences:                         # a voice that stopped early: still finish the reply text
                pass                                    # (with a cancel: ends at once and closes the LLM stream)
        reply = " ".join(info["sentences"])
        rec.update(reply=reply, llm_backend=info["backend"], llm_model=info["model"],
                   llm_fell_back=info["fell_back"], llm_error=info["error"])
        self._voice_fields(rec, voice_rec)
        self._mark_first_audio(marks, t_tts, voice_rec)
        if cancel is not None or on_audio is not None:
            self._cut_fields(rec, cancel, spoken, on_audio, fed)

        # 10. fact extraction from the USER transcript only (skipped after a timeout: step 7)
        with stages("extract"):
            importance, spike = importance_from_turn(probs, abstained, self.cfg["memory"])
            if not (self._is_cut(cancel) and cancel.reason == "timeout"):
                fact = self.extract_fn(transcript, self._llm_fn(), emotional_spike=spike)
                if fact:
                    snapshot = {"strategy": strategy, "mode": profile["mode"], "abstained": abstained,
                                "mood": vector}
                    rec["stored_memory_id"] = self.memory.store(user_id, fact, turn_id, snapshot, importance)
                    rec["fact"] = fact

        if defer_finish:
            self._close_timings(rec, stages, t_start, marks)
            return self._defer(st, rec, stages, transcript, spoken, marks, history=True)
        st["history"].append((transcript, rec["reply"]))
        return self._finish(rec, stages, t_start, marks)


# ---------------------------------------------------------------------------------------------
# Real components (the only place torch and the models are imported)
# ---------------------------------------------------------------------------------------------

def load_real_parts(preset=None, play=True, with_memory=True):
    """(cfg, parts) for LiveAgent(cfg, **parts): ASR, SER, LLM and CSM loaded and warmed up once.
    SER = the ser.checkpoint (T3) if it loads and its label order checks out, else the pretrained ser.model (one
    warning; parts["ser_model"] says which). A label-order mismatch stops here (ser_gpu.LabelOrderError).
    The CSM voice is loaded only when tts.backend is csm; if it fails to load, the agent uses the fallback voice.
    Memory (with_memory): build_memory on the real store (memory.backend; chroma loads its embedder here, falls back
    to JSON with a warning). with_memory=False (bench) opens no real store."""
    from device import setup
    import asr_gpu
    import llm_gpu
    import ser_gpu

    cfg, device, dtype = setup(preset)
    asr = asr_gpu.ASR(cfg, device, dtype).load().warm_up()
    emotion, ser_info = ser_gpu.load_ser_with_fallback(cfg, device, dtype,
                                                       warn=lambda m: print(m, file=sys.stderr))
    llm = llm_gpu.LLM(cfg, device, dtype).load().warm_up()
    csm = None
    if cfg["tts"].get("backend") == "csm":
        try:
            import tts_gpu

            csm = tts_gpu.CSMVoice.from_preset(preset)
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: CSM voice not loaded ({type(e).__name__}: {e}); using the fallback voice.",
                  file=sys.stderr)
    mconf = load_memory_config()
    parts = {"asr": asr, "emotion": emotion, "llm": llm, "voice": AgentVoice(csm, play=play),
             "logger": TurnLogger(mconf["log_dir"]), "ser_model": ser_info}
    if with_memory:
        memory, backend = build_memory(cfg["memory"], mconf["memory_file"], mconf["vector_store_dir"])
        parts.update(memory=memory, memory_backend=backend)
        print(memory_startup_line(memory, backend))
    return cfg, parts


def build_vad_detector(preset=None):
    """The hands-free turn detector: the preset's vad.* settings (vad.barge_in = the strict profile) + Silero VAD
    (gpu/vad_turns.py). Small and fast, so callers build it before the big models (a missing silero-vad fails early).
    Raises ValueError / ImportError / RuntimeError / OSError. Used by --vad and by gpu/server.py."""
    import vad_turns
    from device import load_config

    cfg = load_config(preset)
    settings, barge_in = vad_turns.VadSettings.from_config(cfg), vad_turns.BargeInSettings.from_config(cfg)
    return vad_turns.TurnDetector(settings, vad_turns.load_silero(), barge_in=barge_in)


def build_live_agent(preset=None, play=True):
    """load_real_parts + the "preset ...: parts loaded" line + LiveAgent(cfg, **parts) -> (cfg, agent).
    Raises what load_real_parts raises. Used by the command line and by gpu/server.py (play=False there: the
    browser plays the audio)."""
    t0 = time.perf_counter()
    cfg, parts = load_real_parts(preset, play=play)
    ser = parts.get("ser_model") or {}
    print(f"preset {cfg['preset']}: parts loaded in {time.perf_counter() - t0:.1f}s  "
          f"(tau_conf {cfg['brain']['tau_conf']}, check_in_after {cfg['brain']['check_in_after']}, "
          f"emotion model {ser.get('name')}{' [FALLBACK]' if ser.get('fallback') else ''})")
    return cfg, LiveAgent(cfg, **parts)


def memory_startup_line(memory, backend) -> str:
    where = memory.path
    if backend == "chroma":
        return f"memory     : backend chroma ({where}), min_similarity {float(memory.cfg['min_similarity']):.2f}"
    return f"memory     : backend {backend} ({where}), min_similarity not applied (word overlap)"


# ---------------------------------------------------------------------------------------------
# Debug view, push-to-talk, scripted conversations
# ---------------------------------------------------------------------------------------------

def debug_view(r) -> str:
    """Short per-turn view: transcript, abstained, confidence, mood scores, strategy, check_in, reason, voice path,
    time to first audio."""
    status = status_label(r)
    if status == "refused":
        return f"[refused] {r.get('reason')}"
    if status == "repeat":
        return f"[repeat] {r.get('asr_reason')} -> asked to repeat   voice {r.get('voice_path')}"
    if status in ("delete_confirm", "deleted", "delete_cancelled"):
        extra = ""
        if status == "deleted":
            rep = r.get("report") or {}
            extra = (f"   memories removed {rep.get('memories_removed')}, logs removed "
                     f"{len(rep.get('logs_removed') or [])}, consent revoked {rep.get('consent_revoked')}")
        return (f"[{status}] heard: {r.get('transcript')!r}   (not logged, not stored)   "
                f"voice {r.get('voice_path')}{extra}")
    lines = [f"transcript : {r.get('transcript')}"]
    if r.get("crisis"):
        lines.append(f"CRISIS     : {r.get('crisis_phrase')!r} -> safe response, NEUTRAL voice")
    else:
        conf = r.get("confidence")
        mood = r.get("mood_scores") or {}
        scores = "  ".join(f"{c} {mood[c]:.2f}" for c in ("neutral", "happy", "angry", "sad") if c in mood)
        lines.append(f"emotion    : confidence {conf:.2f}  " + ("ABSTAINED" if r.get("abstained") else "kept")
                     if conf is not None else "emotion    : n/a")
        lines.append(f"mood       : {scores}")
        lines.append(f"strategy   : {r.get('strategy')}" + ("   CHECK_IN" if r.get("check_in") else ""))
    lines.append(f"reason     : {r.get('reason')}")
    ttfa = r.get("time_to_first_audio")
    lines.append(f"voice      : {r.get('voice_path')}   time to first audio "
                 + (f"{ttfa:.2f} s" if isinstance(ttfa, (int, float)) else "n/a"))
    lat = r.get("latency") or {}
    if isinstance(lat.get("first_audio_after_turn_start_s"), (int, float)):
        stopped = lat.get("time_to_first_audio_s")
        lines.append(f"latency    : first audio "
                     + (f"{stopped:.2f} s" if isinstance(stopped, (int, float)) else "n/a")
                     + f" after you stopped ({lat['first_audio_after_turn_start_s']:.2f} s after the turn started)")
    return "\n".join(lines)


def chunks_to_16k(chunks, mic_sr, max_seconds):
    """Mic blocks -> one float32 mono array at 16 kHz, cut to max_seconds; the conversion scripts/record.py does
    (record at the mic's own rate, flatten, librosa.resample to 16 kHz)."""
    import numpy as np

    y = (np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks])
         if chunks else np.zeros(0, dtype=np.float32))
    y = y[: int(max_seconds * mic_sr)]
    if y.size and int(mic_sr) != MIC_TARGET_SR:
        import librosa

        y = librosa.resample(y, orig_sr=int(mic_sr), target_sr=MIC_TARGET_SR)
    return np.ascontiguousarray(y, dtype=np.float32)


def record_push_to_talk(max_seconds, input_fn=input, sd=None, print_fn=print):
    """Mic is open only between the two Enter presses (the first one is the caller's). Stops by itself at
    max_seconds; the user still presses Enter to go on. Returns 16 kHz mono float32."""
    import threading

    if sd is None:
        import sounddevice as sd
    mic_sr = int(sd.query_devices(kind="input")["default_samplerate"])
    cap = int(max_seconds * mic_sr)
    chunks, got, capped = [], [0], threading.Event()

    def callback(indata, frames, time_info, status):
        if got[0] >= cap:
            capped.set()
            raise sd.CallbackStop
        chunks.append(indata.copy())
        got[0] += len(indata)

    with sd.InputStream(samplerate=mic_sr, channels=1, dtype="float32", callback=callback):
        input_fn(f"  recording (max {max_seconds:g} s) ... press Enter to stop ")
    if capped.is_set():
        print_fn(f"  (stopped at the {max_seconds:g} s cap)")
    return chunks_to_16k(chunks, mic_sr, max_seconds)


def live_loop(agent, user_id, max_seconds, input_fn=input, record_fn=record_push_to_talk, print_fn=print) -> int:
    """Enter = talk (Enter again = stop), q = quit. Ends after a deletion (consent is gone) or a refusal."""
    while True:
        cmd = input_fn("\n[Enter] talk   [q] quit > ").strip().lower()
        if cmd == "q":
            return 0
        y = record_fn(max_seconds, input_fn=input_fn)
        r = agent.run_turn(user_id, (y, MIC_TARGET_SR))
        print_fn(debug_view(r))
        if status_label(r) == "deleted":
            print_fn("Your data was deleted and your consent withdrawn. Ending the session.")
            return 0
        if r["status"] == "refused":
            return 1


def listen_vad(detector, mic=None, print_fn=print):
    """One hands-free turn: open the mic, let the VAD detector (gpu/vad_turns.TurnDetector) decide when the user has
    finished (vad.silence_ms of silence, or vad.max_turn_seconds), close the mic. Returns the turn_end event
    (.audio = 16 kHz mono float32 with pre-roll, .capped). The mic is closed again before the agent answers."""
    import vad_turns

    return vad_turns.listen_turn(detector, mic=mic, on_speech=lambda ev: print_fn("  (hearing you...)"))


def vad_loop(agent, user_id, listen_fn, print_fn=print) -> int:
    """--vad: talk naturally, a pause ends the turn; no Enter presses. listen_fn() -> a vad_turns turn_end event.
    The mic is only open inside listen_fn, and run_turn returns after the reply has finished playing, so the mic
    never hears the agent's own voice (no barge-in). Ends after a deletion or a refusal, like live_loop; Ctrl+C quits."""
    print_fn("Hands-free mode: talk naturally; a pause ends your turn. The mic is off while the agent speaks. "
             "Ctrl+C quits.")
    try:
        while True:
            print_fn("\n[listening]")
            turn = listen_fn()
            t_detected = time.perf_counter()
            if turn.capped:
                print_fn(f"  (turn cut at the {turn.duration:.0f} s cap)")
            vad = (getattr(agent, "cfg", None) or {}).get("vad") or {}
            t_eos = end_of_speech_time(turn, t_detected, vad.get("preroll_ms", 0), vad.get("silence_ms", 0))
            r = agent.run_turn(user_id, (turn.audio, MIC_TARGET_SR), t_end_of_speech=t_eos)
            print_fn(debug_view(r))
            if status_label(r) == "deleted":
                print_fn("Your data was deleted and your consent withdrawn. Ending the session.")
                return 0
            if r["status"] == "refused":
                return 1
    except KeyboardInterrupt:
        print_fn("\nStopped.")
        return 0


def parse_script(path):
    """(user or None, [{"wav": Path, "label": str or None}]) from a YAML or a PATH[,LABEL] text/CSV file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    user, turns = None, []
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(text)
        if isinstance(data, dict):
            user, items = data.get("user"), data.get("turns")
        else:
            items = data
        if not isinstance(items, list) or not items:
            raise ValueError(f"{path}: expected a list of turns (or {{user, turns: [...]}})")
        for it in items:
            if isinstance(it, str):
                turns.append({"wav": it, "label": None})
            elif isinstance(it, dict) and it.get("wav"):
                turns.append({"wav": str(it["wav"]), "label": it.get("label")})
            else:
                raise ValueError(f"{path}: a turn needs a wav path, got {it!r}")
    else:
        for n, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if not turns and parts[0].lower() in ("wav", "path", "wav_path"):
                continue                                         # header
            turns.append({"wav": parts[0], "label": (parts[1] or None) if len(parts) > 1 else None})
        if not turns:
            raise ValueError(f"{path}: no wav paths found")
    resolved, missing = [], []
    for t in turns:
        p = Path(t["wav"])
        if not p.is_absolute():
            p = CODE_DIR / p if (CODE_DIR / p).is_file() else path.parent / p
        (resolved if p.is_file() else missing).append({"wav": p, "label": t["label"]})
    if missing:
        raise ValueError(f"{path}: wav file(s) not found: {[str(m['wav']) for m in missing]}")
    return (str(user) if user else None), resolved


def run_script(agent, user_id, turns, print_fn=print) -> list:
    """All turns as one conversation for user_id; the label (if any) is printed next to the view, never used."""
    results = []
    for i, t in enumerate(turns, 1):
        label = f"   label: {t['label']} (not given to the agent)" if t.get("label") else ""
        print_fn(f"\n--- turn {i}/{len(turns)}: {Path(t['wav']).name}{label}")
        r = agent.run_turn(user_id, t["wav"])
        print_fn(debug_view(r))
        results.append(r)
        if status_label(r) in ("deleted", "refused"):
            break
    return results


def _print_turn(r):
    print(f"\nstatus     : {status_label(r)}")
    if r["status"] not in ("ok", "crisis"):
        print(debug_view(r))
        return
    print(f"transcript : {r['transcript']}")
    if r["crisis"]:
        print(f"CRISIS     : phrase {r['crisis_phrase']!r} -> safe response, NEUTRAL voice")
    else:
        probs = "  ".join(f"{k}={v:.2f}" for k, v in r["emotion_probs"].items())
        print(f"emotion    : {probs}  confidence={r['confidence']:.2f}  margin={r['margin']:.2f}"
              + ("  ABSTAINED" if r["abstained"] else ""))
        print(f"mood       : mode={r['mode']}  strategy={r['strategy']}" + ("  CHECK_IN" if r["check_in"] else ""))
        print(f"memories   : {len(r['retrieved_memories'])} retrieved  (backend {r.get('memory_backend')}, "
              f"min_similarity {r.get('min_similarity')})")
        print(f"llm        : {r['llm_backend']} ({r['llm_model']})" + (f"  error={r['llm_error']}" if r["llm_error"] else ""))
    print(f"reason     : {r['reason']}")
    print(f"reply      : {r['reply']}")
    print(f"voice      : {r['voice_path']}  time_to_first_audio={r['time_to_first_audio']}"
          + (f"  error={r['voice_error']}" if r["voice_error"] else ""))
    if r.get("fact"):
        print(f"stored     : {r['fact']}  ({r['stored_memory_id']})")
    print(f"ser model  : {r.get('ser_model')}")
    print("timings    : " + "  ".join(f"{k} {v:.3f}s" for k, v in r["timings"].items()))
    print(f"log        : {r['log_file']}")


def _main():
    ap = argparse.ArgumentParser(description="Live agent (GPU demo build, steps 9a/9b).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wav", help="one turn from a wav file")
    mode.add_argument("--live", action="store_true", help="push-to-talk with the default microphone")
    mode.add_argument("--vad", action="store_true",
                      help="hands-free with the default microphone: a pause ends the turn (Silero VAD); Ctrl+C quits")
    mode.add_argument("--script", help="several wav files as one conversation (YAML or PATH[,LABEL] lines)")
    ap.add_argument("--user", help="user id (letters, digits, '_', '.', '-'); --script may name it instead")
    ap.add_argument("--preset", help="preset name (default: $AGENT_PRESET, else smoke_cpu)")
    ap.add_argument("--no-play", action="store_true", help="do not play audio (CSM audio is still generated)")
    args = ap.parse_args()

    turns = None
    user = args.user
    if args.script:
        try:
            script_user, turns = parse_script(args.script)
        except (OSError, ValueError) as e:
            ap.error(str(e))
        user = user or script_user
    if not user:
        ap.error("--user is required (or name the user in the --script file)")
    try:
        check_user_id(user)
    except ValueError as e:
        ap.error(str(e))
    if args.wav and not Path(args.wav).is_file():
        ap.error(f"wav file not found: {args.wav}")

    # Consent once, before anything is loaded and before the microphone opens.
    if not safety_module.consent_given(user) and not safety_module.ask_consent(user):
        print("No consent: nothing was run, recorded or stored.")
        return 1

    detector = None
    if args.vad:                       # VAD first (small, fast): a missing silero-vad fails before the big models load
        try:
            detector = build_vad_detector(args.preset)
        except (ValueError, ImportError, RuntimeError, OSError) as e:
            print(f"ERROR: VAD not available: {e}", file=sys.stderr)
            return 1

    try:
        cfg, agent = build_live_agent(args.preset, play=not args.no_play)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.wav:
        _print_turn(agent.run_turn(user, args.wav))
        return 0
    if args.script:
        run_script(agent, user, turns)
        return 0
    if args.vad:
        return vad_loop(agent, user, lambda: listen_vad(detector))
    return live_loop(agent, user, float(cfg["ser"]["max_seconds"]))


if __name__ == "__main__":
    sys.exit(_main())
