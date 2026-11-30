"""
server.py - localhost WebSocket server for the live conversation (step 4 of the web plan; barge-in: step 7).

    python gpu/server.py --stub                        (fake agent: no models, writes nothing; Silero VAD still runs)
    python gpu/server.py --stub --stub-tone-seconds 2  (longer stub replies: 3 tones of 2 s, to interrupt by ear)
    python gpu/server.py --preset gpu_24gb             (the real agent, built exactly like live_agent_gpu.py --vad)
    options: --host / --port (default: server: in gpu_config.yaml, 127.0.0.1:8765), --allow-remote

Endpoints: GET / (the browser page, gpu/web/index.html; step 5), GET /static/* (gpu/web/), GET /health,
WebSocket /ws. Open http://127.0.0.1:8765/?user=NAME in a browser. Loopback only: a host other than 127.0.0.1 / localhost / ::1 is refused
unless --allow-remote is given (also when the config file names it).

Protocol on /ws (every step-7 addition is a new message type or a new field: older clients keep working)
  Browser -> server
    {"type":"hello","user_id":"...","consent":true}   first message; consent must be the JSON value true.
                                                     Optional "echo_cancellation": false (the browser's own report
                                                     of its mic track) turns barge-in off for this session.
    binary frames                                    16 kHz mono int16 little-endian PCM, any size (an odd byte
                                                     count is refused with bad_audio and dropped)
    {"type":"end_of_audio"}                          optional: the browser stopped sending; a turn in progress ends
    {"type":"playback","turn_id":N,"state":"done"|"interrupted"|"stopped","heard_seq":K,"heard_seconds":S}
                                                     how much of turn N's reply played: K = the last audio seq that
                                                     STARTED playing (null = none), S = seconds played
    {"type":"stop_speaking"}                         the Stop button: cancels the reply being spoken (also a crisis
                                                     reply), logged as stop_button
    {"type":"list_memories"}                         step 8: the hello user's remembered facts -> memories
    {"type":"delete_memory","memory_id":"..."}       step 8: forget one of them -> memory_deleted, then memories
    {"type":"delete_all","confirm":true}             step 8: delete all my data (after the page asked the user):
                                                     data_deleted, session_end {reason: "deleted"}, close
  Server -> browser (JSON, except the binary frame after each "audio" header)
    ready         {user_id, mode, sample_rate, format, silence_ms, max_turn_seconds, barge_in, barge_in_note,
                   turn_timeout_seconds, features}   barge_in_note says why barge-in is off (None when it is on);
                                               features: what this server offers the page (step 8: "memories",
                                               "delete_all", "debug")
    listening     after ready and after every turn
    speech_start  {t}
    thinking      {duration, capped, turn_id}  the turn ended; the agent is working (incoming audio is ignored)
    speaking      just before the first audio header of a turn (not sent if the turn made no audio)
    audio         {seq, sample_rate, text, byte_length, format, turn_id} followed IMMEDIATELY by one binary frame of
                  byte_length bytes (int16 PCM). One sender task writes everything and sends a header and its frame
                  back to back, so nothing ever comes between them.
    turn_result   {turn_id, status, status_label, delete_step, transcript, reply, strategy, crisis, check_in,
                   audio_chunks, capped, debug}   turn_id here is the agent's own (log) turn id; debug (step 8):
                   {crisis, reason, strategy, mode, abstained, confidence, check_in, mood_scores, mood_target,
                    retrieved: [{memory_id, fact, similarity, score}]} for the "Why did it answer this way?" panel.
                   null = that value does not exist for this turn (emotion / retrieval did not run: crisis, repeat,
                   delete and stub turns), never an invented False or number; retrieved [] = retrieval ran, found none.
                   A crisis turn: crisis true, the override's strategy and reason, without the matched phrase.
    interrupted   {turn_id, reason, t}         reason barge_in | stop_button | timeout: stop playing turn N now; no
                                               audio of turn N follows
    turn_final    {turn_id, interrupted, interrupt_reason, reply, sentences_heard, sentences_generated,
                   heard_seconds, heard_estimated, echo_peak_prob, rejected_strict_starts}
                                               what was logged once turn N's playback ended or was cut: reply = only
                                               the sentences that started playing (finish_turn)
    memories      {facts: [{memory_id, fact, timestamp}]}   the hello user's facts, newest first ([] = none)
    memory_deleted {memory_id, deleted}        deleted false = not one of this user's facts (or already gone)
    data_deleted  {facts_removed, logs_removed, logs_skipped}   the real counts of a delete-all (button or spoken
                                               "delete all my data" + "yes"); logs_skipped = session logs kept
                                               because git tracks them or git could not check; session_end follows
    session_end   {reason} after a deletion or a refusal (like vad_loop); the server then closes the connection
    error         {code, message, retry}  codes: origin_refused, busy, hello_required, bad_hello, consent_required,
                  bad_audio, bad_message, turn_failed, turn_timeout (retry true), agent_stuck (retry false),
                  memory_failed (retry true), delete_failed (retry true)
  turn_id in thinking / audio / interrupted / turn_final / playback is this connection's turn number (1, 2, ...).
  One turn without interruption: ready, listening, speech_start, thinking, speaking, audio..., turn_result,
  listening, then turn_final (after the browser's playback report, or the estimate below).

Memories (step 8): list_memories / delete_memory run in the single worker (never at the same time as a turn) and
only ever for the user of this connection's hello: another user's memory_id gives deleted false. They need the
agent's list_memories / forget (LiveAgent and StubAgent have them; "memories" is in ready.features only then).
No login: the user is the name the page sends (from its ?user= address). On this localhost demo anyone at the
computer can open the page with another name and see and delete that name's facts.
Delete all (step 8): delete_all needs "confirm": true (else bad_message, nothing deleted). It cuts the reply that is
playing and the turn that is running (their audio is dropped; interrupted reason "delete_all"), ignores the mic from
then on, and queues agent.delete_user_data (facts, consent, session logs: memory_manager.delete_all_my_data, P9)
BEHIND any running turn in the single worker: a fact or log line that turn writes is removed with the rest, and no
finish_turn is submitted afterwards (one would find nothing to log). Then data_deleted, session_end, close.

Consent (minimal until the consent screen of step 8): the hello must carry "consent": true, else consent_required
and the connection closes before any audio is read: nothing is processed or stored. Real mode records it with the
existing safety.record_consent (the same data/consent.json the command line's ask_consent writes) if it is not on
record yet; run_turn's own consent check is unchanged. Stub mode keeps consent in memory only.

Concurrency: one connection at a time; run_turn runs in a single worker thread (LiveAgent is not thread-safe) with
play=False (the browser plays the audio). The on_audio callback only puts the chunk into the outgoing queue
(loop.call_soon_threadsafe); the sender task converts and sends it, so a slow connection never slows generation.
There is never a second worker: a new turn, and every finish_turn, queue behind the one running.

Phases (step 7): LISTENING -> THINKING (deaf: audio is ignored) -> SPEAKING (from the first audio frame sent until the
browser's playback report, or first send + the audio's length + ESTIMATE_MARGIN_S when no report comes) -> LISTENING.
  Barge-in on (server.barge_in, the detector has the vad.barge_in strict profile, and the browser did not report
  echo cancellation off): while the agent is audible the mic audio goes to the detector under the STRICT rules. A
  strict speech_start cancels the turn (TurnCancel "barge_in"), drops its remaining audio, sends interrupted then
  speech_start, switches the detector back to the normal rules WITHOUT a reset (so the speech that interrupted is the
  start of the next turn, pre-roll included), waits up to playback_report_wait_ms for the browser's report and then
  finish_turn(heard) -> turn_final. A crisis reply refuses a barge-in: the mic is ignored while it plays.
  Barge-in off: exactly as before step 7: audio is ignored while run_turn runs, LISTENING when it returns.
  Either way the agent runs with defer_finish=True: its log line and history wait for finish_turn, so only what was
  heard is kept. turn_final follows once playback ended (report or estimate; heard_estimated says which).
  Echo diagnostics: for a reply that was audible and not interrupted, the highest speech probability heard meanwhile
  and the strict starts rejected (vad_turns.take_stats) are printed and sent in turn_final.
Turn timeout: server.turn_timeout_seconds (stub_turn_timeout_seconds in --stub) from thinking until run_turn returns.
  Then: cancel "timeout", interrupted + error turn_timeout, back to listening; the turn's late audio is dropped and no
  turn_result is sent for it (turn_final follows when the worker has stopped).
Watchdog: a worker still running server.stuck_grace_seconds after a cancel -> error agent_stuck, the session is
  closed, /health says "stuck": true and every new connection is refused: restart the server (a Python thread cannot
  be killed).
Disconnects: a turn in progress finishes normally (memory, mood); only the sending stops. It is then finished with
heard 0 and reason "disconnect" (or what the browser had reported), so the log never claims a reply was heard. The
connection slot is kept until that turn ends; a new connection meanwhile is refused with "busy, finishing previous
turn".
"""
import argparse
import asyncio
import itertools
import json
import mimetypes
import re
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE / "web"
# Python takes file types from the Windows registry, where .js is sometimes text/plain: browsers then refuse to run
# the page's ES modules. Set it explicitly.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
NO_STORE = {"Cache-Control": "no-store"}     # an edited page shows up on reload
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import live_agent_gpu  # noqa: E402  (no torch, no model at import time)
from live_agent_gpu import RESULT_FIELDS, TurnCancel, check_user_id, estimate_heard, status_label  # noqa: E402

SAMPLE_RATE = 16000                          # what the browser sends (same as vad_turns.SAMPLE_RATE)
PCM_FORMAT = "pcm_s16le"
DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 8765
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
CLOSE_NORMAL, CLOSE_POLICY, CLOSE_INTERNAL, CLOSE_TRY_AGAIN = 1000, 1008, 1011, 1013
TURN_RESULT_KEYS = ("turn_id", "status", "delete_step", "transcript", "reply", "strategy", "crisis", "check_in",
                    "audio_chunks", "debug")
MOOD_CLASSES = ("neutral", "happy", "angry", "sad")
CRISIS_REASON_FALLBACK = "crisis phrase matched: fixed safe response, emotion / mood / memory / LLM skipped"
BUSY_ACTIVE = "busy: another session is active"
BUSY_FINISHING = "busy, finishing previous turn, retry shortly"
STUCK_MESSAGE = "the agent is stuck: restart the server"
SESSION_KEYS = ("barge_in", "turn_timeout_seconds", "stub_turn_timeout_seconds", "stuck_grace_seconds",
                "playback_report_wait_ms")
LISTENING, THINKING, SPEAKING = "listening", "thinking", "speaking"
PLAYBACK_STATES = ("done", "interrupted", "stopped")
ESTIMATE_MARGIN_S = 1.0                      # no playback report: playback is taken to end this long after the audio
WATCH_POLL_S = 0.05                          # how often the playback watcher re-checks while audio is still queued


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------

def resolve_bind(cfg, host=None, port=None, allow_remote=False) -> tuple:
    """(host, port): the command line wins, else server: in the config, else 127.0.0.1:8765.
    A host other than LOOPBACK_HOSTS needs allow_remote (even when the config file names it)."""
    conf = (cfg or {}).get("server") or {}
    host = str(host or conf.get("host") or DEFAULT_HOST)
    port = int(port if port is not None else conf.get("port", DEFAULT_PORT))
    if not 0 < port < 65536:
        raise ValueError(f"port must be 1-65535, got {port}")
    if host not in LOOPBACK_HOSTS and not allow_remote:
        raise ValueError(f"refusing to listen on {host}: only {', '.join(LOOPBACK_HOSTS)} without --allow-remote "
                         "(anyone who can reach this address could talk to the agent)")
    return host, port


@dataclass(frozen=True)
class SessionSettings:
    """Barge-in and turn timeout (step 7): server.barge_in, .turn_timeout_seconds, .stub_turn_timeout_seconds,
    .stuck_grace_seconds, .playback_report_wait_ms. Every key is required."""
    barge_in: bool
    turn_timeout_seconds: float
    stub_turn_timeout_seconds: float
    stuck_grace_seconds: float
    playback_report_wait_ms: float

    @classmethod
    def from_config(cls, cfg) -> "SessionSettings":
        conf = (cfg or {}).get("server")
        if not isinstance(conf, dict):
            raise ValueError("config has no server: block (see base.server in gpu/gpu_config.yaml)")
        missing = [k for k in SESSION_KEYS if k not in conf]
        if missing:
            raise ValueError(f"server config is missing {missing} (see base.server in gpu/gpu_config.yaml)")
        if not isinstance(conf["barge_in"], bool):
            raise ValueError(f"server.barge_in must be true or false, got {conf['barge_in']!r}")
        s = cls(barge_in=conf["barge_in"], **{k: float(conf[k]) for k in SESSION_KEYS[1:]})
        if min(s.turn_timeout_seconds, s.stub_turn_timeout_seconds, s.stuck_grace_seconds) <= 0 \
                or s.playback_report_wait_ms < 0:
            raise ValueError("server: turn_timeout_seconds, stub_turn_timeout_seconds and stuck_grace_seconds must be "
                             "> 0, playback_report_wait_ms >= 0")
        return s

    def turn_timeout(self, mode) -> float:
        return self.stub_turn_timeout_seconds if mode == "stub" else self.turn_timeout_seconds


def allowed_origins(port) -> frozenset:
    return frozenset({f"http://127.0.0.1:{port}", f"http://localhost:{port}"})


def to_pcm16(audio) -> bytes:
    """Agent audio (float in [-1, 1], or int16) -> int16 little-endian bytes."""
    y = np.asarray(audio).reshape(-1)
    if y.dtype == np.int16:
        return y.astype("<i2").tobytes()
    y = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    return (y * 32767.0).astype("<i2").tobytes()


def turn_result_message(r, capped) -> dict:
    msg = {"type": "turn_result", **{k: r.get(k) for k in TURN_RESULT_KEYS}}
    msg.update(status_label=status_label(r), capped=bool(capped), debug=debug_payload(r))
    return msg


def _crisis_reason(r):
    """The crisis override's own reason, with the matched phrase taken out (the page never shows it)."""
    reason, phrase = r.get("reason"), r.get("crisis_phrase")
    if not isinstance(reason, str):
        return None
    if isinstance(phrase, str) and phrase:
        reason = reason.replace(f"{phrase!r} ", "").replace(phrase, "")
        if re.search(re.escape(phrase), reason, re.IGNORECASE):
            return CRISIS_REASON_FALLBACK
    return re.sub(r"\s{2,}", " ", reason).strip()


def debug_payload(r) -> dict:
    """turn_result.debug (step 8): the turn's own values, never invented. Emotion values (abstained, confidence,
    check_in, mood) exist only when the emotion model ran this turn (confidence is set); retrieved only when retrieval
    ran (retrieved_detail is a list). Everything comes from this turn's run_turn result, i.e. the hello user's data."""
    emotion_ran = isinstance(r.get("confidence"), (int, float)) and not isinstance(r.get("confidence"), bool)
    crisis = bool(r.get("crisis"))
    mood = r.get("mood_scores") if emotion_ran and isinstance(r.get("mood_scores"), dict) else None
    detail = r.get("retrieved_detail")
    return {
        "crisis": crisis,
        "reason": _crisis_reason(r) if crisis else r.get("reason"),
        "strategy": r.get("strategy"),
        "mode": r.get("mode") if emotion_ran else None,
        "abstained": bool(r.get("abstained")) if emotion_ran else None,
        "confidence": float(r["confidence"]) if emotion_ran else None,
        "check_in": bool(r.get("check_in")) if emotion_ran else None,
        "mood_scores": ({c: float(mood[c]) for c in MOOD_CLASSES if isinstance(mood.get(c), (int, float))}
                        if mood else None),
        "mood_target": mood.get("target") if mood else None,
        "retrieved": ([{k: h.get(k) for k in ("memory_id", "fact", "similarity", "score")} for h in detail]
                      if isinstance(detail, list) else None),
    }


def data_deleted_message(report) -> dict:
    """The page's counts from a delete_all_my_data report (step 8)."""
    report = report or {}
    return {"type": "data_deleted", "facts_removed": int(report.get("memories_removed") or 0),
            "logs_removed": len(report.get("logs_removed") or []),
            "logs_skipped": len(report.get("logs_skipped_tracked") or []) + len(report.get("logs_skipped_unchecked") or [])}


# ---------------------------------------------------------------------------------------------
# Consent stores
# ---------------------------------------------------------------------------------------------

class FileConsent:
    """Real mode: the existing safety functions on the consent file run_turn checks (data/consent.json)."""

    def __init__(self, path=None):
        self.path = path or live_agent_gpu.safety_module.DEFAULT_CONSENT_PATH

    def given(self, user_id) -> bool:
        return live_agent_gpu.safety_module.consent_given(user_id, self.path)

    def record(self, user_id) -> None:
        live_agent_gpu.safety_module.record_consent(user_id, self.path)


class MemoryConsent:
    """Stub mode: consent kept in memory only (nothing is written)."""

    def __init__(self):
        self.users = set()

    def given(self, user_id) -> bool:
        return user_id in self.users

    def record(self, user_id) -> None:
        self.users.add(user_id)

    def revoke(self, user_id) -> bool:
        """True if consent was on record (like safety.revoke_consent)."""
        had = user_id in self.users
        self.users.discard(user_id)
        return had


# ---------------------------------------------------------------------------------------------
# Stub agent
# ---------------------------------------------------------------------------------------------

class StubAgent:
    """Same run_turn signature and result keys (RESULT_FIELDS) as LiveAgent; a canned reply. Per sentence it sleeps
    sentence_delay (pretend generation), then calls on_audio(tone, 24000, sentence) with a tone of its own pitch
    (440, 550, 660 Hz...) so the order can be heard. No models, no mic, no speakers, no files. Consent is checked
    against the store it is given (refused without it), like run_turn checks the consent file.
    Step 7, like LiveAgent: cancel (a TurnCancel; checked before the reply and before each sentence, and a clip made
    after the cut is never handed over), defer_finish, finish_turn(...) and pending_turn(user_id). Nothing is written:
    finished turns are kept in self.finished.
    Step 8: list_memories / forget like LiveAgent's, on in-memory demo facts: every ok turn "remembers" one fact
    "(stub) fact from turn N" (kept in self.facts only; nothing is written to disk). delete_user_data clears this
    user's demo facts, pending turn and in-memory consent and returns a report shaped like delete_all_my_data's."""

    SENTENCES = ("Hello, this is the stub agent.", "No models are loaded.", "Each sentence has its own tone.")
    SAMPLE_RATE = 24000
    DEFAULT_TONE_SECONDS = 0.4     # server.py --stub-tone-seconds changes it

    def __init__(self, consent, sentence_delay=0.3, tone_seconds=DEFAULT_TONE_SECONDS, sentences=None):
        self.consent = consent
        self.sentence_delay = float(sentence_delay)
        self.tone_seconds = float(tone_seconds)
        self.sentences = tuple(sentences or self.SENTENCES)
        self.turns = 0
        self.completed = []            # every finished result (tests check a turn finished after a disconnect)
        self.callback_seconds = []     # time spent inside each on_audio call
        self.pending = {}              # user_id -> a defer_finish turn waiting for finish_turn
        self.finished = []             # results finish_turn completed (what LiveAgent would log)
        self.facts = {}                # user_id -> [{memory_id, fact, timestamp}] demo facts, oldest first

    def tone(self, i) -> np.ndarray:
        t = np.arange(int(self.tone_seconds * self.SAMPLE_RATE)) / self.SAMPLE_RATE
        fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01) if t.size else t   # 10 ms fades: no clicks
        return (0.3 * fade * np.sin(2 * np.pi * (440.0 + 110.0 * i) * t)).astype(np.float32)

    def _pause(self, cancel) -> bool:
        """sentence_delay of pretend generation; True if the turn was cancelled meanwhile (returns at once then)."""
        if cancel is None:
            time.sleep(self.sentence_delay)
            return False
        return bool(cancel.wait(self.sentence_delay))

    def run_turn(self, user_id, audio, sr=None, *, play=None, on_audio=None, t_end_of_speech=None, cancel=None,
                 defer_finish=False) -> dict:
        check_user_id(user_id)
        self._finish_pending(user_id)
        t0 = time.perf_counter()
        self.last_t_end_of_speech = t_end_of_speech    # accepted like LiveAgent's; the stub logs nothing
        rec = {k: None for k in RESULT_FIELDS}
        rec.update(user_id=user_id, session_id="stub", timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   crisis=False, abstained=False, check_in=False, retrieved_memories=[], tts_tags=[],
                   audio_produced=False, audio_chunks=0, interrupted=False)
        if not self.consent.given(user_id):
            rec.update(status="refused", reason="no consent on record: nothing was recorded or stored")
            return rec
        y, sr = live_agent_gpu._load_audio(audio, sr)
        if cancel is not None and cancel.is_set():
            rec.update(status="cancelled", reason=f"turn cancelled ({cancel.reason}) before anything was stored",
                       interrupted=True, interrupt_reason=cancel.reason)
            return rec
        self.turns += 1
        rec.update(status="ok", turn_id=self.turns, transcript=f"(stub) heard {np.asarray(y).size / sr:.1f} s of audio",
                   strategy="NEUTRAL", reason="stub agent: canned reply", reply=" ".join(self.sentences),
                   llm_backend="stub", voice_path="stub")
        fact = {"memory_id": uuid.uuid4().hex, "fact": f"(stub) fact from turn {self.turns}",
                "timestamp": rec["timestamp"]}
        self.facts.setdefault(user_id, []).append(fact)
        rec.update(fact=fact["fact"], stored_memory_id=fact["memory_id"])
        spoken, t_first = [], None
        for i, text in enumerate(self.sentences):
            if self._pause(cancel):
                break
            clip = self.tone(i)
            rec["audio_chunks"] += 1
            rec["audio_produced"] = True
            if cancel is not None and cancel.is_set():
                break                                                       # made after the cut: never handed over
            if on_audio is not None and rec["on_audio_error"] is None:     # like tts_gpu._deliver
                t_first = t_first if t_first is not None else time.perf_counter()
                spoken.append((text, clip.size / self.SAMPLE_RATE))
                c0 = time.perf_counter()
                try:
                    on_audio(clip, self.SAMPLE_RATE, text)
                except Exception as e:  # noqa: BLE001
                    rec["on_audio_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                self.callback_seconds.append(time.perf_counter() - c0)
        cut = cancel is not None and cancel.is_set()
        rec.update(interrupted=cut, interrupt_reason=cancel.reason if cut else None,
                   sentences_generated=len(spoken) if on_audio is not None else None)
        if cut:
            rec["reply"] = " ".join(t for t, _ in spoken)
        rec["timings"] = {"total": round(time.perf_counter() - t0, 4)}
        if defer_finish:
            self.pending[user_id] = {"turn_id": rec["turn_id"], "rec": rec, "spoken": spoken, "t_first": t_first}
        self.completed.append(rec)
        return rec

    def pending_turn(self, user_id):
        p = self.pending.get(user_id)
        return p["turn_id"] if p else None

    def list_memories(self, user_id) -> list:
        check_user_id(user_id)
        return [dict(f) for f in reversed(self.facts.get(user_id, []))]       # newest first, copies

    def delete_user_data(self, user_id) -> dict:
        check_user_id(user_id)
        removed = len(self.facts.pop(user_id, []))
        self.pending.pop(user_id, None)
        revoke = getattr(self.consent, "revoke", None)
        return {"user_id": user_id, "memories_removed": removed, "consent_revoked": bool(revoke(user_id)) if revoke
                else False, "logs_removed": [], "logs_skipped_tracked": [], "logs_skipped_unchecked": []}

    def forget(self, user_id, memory_id) -> bool:
        check_user_id(user_id)
        mine = self.facts.get(user_id, [])
        keep = [f for f in mine if f["memory_id"] != memory_id]
        if len(keep) == len(mine):
            return False
        self.facts[user_id] = keep
        return True

    def _finish_pending(self, user_id):
        p = self.pending.get(user_id)
        if p:
            heard, seconds = estimate_heard([s for _, s in p["spoken"]], p["t_first"], time.perf_counter())
            self.finish_turn(user_id, p["turn_id"], heard, heard_seconds=seconds, estimated=True)

    def finish_turn(self, user_id, turn_id, heard_sentences, interrupted=False, reason=None, heard_seconds=None,
                    estimated=False, echo_peak_prob=None, rejected_strict_starts=None):
        """Like LiveAgent.finish_turn: keeps only the heard sentences as the reply; nothing is written."""
        if reason is not None and reason not in live_agent_gpu.FINISH_REASONS:
            raise ValueError(f"reason must be one of {live_agent_gpu.FINISH_REASONS} or None, got {reason!r}")
        p = self.pending.get(user_id)
        if not p or p["turn_id"] != turn_id:
            return None
        del self.pending[user_id]
        rec, spoken = p["rec"], p["spoken"]
        cut = bool(rec.get("interrupted")) or bool(interrupted) or reason is not None
        rec.update(interrupted=cut, interrupt_reason=reason or rec.get("interrupt_reason"),
                   echo_peak_prob=echo_peak_prob, rejected_strict_starts=rejected_strict_starts)
        if spoken or (cut and rec.get("sentences_generated") == 0):
            k = max(0, min(int(heard_sentences), len(spoken)))
            if cut or k < len(spoken):
                rec["reply"] = " ".join(t for t, _ in spoken[:k])
            rec.update(sentences_heard=k, heard_estimated=bool(estimated),
                       heard_seconds=None if heard_seconds is None else round(float(heard_seconds), 3))
        self.finished.append(rec)
        return rec


# ---------------------------------------------------------------------------------------------
# Server state and one connection
# ---------------------------------------------------------------------------------------------

class ServerState:
    """Everything the connections share. active / finishing / stuck are only touched on the event loop."""

    def __init__(self, agent, detector, consent, cfg, mode, port):
        self.agent, self.detector, self.consent, self.cfg, self.mode = agent, detector, consent, cfg, mode
        self.origins = allowed_origins(port)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")   # one turn at a time
        self.settings = SessionSettings.from_config(cfg)
        self.turn_timeout = self.settings.turn_timeout(mode)
        self.active = False       # a connection holds the slot
        self.finishing = False    # ... its browser has gone, its last turn is still running
        self.stuck = False        # the worker did not stop after a cancel: refuse everything, restart the server


class Turn:
    """One turn of a connection, as the event loop sees it (step 7). n = the connection's turn number (turn_id in
    thinking / audio / interrupted / turn_final / playback); turn_result keeps the agent's own turn_id."""

    def __init__(self, n, ev, cancel):
        self.n, self.ev, self.cancel = n, ev, cancel
        self.future = None            # run_turn in the executor
        self.raw_result = None        # run_turn's result, set in the worker thread (finish_turn reads it there)
        self.done = False             # run_turn returned (on the loop)
        self.dropped = False          # cut (barge-in / Stop / timeout): the sender skips its remaining audio
        self.interrupt_reason = None
        self.timed_out = False
        self.queued = 0               # audio items put in the outgoing queue
        self.handled = 0              # ... sent or skipped by the sender
        self.first_sent = None        # loop.time() when its first audio frame was sent
        self.clip_seconds = []        # length of every clip sent, in order
        self.report = None            # the browser's playback report
        self.report_event = asyncio.Event()
        self.finish_submitted = False
        self.echo = None              # take_stats() for an audible reply that was not interrupted


def make_on_audio(loop, out, turn=None):
    """The on_audio callback for one turn (runs in the worker thread). It ONLY puts the chunk into the outgoing
    queue; conversion and sending happen in the sender task, so a slow connection never slows generation."""
    seq = itertools.count()

    def put(item):
        if turn is not None:
            turn.queued += 1
        out.put_nowait(item)

    def on_audio(audio, sr, text):
        loop.call_soon_threadsafe(put, ("audio", turn, next(seq), audio, sr, text))

    return on_audio


class Session:
    """One accepted connection. All writes go through self.out -> _sender (one writer)."""

    def __init__(self, state: ServerState, ws):
        self.state, self.ws = state, ws
        self.loop = asyncio.get_running_loop()
        self.out = asyncio.Queue()
        self.user_id = None
        self.phase = LISTENING
        self.barge_in = False         # decided at the hello (config, strict profile, browser's echo cancellation)
        self.defer = callable(getattr(state.agent, "finish_turn", None))   # cancel + defer_finish + finish_turn
        self.memories = all(callable(getattr(state.agent, a, None)) for a in ("list_memories", "forget"))   # step 8
        self.can_delete_all = callable(getattr(state.agent, "delete_user_data", None))
        self.deleting = False        # delete_all accepted: the mic is ignored, no turn starts, the session ends
        self.gone = False            # the browser disconnected (or a send failed): drop what is left to send
        self.closed = asyncio.Event()
        self.turn_task = None
        self.turn_tasks = set()      # every _turn task still running (a cut one may outlive the next turn's start)
        self.tasks = set()           # playback watchers, report waits, watchdogs, turn_final senders
        self.finish_futures = []     # finish_turn jobs submitted to the executor
        self.turns = {}              # n -> Turn, until finished
        self.turn_seq = 0
        self.current = None          # the turn started last
        self.audible = None          # the turn whose audio is being played
        self.ignored_bytes = 0

    @property
    def busy(self) -> bool:
        return self.phase != LISTENING

    # -- output --

    def send(self, msg):
        self.out.put_nowait(("json", msg))

    def error(self, code, message, retry=False):
        self.send({"type": "error", "code": code, "message": message, "retry": bool(retry)})

    def close(self, code, reason=""):
        self.out.put_nowait(("close", code, reason))

    async def _sender(self):
        while True:
            item = await self.out.get()
            if item[0] == "stop":
                return
            if item[0] == "audio":
                turn = item[1]
                if turn is not None and (turn.dropped or self.gone):
                    turn.handled += 1                              # a cut turn: its late audio is never sent
                    continue
            if self.gone:
                continue
            try:
                if item[0] == "json":
                    await self.ws.send_text(json.dumps(item[1], default=live_agent_gpu._json_default))
                elif item[0] == "audio":
                    _, turn, seq, audio, sr, text = item
                    pcm = to_pcm16(audio)
                    if seq == 0:
                        self._on_first_audio(turn)
                        await self.ws.send_text(json.dumps({"type": "speaking"}))
                    header = {"type": "audio", "seq": seq, "sample_rate": int(sr), "text": text,
                              "byte_length": len(pcm), "format": PCM_FORMAT}
                    if turn is not None:
                        header["turn_id"] = turn.n
                    await self.ws.send_text(json.dumps(header))      # header, then its frame: nothing in between
                    await self.ws.send_bytes(pcm)
                    if turn is not None:
                        turn.clip_seconds.append(len(pcm) / 2 / float(sr))
                        turn.handled += 1
                elif item[0] == "close":
                    self.gone = True
                    await self.ws.close(code=item[1], reason=item[2][:120])
                    self.closed.set()
            except Exception:  # noqa: BLE001  (disconnected mid-send: stop sending, keep the turn going)
                self.gone = True
                self.closed.set()

    # -- the connection --

    async def run(self):
        sender = asyncio.create_task(self._sender())
        try:
            if await self._handshake():
                recv = asyncio.create_task(self._receive_loop())
                closed = asyncio.create_task(self.closed.wait())
                await asyncio.wait({recv, closed}, return_when=asyncio.FIRST_COMPLETED)
                for t in (recv, closed):
                    t.cancel()
                await asyncio.gather(recv, closed, return_exceptions=True)
        finally:
            try:
                running = [t for t in self.turn_tasks if not t.done()]
                if running:
                    self.gone = True
                    if self.state.stuck:
                        for t in running:
                            t.cancel()
                    else:
                        self.state.finishing = True        # new connections: "busy, finishing previous turn"
                        await asyncio.shield(asyncio.gather(*running, return_exceptions=True))
            except Exception:  # noqa: BLE001  (_turn reports its own errors)
                pass
            finally:
                try:
                    await self._finish_all_on_disconnect()
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                finally:
                    self.out.put_nowait(("stop",))
                    try:
                        await sender
                    except asyncio.CancelledError:         # the server itself is shutting down
                        sender.cancel()
                        raise

    async def _finish_all_on_disconnect(self):
        """The browser has gone: stop the helpers; every turn not finished yet is finished with what the browser
        had reported, else heard 0 and reason "disconnect"; then wait for those finish_turn jobs (not when stuck)."""
        for t in list(self.tasks):
            t.cancel()
        for turn in list(self.turns.values()):
            self._finish(turn, disconnect=True)
        if self.finish_futures and not self.state.stuck:
            done, not_done = await asyncio.wait(self.finish_futures, timeout=self.state.settings.stuck_grace_seconds)
            if not_done:
                self.state.stuck = True
                print(f"server: finish_turn still waiting {self.state.settings.stuck_grace_seconds:g} s after the "
                      f"client left; {STUCK_MESSAGE}", file=sys.stderr)

    async def _handshake(self) -> bool:
        """Read and check the hello. False = refused (the reason was sent and the connection is closing)."""
        msg = await self.ws.receive()
        if msg["type"] == "websocket.disconnect":
            self.gone = True
            return False
        try:
            hello = json.loads(msg["text"]) if msg.get("text") is not None else None
        except ValueError:
            hello = None
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            self.error("hello_required", 'the first message must be {"type":"hello","user_id":...,"consent":true}')
            self.close(CLOSE_POLICY, "hello required")
            return False
        try:
            user_id = check_user_id(hello.get("user_id"))
        except ValueError as e:
            self.error("bad_hello", str(e))
            self.close(CLOSE_POLICY, "bad hello")
            return False
        if hello.get("consent") is not True:
            self.error("consent_required", "consent is required before any audio is processed; nothing was stored")
            self.close(CLOSE_POLICY, "consent required")
            return False
        try:
            if not self.state.consent.given(user_id):
                self.state.consent.record(user_id)
        except (RuntimeError, OSError, ValueError) as e:      # e.g. safety.ConsentFileError: the file is never rewritten
            self.error("consent_required", f"consent could not be checked or recorded: {e}")
            self.close(CLOSE_INTERNAL, "consent store error")
            return False
        self.user_id = user_id
        det = self.state.detector
        det.reset()                                    # nothing left over from an earlier connection
        note = None
        if not self.state.settings.barge_in:
            note = "barge-in is off in the config (server.barge_in)"
        elif getattr(det, "b", None) is None:
            note = "barge-in is off: the detector has no strict profile (vad.barge_in)"
        elif hello.get("echo_cancellation") is False:
            note = "barge-in is off: the browser reports echo cancellation off (use headphones)"
        self.barge_in = note is None
        s = det.s
        self.send({"type": "ready", "user_id": user_id, "mode": self.state.mode, "sample_rate": SAMPLE_RATE,
                   "format": PCM_FORMAT, "silence_ms": s.silence_ms, "max_turn_seconds": s.max_turn_seconds,
                   "barge_in": self.barge_in, "barge_in_note": note,
                   "turn_timeout_seconds": self.state.turn_timeout, "features": self._features()})
        self.send({"type": "listening"})
        return True

    async def _receive_loop(self):
        while True:
            try:
                msg = await self.ws.receive()
            except (RuntimeError, OSError):
                msg = {"type": "websocket.disconnect"}
            if msg["type"] == "websocket.disconnect":
                self.gone = True
                return
            if msg.get("bytes") is not None:
                self._on_audio(msg["bytes"])
            elif msg.get("text") is not None:
                self._on_text(msg["text"])

    def _on_text(self, text):
        try:
            m = json.loads(text)
        except ValueError:
            m = None
        kind = m.get("type") if isinstance(m, dict) else None
        if kind == "end_of_audio":
            if self.phase == LISTENING and not self.deleting:
                self._handle_events(self.state.detector.flush())
        elif kind == "playback":
            self._on_playback(m)
        elif kind == "stop_speaking":
            self._on_stop()
        elif kind in ("list_memories", "delete_memory"):
            self._on_memory_request(kind, m)
        elif kind == "delete_all":
            self._on_delete_all(m)
        elif kind == "hello":
            self.error("bad_message", "hello was already received on this connection")
        else:
            self.error("bad_message", f"unknown message type {kind!r} (expected end_of_audio, playback, stop_speaking, "
                                      "list_memories, delete_memory, delete_all or binary audio)")

    def _on_audio(self, data):
        if len(data) % 2:
            self.error("bad_audio", f"audio frames must be 16-bit PCM (an even byte count), got {len(data)} bytes")
            return
        if self.deleting or self.phase == THINKING or (self.phase == SPEAKING and not self._hearing_while_speaking()):
            self.ignored_bytes += len(data)            # deaf: never reaches the detector
            return
        self._handle_events(self.state.detector.feed(np.frombuffer(data, dtype="<i2")))

    def _hearing_while_speaking(self) -> bool:
        """Barge-in: the mic is heard (strict rules) while a reply plays, except a crisis reply (voice-protected)."""
        a = self.audible
        return self.barge_in and a is not None and not a.cancel.voice_protected

    def _stream_t(self) -> float:
        return round(self.state.detector.pos / SAMPLE_RATE, 3)

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def _handle_events(self, events):
        for ev in events:
            if ev.kind == "speech_start":
                if self.phase == SPEAKING:
                    if getattr(ev, "profile", "normal") == "strict" and self.audible is not None:
                        self._barge_in(self.audible, ev)
                    continue
                self.send({"type": "speech_start", "t": round(ev.t, 3)})
            elif ev.kind == "turn_end":
                if self.phase != LISTENING:
                    continue
                self._start_turn(ev)
                return                                 # the rest of this block is ignored like any audio while busy

    # -- step 8: the "What I remember" page --

    def _features(self) -> list:
        return (["memories"] if self.memories else []) + (["delete_all"] if self.can_delete_all else []) + ["debug"]

    def _on_delete_all(self, m):
        if not self.can_delete_all:
            self.error("bad_message", "this agent cannot delete all data (delete_user_data)")
            return
        if m.get("confirm") is not True:
            self.error("bad_message", 'delete_all needs {"type":"delete_all","confirm":true} after the user confirmed; '
                                      "nothing was deleted")
            return
        if self.deleting:
            return
        self.deleting = True
        for turn in [t for t in dict.fromkeys((self.audible, self.current)) if t is not None]:
            if turn.dropped or (turn.done and turn is not self.audible):
                continue                               # already cut, or over and not playing: nothing to stop
            turn.cancel.cancel("stop_button")          # stop generating (a crisis reply accepts this reason too)
            self._cut(turn, "stop_button")             # its remaining audio is dropped
            self.send({"type": "interrupted", "turn_id": turn.n, "reason": "delete_all", "t": self._stream_t()})
            self._spawn(self._wait_worker(turn))       # the watchdog still applies
        for turn in self.turns.values():
            turn.finish_submitted = True               # nothing more is logged: the delete removes this session's logs
        agent, user_id = self.state.agent, self.user_id
        try:
            fut = self.loop.run_in_executor(self.state.executor, partial(agent.delete_user_data, user_id))
        except RuntimeError:                           # the executor is shut down (server stopping)
            return
        self._spawn(self._send_deleted(fut))

    async def _send_deleted(self, fut):
        try:
            report = await fut
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.deleting = False
            self.error("delete_failed", f"deleting your data failed: {type(e).__name__}: {str(e)[:200]}", retry=True)
            return
        self.send(data_deleted_message(report))
        self.send({"type": "session_end", "reason": "deleted"})
        self.close(CLOSE_NORMAL, "session ended")

    def _on_memory_request(self, kind, m):
        if not self.memories:
            self.error("bad_message", "this agent has no memory page (list_memories / forget)")
            return
        if kind == "delete_memory":
            memory_id = m.get("memory_id")
            if not isinstance(memory_id, str) or not memory_id or len(memory_id) > 200:
                self.error("bad_message", 'delete_memory needs {"type":"delete_memory","memory_id":"..."}')
                return
        else:
            memory_id = None
        agent, user_id = self.state.agent, self.user_id     # only ever the hello's user

        def job():                                          # in the worker: never at the same time as a turn
            deleted = agent.forget(user_id, memory_id) if memory_id is not None else None
            return deleted, agent.list_memories(user_id)

        try:
            fut = self.loop.run_in_executor(self.state.executor, job)
        except RuntimeError:                                # the executor is shut down (server stopping)
            return
        self._spawn(self._send_memories(fut, memory_id))

    async def _send_memories(self, fut, memory_id):
        try:
            deleted, facts = await fut
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.error("memory_failed", f"the memory store failed: {type(e).__name__}: {str(e)[:200]}", retry=True)
            return
        if memory_id is not None:
            self.send({"type": "memory_deleted", "memory_id": memory_id, "deleted": bool(deleted)})
        self.send({"type": "memories", "facts": [{k: f.get(k) for k in ("memory_id", "fact", "timestamp")}
                                                 for f in facts]})

    # -- a turn --

    def _start_turn(self, ev):
        for older in list(self.turns.values()):       # log what was heard of earlier turns before this one runs
            self._finish(older)                        # (submitted first: the single worker keeps the order)
        t_detected = time.perf_counter()               # same clock as run_turn's latency marks
        s = self.state.detector.s
        t_eos = live_agent_gpu.end_of_speech_time(ev, t_detected, s.preroll_ms, s.silence_ms)
        self.turn_seq += 1
        turn = Turn(self.turn_seq, ev, TurnCancel())
        self.turns[turn.n] = turn
        self.current = turn
        self.phase = THINKING
        self.send({"type": "thinking", "duration": round(ev.duration, 3), "capped": bool(ev.capped), "turn_id": turn.n})
        task = asyncio.create_task(self._turn(turn, t_eos))
        self.turn_task = task
        self.turn_tasks.add(task)
        task.add_done_callback(self.turn_tasks.discard)

    async def _turn(self, turn, t_end_of_speech=None):
        agent, user_id = self.state.agent, self.user_id
        on_audio = make_on_audio(self.loop, self.out, turn)
        kw = {"cancel": turn.cancel, "defer_finish": True} if self.defer else {}

        def run():
            r = agent.run_turn(user_id, (turn.ev.audio, SAMPLE_RATE), play=False, on_audio=on_audio,
                               t_end_of_speech=t_end_of_speech, **kw)
            turn.raw_result = r
            return r

        r = None
        fut = self.loop.run_in_executor(self.state.executor, run)
        turn.future = fut
        try:
            r = await asyncio.wait_for(asyncio.shield(fut), self.state.turn_timeout)
        except (asyncio.TimeoutError, TimeoutError) as e:
            if not fut.done():                         # our timeout, not a TimeoutError raised by run_turn
                self._on_timeout(turn)
                return
            traceback.print_exception(e)
            self.error("turn_failed", f"{type(e).__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.error("turn_failed", f"{type(e).__name__}: {e}")
        turn.done = True
        det = self.state.detector
        if r is None:                                  # failed: nothing to finish
            turn.finish_submitted = True
            self.turns.pop(turn.n, None)
            if self.current is turn and not self.gone and not (turn.dropped and self.phase == LISTENING):
                det.reset()
                self.phase = LISTENING
                self.send({"type": "listening"})
            return
        self.send(turn_result_message(r, turn.ev.capped))     # after every audio item (queued before run_turn returned)
        if self.gone:
            print(f"server: client left mid-turn; turn finished, status {status_label(r)}", file=sys.stderr)
            return                                     # run() finishes it (heard 0, "disconnect")
        if status_label(r) == "deleted" or r.get("status") == "refused":
            turn.finish_submitted = True               # nothing deferred: deleted / refused turns are never logged
            self.turns.pop(turn.n, None)
            if status_label(r) == "deleted":           # spoken "delete all my data" + "yes": the same counts
                self.send(data_deleted_message(r.get("report")))
            self.send({"type": "session_end", "reason": status_label(r)})
            self.close(CLOSE_NORMAL, "session ended")
            return
        if turn.dropped:                               # cut while it ran: the cut path finishes it
            if self.current is turn:
                if self.phase != LISTENING:            # barge-in off: the turn is over, listen again
                    det.reset()
                    self.phase = LISTENING
                    self.send({"type": "listening"})
                elif not det.in_turn:                  # Stop button (barge-in on): nobody is talking yet
                    self.send({"type": "listening"})
            return
        audio_coming = turn.queued > 0
        if not self.barge_in or not audio_coming:     # as before step 7: listen as soon as run_turn returns
            det.reset()
            self.phase = LISTENING
        self.send({"type": "listening"})
        if audio_coming:
            self._spawn(self._watch(turn))             # SPEAKING (barge-in on) until playback has ended
        else:
            self._finish(turn)

    def _on_first_audio(self, turn):
        """The first frame of a turn goes out (sender task): the agent is audible from now on."""
        if turn is None:
            return
        turn.first_sent = self.loop.time()
        self.audible = turn
        if self.current is turn and self.phase == THINKING:
            self.phase = SPEAKING
            if self.barge_in:
                det = self.state.detector
                det.reset()                            # nothing was fed while thinking
                det.set_profile("strict")

    async def _watch(self, turn):
        """After run_turn returned: wait until the reply has played (the browser's report, else the estimate), then
        end SPEAKING and finish the turn. A cut (barge-in / Stop) finishes it through its own path instead."""
        while not (turn.dropped or turn.finish_submitted):
            if turn.report is not None:
                break
            if turn.handled >= turn.queued:            # everything sent (or skipped)
                if turn.first_sent is None:
                    break
                wait = turn.first_sent + sum(turn.clip_seconds) + ESTIMATE_MARGIN_S - self.loop.time()
                if wait <= 0:
                    break
            else:
                wait = WATCH_POLL_S
            try:
                await asyncio.wait_for(turn.report_event.wait(), min(wait, WATCH_POLL_S * 4))
            except (asyncio.TimeoutError, TimeoutError):
                pass
        if turn.dropped or turn.finish_submitted:
            return
        self._audible_end(turn)
        self._finish(turn)

    def _audible_end(self, turn):
        if self.audible is turn:
            self.audible = None
        if self.barge_in and self.phase == SPEAKING and self.current is turn:
            det = self.state.detector
            turn.echo = det.take_stats()
            det.set_profile("normal")                  # no reset: someone may already be starting to talk
            self.phase = LISTENING
            print(f"server: turn {turn.n} played without barge-in: echo_peak_prob {turn.echo['peak_prob']}, "
                  f"rejected strict starts {turn.echo['rejected_candidates']}", file=sys.stderr)

    # -- cuts --

    def _cut(self, turn, reason):
        turn.dropped = True
        turn.interrupt_reason = turn.interrupt_reason or reason
        if self.audible is turn:
            self.audible = None

    def _barge_in(self, turn, ev):
        det = self.state.detector
        if not turn.cancel.cancel("barge_in") and turn.cancel.voice_protected:
            det.reset()                                # a crisis reply: voice cannot cut it (not reached: deaf)
            det.set_profile("strict")
            return
        self._cut(turn, "barge_in")
        det.set_profile("normal")                      # NO reset: this speech is the start of the next turn
        det.take_stats()
        self.phase = LISTENING
        t = round(ev.t, 3)
        self.send({"type": "interrupted", "turn_id": turn.n, "reason": "barge_in", "t": t})
        self.send({"type": "speech_start", "t": t})
        self._spawn(self._finish_after_report(turn))
        self._spawn(self._wait_worker(turn))

    def _on_stop(self):
        turn = self.audible
        if turn is None or turn.dropped:
            return                                     # nothing is playing
        turn.cancel.cancel("stop_button")              # a crisis reply accepts this one
        self._cut(turn, "stop_button")
        self.send({"type": "interrupted", "turn_id": turn.n, "reason": "stop_button", "t": self._stream_t()})
        if self.barge_in and self.phase == SPEAKING:
            det = self.state.detector
            det.reset()
            self.phase = LISTENING                     # (listening is sent when run_turn returns, or already was)
        self._spawn(self._finish_after_report(turn))
        self._spawn(self._wait_worker(turn))

    def _on_timeout(self, turn):
        first_cut = not turn.dropped
        turn.timed_out = True
        turn.cancel.cancel("timeout")
        self._cut(turn, "timeout")
        if first_cut:
            self.send({"type": "interrupted", "turn_id": turn.n, "reason": "timeout", "t": self._stream_t()})
        self.error("turn_timeout", f"the turn took longer than {self.state.turn_timeout:g} s and was cancelled; "
                                   "please say that again", retry=True)
        if first_cut and self.current is turn and not self.gone:
            self.state.detector.reset()
            self.phase = LISTENING
            self.send({"type": "listening"})
        self._spawn(self._after_timeout(turn))

    async def _after_timeout(self, turn):
        if await self._wait_worker(turn):
            turn.done = True
            self._finish(turn)

    async def _wait_worker(self, turn) -> bool:
        """Watchdog after a cancel: True once run_turn has returned; False (and agent_stuck) if it is still running
        stuck_grace_seconds later. Never starts another worker."""
        fut = turn.future
        if fut is None or fut.done():
            return True
        done, _ = await asyncio.wait({fut}, timeout=self.state.settings.stuck_grace_seconds)
        if done:
            return True
        self._stuck(turn)
        return False

    def _stuck(self, turn):
        if self.state.stuck:
            return
        self.state.stuck = True
        grace = self.state.settings.stuck_grace_seconds
        print(f"server: the worker is still running {grace:g} s after turn {turn.n} was cancelled; {STUCK_MESSAGE}",
              file=sys.stderr)
        self.error("agent_stuck", f"the agent did not stop within {grace:g} s after a cancel: restart the server",
                   retry=False)
        self.close(CLOSE_INTERNAL, "agent stuck: restart the server")

    async def _finish_after_report(self, turn):
        if not self.gone and turn.report is None:
            try:
                await asyncio.wait_for(turn.report_event.wait(), self.state.settings.playback_report_wait_ms / 1000)
            except (asyncio.TimeoutError, TimeoutError):
                pass
        self._finish(turn)

    def _on_playback(self, m):
        n, state = m.get("turn_id"), m.get("state")
        seq, secs = m.get("heard_seq"), m.get("heard_seconds")
        ok = (isinstance(n, int) and not isinstance(n, bool) and state in PLAYBACK_STATES
              and (seq is None or (isinstance(seq, int) and not isinstance(seq, bool) and seq >= -1))
              and (secs is None or (isinstance(secs, (int, float)) and not isinstance(secs, bool) and secs >= 0)))
        if not ok:
            self.error("bad_message", 'playback must be {"type":"playback","turn_id":N,"state":"done"|"interrupted"|'
                                      '"stopped","heard_seq":K or null,"heard_seconds":S or null}')
            return
        turn = self.turns.get(n)
        if turn is None or turn.finish_submitted or turn.report is not None:
            return                                     # already finished (e.g. estimated): too late, ignored
        turn.report = {"state": state, "heard_seq": seq, "heard_seconds": secs}
        if state == "stopped":                         # the browser stopped it itself
            turn.interrupt_reason = turn.interrupt_reason or "stop_button"
        turn.report_event.set()

    # -- finishing --

    def _finish(self, turn, disconnect=False):
        """Submit finish_turn for this turn (once): heard from the browser's report, else the estimate (flagged),
        heard 0 if nothing was sent, or heard 0 with reason "disconnect" when the browser left without reporting."""
        if turn.finish_submitted:
            return
        turn.finish_submitted = True
        rep, reason = turn.report, turn.interrupt_reason
        if rep is not None:
            heard = 0 if rep["heard_seq"] is None else int(rep["heard_seq"]) + 1
            seconds, estimated = rep["heard_seconds"], False
        elif disconnect:
            heard, seconds, estimated = 0, 0.0, False
            reason = reason or "disconnect"
        elif turn.first_sent is None:
            heard, seconds, estimated = 0, None, False
        else:
            heard, seconds = estimate_heard(turn.clip_seconds, turn.first_sent, self.loop.time())
            estimated = True
        job = partial(self._finish_job, turn, heard, reason, seconds, estimated)
        try:
            fut = self.loop.run_in_executor(self.state.executor, job)
        except RuntimeError:                           # the executor is shut down (server stopping)
            self.turns.pop(turn.n, None)
            return
        self.finish_futures.append(fut)
        self._spawn(self._send_final(turn, fut))

    def _finish_job(self, turn, heard, reason, seconds, estimated):
        """In the worker thread, behind the turn's own run_turn (so raw_result is there)."""
        r = turn.raw_result
        if not self.defer or r is None or r.get("status") not in ("ok", "crisis"):
            return None                                # nothing deferred (repeat / delete / cancelled / failed)
        echo = turn.echo or {}                         # measured only for an audible reply with no barge-in
        return self.state.agent.finish_turn(self.user_id, r.get("turn_id"), heard, interrupted=reason is not None,
                                            reason=reason, heard_seconds=seconds, estimated=estimated,
                                            echo_peak_prob=echo.get("peak_prob"),
                                            rejected_strict_starts=echo.get("rejected_candidates"))

    async def _send_final(self, turn, fut):
        try:
            rec = await fut
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            rec = None
        finally:
            self.turns.pop(turn.n, None)
        if not rec:
            return
        self.send({"type": "turn_final", "turn_id": turn.n, "interrupted": bool(rec.get("interrupted")),
                   "interrupt_reason": rec.get("interrupt_reason"), "reply": rec.get("reply"),
                   "sentences_heard": rec.get("sentences_heard"), "sentences_generated": rec.get("sentences_generated"),
                   "heard_seconds": rec.get("heard_seconds"), "heard_estimated": rec.get("heard_estimated"),
                   "echo_peak_prob": rec.get("echo_peak_prob"),
                   "rejected_strict_starts": rec.get("rejected_strict_starts")})


async def _refuse(ws, code, message, close_code, retry=False):
    """Accept only to say why, then close (closing before accept gives the browser a bare HTTP 403)."""
    await ws.accept()
    await ws.send_text(json.dumps({"type": "error", "code": code, "message": message, "retry": bool(retry)}))
    await ws.close(code=close_code, reason=message[:120])


async def serve_connection(state: ServerState, ws):
    """The /ws handler: origin check, connection slot, then one Session."""
    # Browsers do NOT block cross-site WebSocket connections to localhost: any web page open in the browser could
    # otherwise connect here and talk to the agent. Only no Origin (a non-browser client such as
    # gpu/ws_test_client.py) or this server's own localhost origin is accepted.
    origin = ws.headers.get("origin")
    if origin is not None and origin not in state.origins:
        await _refuse(ws, "origin_refused", f"origin {origin!r} is not allowed", CLOSE_POLICY)
        return
    if state.stuck:
        await _refuse(ws, "agent_stuck", STUCK_MESSAGE, CLOSE_INTERNAL)
        return
    if state.finishing:
        await _refuse(ws, "busy", BUSY_FINISHING, CLOSE_TRY_AGAIN, retry=True)
        return
    if state.active:
        await _refuse(ws, "busy", BUSY_ACTIVE, CLOSE_TRY_AGAIN)
        return
    state.active = True                                # no await since the checks: nothing can slip in between
    try:
        await ws.accept()
        await Session(state, ws).run()
    finally:
        state.active = False
        state.finishing = False


class NoStoreStaticFiles(StaticFiles):
    """StaticFiles that tells the browser not to cache (the page is edited while the server runs)."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_STORE)
        return response


def create_app(agent, detector, consent, cfg, mode="real", port=None) -> FastAPI:
    """The FastAPI app. agent: LiveAgent or StubAgent; detector: vad_turns.TurnDetector; consent: FileConsent or
    MemoryConsent. port: the port the server listens on (for the allowed origins); default from the config."""
    port = port if port is not None else resolve_bind(cfg, allow_remote=True)[1]
    state = ServerState(agent, detector, consent, cfg, mode, port)

    @asynccontextmanager
    async def lifespan(app):
        yield
        # a turn in progress finishes before the process exits; a stuck worker is not waited for (restart needed)
        state.executor.shutdown(wait=not state.stuck, cancel_futures=state.stuck)

    app = FastAPI(title="Emotion-aware voice agent (localhost)", lifespan=lifespan)
    app.state.server = state

    @app.get("/health")
    def health():
        h = {"status": "ok", "mode": state.mode, "busy": state.active or state.finishing or state.stuck,
             "finishing": state.finishing, "preset": (cfg or {}).get("preset")}
        if state.stuck:
            h.update(status="stuck", stuck=True, message=STUCK_MESSAGE)
        return h

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await serve_connection(state, ws)

    @app.get("/", include_in_schema=False)
    def index():
        """The browser page (step 5). It opens /ws on the same host, so its Origin passes the check above."""
        return FileResponse(WEB_DIR / "index.html", media_type="text/html", headers=NO_STORE)

    app.mount("/static", NoStoreStaticFiles(directory=WEB_DIR), name="static")
    return app


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------

def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Localhost WebSocket server for the live conversation (step 4).")
    ap.add_argument("--stub", action="store_true",
                    help="fake agent (canned reply, tones): loads no agent models, writes nothing; Silero VAD still runs")
    ap.add_argument("--preset", help="preset name (default: $AGENT_PRESET, else smoke_cpu)")
    ap.add_argument("--host", help=f"default: server.host in gpu_config.yaml ({DEFAULT_HOST})")
    ap.add_argument("--port", type=int, help=f"default: server.port in gpu_config.yaml ({DEFAULT_PORT})")
    ap.add_argument("--allow-remote", action="store_true",
                    help="allow a host other than 127.0.0.1 / localhost / ::1 (e.g. 0.0.0.0): off by default")
    ap.add_argument("--stub-tone-seconds", type=float, default=None,
                    help=f"--stub only: seconds of each reply tone (default {StubAgent.DEFAULT_TONE_SECONDS}); e.g. 2 "
                         "makes replies long enough to interrupt by ear")
    args = ap.parse_args(argv)
    if args.stub_tone_seconds is not None and (not args.stub or not 0 < args.stub_tone_seconds <= 30):
        ap.error("--stub-tone-seconds needs --stub and a value in (0, 30]")

    from device import load_config

    try:
        cfg = load_config(args.preset)
        host, port = resolve_bind(cfg, args.host, args.port, args.allow_remote)
        settings = SessionSettings.from_config(cfg)
    except ValueError as e:
        ap.error(str(e))
    try:
        detector = live_agent_gpu.build_vad_detector(args.preset)
    except (ValueError, ImportError, RuntimeError, OSError) as e:
        print(f"ERROR: VAD not available: {e}", file=sys.stderr)
        return 1
    if args.stub:
        consent = MemoryConsent()
        tone = args.stub_tone_seconds if args.stub_tone_seconds is not None else StubAgent.DEFAULT_TONE_SECONDS
        agent, mode = StubAgent(consent, tone_seconds=tone), "stub"
    else:
        try:
            cfg, agent = live_agent_gpu.build_live_agent(args.preset, play=False)
        except (ValueError, RuntimeError, OSError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        consent, mode = FileConsent(agent.consent_path), "real"
    app = create_app(agent, detector, consent, cfg, mode=mode, port=port)
    shown = f"[{host}]" if ":" in host else host
    print(f"server: {mode} mode, preset {cfg['preset']}, silence_ms {detector.s.silence_ms:.0f}, barge_in "
          f"{'on' if settings.barge_in else 'off'}, turn timeout {settings.turn_timeout(mode):g} s")
    print(f"server: ws://{shown}:{port}/ws   health: http://{shown}:{port}/health   Ctrl+C stops")
    print(f"server: open http://{shown}:{port}/?user=YOUR_NAME in a browser")
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
