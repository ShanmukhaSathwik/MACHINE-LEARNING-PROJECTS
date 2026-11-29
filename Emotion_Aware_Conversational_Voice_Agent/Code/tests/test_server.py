"""
test_server.py - step 4 of the web plan: gpu/server.py, the localhost WebSocket server.
  - consent: no "consent": true in the hello -> nothing processed, nothing stored; real mode records it with the
    existing safety.record_consent (on a tmp file here)
  - the message sequence of one turn: speech_start, thinking, speaking, audio header + binary frame pairs in order,
    turn_result, listening; nothing between a header and its frame
  - no barge-in: audio sent while the agent is busy never reaches the detector
  - one connection at a time; a disconnect mid-turn finishes the turn and keeps the slot ("finishing") until it ends
  - the on_audio callback only enqueues: a slow client never slows the turn
  - origin check; detector.reset() on accept; host / port from gpu_config.yaml, loopback by default
CPU only: StubAgent, a fake scorer (loud window = speech), FastAPI's TestClient. No GPU, no mic, no model download;
nothing is written outside tmp_path (the safety module's file functions fail the test if the stub path calls them).
One optional test streams a my_voice_v2 clip through the real Silero VAD (skipped if the clip or silero-vad is missing).
Step 5: the browser page at / and its files under /static (gpu/web/), and the page's JS unit tests
(tests/web/audio.test.mjs, run with node; skipped if node is not installed).
"""
import asyncio
import dataclasses
import importlib.util
import json
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

import live_agent_gpu
import server
from device import load_config
from server import (BUSY_ACTIVE, BUSY_FINISHING, CLOSE_NORMAL, CLOSE_POLICY, CLOSE_TRY_AGAIN, FileConsent,
                    MemoryConsent, ServerState, StubAgent, create_app, resolve_bind, serve_connection)
from vad_turns import SAMPLE_RATE as SR, TurnDetector, VadSettings

CODE_DIR = Path(__file__).resolve().parent.parent
CLIP = CODE_DIR / "data" / "my_voice_v2" / "01_happy.wav"
CFG = load_config("smoke_cpu")
# fast turns for the tests: a 320 ms pause ends a turn, 96 ms of speech starts one
SETTINGS = dataclasses.replace(VadSettings.from_config(CFG), silence_ms=320.0, min_speech_ms=96.0, preroll_ms=64.0)
ORIGIN_OK = ("http://127.0.0.1:8765", "http://localhost:8765")      # base.server.port in gpu_config.yaml


# ---------------------------------------------------------------- fakes and audio

class CountingProb:
    """Fake Silero: a window is speech if it is loud. Counts every window it scores."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return 1.0 if float(np.abs(x).max()) > 0.05 else 0.0


class GatedStub(StubAgent):
    """StubAgent whose run_turn waits for gate.set() before it starts speaking."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.gate, self.entered = threading.Event(), threading.Event()

    def run_turn(self, *a, **k):
        self.entered.set()
        assert self.gate.wait(15), "gate never opened"
        return super().run_turn(*a, **k)


def pcm(seconds, loud=False) -> bytes:
    n = int(round(seconds * SR))
    y = 0.5 * np.sin(2 * np.pi * 220 * np.arange(n) / SR) if loud else np.zeros(n)
    return (y * 32767).astype("<i2").tobytes()


BURST = pcm(0.3) + pcm(0.5, loud=True) + pcm(0.6)       # one turn: the 320 ms pause ends it inside the last 0.6 s
SYNC = b"\x00"                                           # odd byte count -> bad_audio: every earlier frame was handled


def frames(data, ms=20):
    step = SR * ms // 1000 * 2
    return [data[i:i + step] for i in range(0, len(data), step)]


def send_audio(ws, data):
    for f in frames(data):
        ws.send_bytes(f)


def recv(ws, timeout=10.0) -> dict:
    """The next server message as a dict: JSON as is, {"type": "<bytes>", "data"}, or {"type": "<close>", "code"}.
    Times out (TestClient's own receive waits forever, so a missing message would hang the suite)."""
    async def get():
        with anyio.fail_after(timeout):
            return await ws._send_rx.receive()      # starlette 1.10.0 TestClient internals (pinned)

    m = ws.portal.call(get)
    if m["type"] == "websocket.close":
        return {"type": "<close>", "code": m.get("code"), "reason": m.get("reason")}
    if m.get("bytes") is not None:
        return {"type": "<bytes>", "data": m["bytes"]}
    return json.loads(m["text"])


def until(ws, *kinds, timeout=10.0) -> list:
    """Messages up to and including the first one whose type is in kinds."""
    got = []
    while True:
        got.append(recv(ws, timeout))
        if got[-1]["type"] in kinds:
            return got


def types(msgs) -> list:
    return [m["type"] for m in msgs]


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def no_files(*a, **k):
    pytest.fail("the consent file was touched")


def make_world(tmp_path, consent=None, agent=None, prob=None):
    consent = consent if consent is not None else MemoryConsent()
    agent = agent or StubAgent(consent, sentence_delay=0.02, tone_seconds=0.1)
    prob = prob or CountingProb()
    det = TurnDetector(SETTINGS, prob)
    app = create_app(agent, det, consent, CFG, mode="stub")
    return SimpleNamespace(app=app, agent=agent, consent=consent, prob=prob, det=det, state=app.state.server,
                           tmp=tmp_path)


@contextmanager
def running(w):
    with TestClient(w.app) as client:
        w.client = client
        try:
            yield w
        finally:
            gate = getattr(w.agent, "gate", None)
            if gate is not None:
                gate.set()
            wait_for(lambda: not w.state.active and not w.state.finishing)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                        # anything written by accident would land here
    monkeypatch.setattr(live_agent_gpu.safety_module, "record_consent", no_files)
    monkeypatch.setattr(live_agent_gpu.safety_module, "consent_given", no_files)
    with running(make_world(tmp_path)) as w:
        yield w


@pytest.fixture
def gated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_agent_gpu.safety_module, "record_consent", no_files)
    consent = MemoryConsent()
    with running(make_world(tmp_path, consent, GatedStub(consent, sentence_delay=0.02, tone_seconds=0.1))) as w:
        yield w


@contextmanager
def connect(w, origin=None, settle=True):
    """A WebSocket session that leaves like a browser closing the tab (a disconnect message), then (settle) waits until
    the server has released the slot. Leaving the TestClient context alone would cancel the app task, which uvicorn
    never does. settle=False for a connection refused as busy (the slot belongs to another connection)."""
    headers = {"origin": origin} if origin else {}
    with w.client.websocket_connect("/ws", headers=headers) as ws:
        try:
            yield ws
        finally:
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
            if settle:
                wait_for(lambda: not w.state.active and not w.state.finishing)


def start(w, user="alice", origin=None):
    """Connect, say hello with consent, read ready + listening. Returns (context manager, ws)."""
    cm = connect(w, origin)
    ws = cm.__enter__()
    ws.send_json({"type": "hello", "user_id": user, "consent": True})
    got = until(ws, "listening")
    assert types(got) == ["ready", "listening"], got
    return cm, ws


def leave(w, cm):
    cm.__exit__(None, None, None)
    wait_for(lambda: not w.state.active and not w.state.finishing)


def pitch(pcm_bytes, sr):
    y = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    spec = np.abs(np.fft.rfft(y))
    return np.fft.rfftfreq(y.size, 1 / sr)[int(np.argmax(spec))]


# ---------------------------------------------------------------- consent

@pytest.mark.parametrize("consent", [False, None, "yes", 1])
def test_hello_without_consent_processes_nothing_and_stores_nothing(world, consent):
    hello = {"type": "hello", "user_id": "alice"}
    if consent is not None:
        hello["consent"] = consent
    with connect(world) as ws:
        ws.send_json(hello)
        send_audio(ws, BURST)                          # sent anyway: must never be read
        got = until(ws, "<close>")
    assert types(got) == ["error", "<close>"]
    assert got[0]["code"] == "consent_required" and got[1]["code"] == CLOSE_POLICY
    assert world.prob.calls == 0 and world.agent.turns == 0 and world.agent.completed == []
    assert world.consent.users == set()
    assert list(world.tmp.iterdir()) == []


@pytest.mark.parametrize("first", [b"\x00\x00" * 320, {"type": "end_of_audio"}, {"type": "hello", "user_id": "../x",
                                                                                  "consent": True}])
def test_anything_but_a_valid_hello_first_is_refused(world, first):
    with connect(world) as ws:
        ws.send_bytes(first) if isinstance(first, bytes) else ws.send_json(first)
        got = until(ws, "<close>")
    assert got[0]["type"] == "error" and got[0]["code"] in ("hello_required", "bad_hello")
    assert got[1]["code"] == CLOSE_POLICY
    assert world.prob.calls == 0 and world.agent.turns == 0 and world.consent.users == set()


def test_real_mode_records_consent_with_the_existing_safety_functions_once(tmp_path):
    path = tmp_path / "consent.json"
    consent = FileConsent(path)
    w = make_world(tmp_path, consent=consent)
    with running(w):
        cm, ws = start(w)
        leave(w, cm)
        first = json.loads(path.read_text(encoding="utf-8"))
        assert set(first) == {"alice"}
        time.sleep(1.1)                                # a rewrite would change the timestamp (seconds)
        cm, ws = start(w)
        send_audio(ws, BURST)
        assert until(ws, "turn_result")[-1]["status"] == "ok"   # run_turn's consent check sees the same file
        leave(w, cm)
    assert json.loads(path.read_text(encoding="utf-8")) == first          # already on record: not rewritten


def test_a_refused_turn_ends_the_session(world):
    cm, ws = start(world)
    world.consent.users.clear()                        # e.g. consent withdrawn elsewhere: run_turn refuses
    send_audio(ws, BURST)
    got = until(ws, "<close>")
    assert types(got)[-3:] == ["turn_result", "session_end", "<close>"]
    assert got[-3]["status"] == "refused" and got[-2]["reason"] == "refused" and got[-1]["code"] == CLOSE_NORMAL
    leave(world, cm)


# ---------------------------------------------------------------- one turn

def test_streamed_clip_gives_the_full_message_sequence_in_order(world):
    cm, ws = start(world)
    send_audio(ws, BURST)
    got = until(ws, "listening")
    assert types(got) == ["speech_start", "thinking", "speaking", "audio", "<bytes>", "audio", "<bytes>",
                          "audio", "<bytes>", "turn_result", "listening"]
    headers, blobs = got[3:9:2], got[4:9:2]
    assert [h["seq"] for h in headers] == [0, 1, 2]
    assert [h["text"] for h in headers] == list(StubAgent.SENTENCES)
    for h, b in zip(headers, blobs):
        assert h["sample_rate"] == 24000 and h["format"] == "pcm_s16le"
        assert h["byte_length"] == len(b["data"]) == int(0.1 * 24000) * 2
    assert [round(pitch(b["data"], 24000)) for b in blobs] == [440, 550, 660]      # a different tone per sentence
    assert got[0]["t"] == pytest.approx(0.3 + 0.096, abs=0.05)
    assert got[1]["capped"] is False and 0.5 < got[1]["duration"] < 0.8
    r = got[-2]
    assert r["status"] == r["status_label"] == "ok" and r["delete_step"] is None and r["turn_id"] == 1
    assert r["transcript"].startswith("(stub) heard") and r["reply"] == " ".join(StubAgent.SENTENCES)
    assert r["strategy"] == "NEUTRAL" and r["audio_chunks"] == 3 and r["capped"] is False
    assert set(r) == {"type", *server.TURN_RESULT_KEYS, "status_label", "capped"}
    assert world.consent.users == {"alice"} and world.agent.completed[0]["user_id"] == "alice"
    assert list(world.tmp.iterdir()) == []
    # and again: back to listening, a second turn works the same way
    send_audio(ws, BURST)
    assert types(until(ws, "listening"))[-2:] == ["turn_result", "listening"]
    leave(world, cm)


def test_end_of_audio_ends_a_turn_in_progress(world):
    cm, ws = start(world)
    send_audio(ws, pcm(0.3) + pcm(0.5, loud=True))   # no trailing pause
    assert types(until(ws, "speech_start")) == ["speech_start"]
    ws.send_json({"type": "end_of_audio"})
    assert types(until(ws, "listening"))[0] == "thinking"
    leave(world, cm)


def test_the_stub_returns_exactly_the_result_fields():
    consent = MemoryConsent()
    consent.record("alice")
    got = []
    r = StubAgent(consent, sentence_delay=0, tone_seconds=0.01).run_turn(
        "alice", (np.zeros(SR, np.float32), SR), play=False, on_audio=lambda a, sr, t: got.append((sr, t)))
    assert set(r) == set(live_agent_gpu.RESULT_FIELDS) and r["status"] in live_agent_gpu.STATUSES
    assert got == [(24000, s) for s in StubAgent.SENTENCES] and r["audio_produced"] is True
    refused = StubAgent(MemoryConsent()).run_turn("bob", (np.zeros(SR, np.float32), SR))
    assert set(refused) == set(live_agent_gpu.RESULT_FIELDS) and refused["status"] == "refused"


def test_a_failing_turn_is_reported_and_the_server_keeps_listening(world, monkeypatch, capsys):
    monkeypatch.setattr(world.agent, "run_turn", lambda *a, **k: 1 / 0)
    cm, ws = start(world)
    send_audio(ws, BURST)
    got = until(ws, "listening")
    assert types(got) == ["speech_start", "thinking", "error", "listening"] and got[2]["code"] == "turn_failed"
    assert "ZeroDivisionError" in capsys.readouterr().err
    leave(world, cm)


# ---------------------------------------------------------------- no barge-in

def test_audio_sent_while_the_agent_is_busy_is_ignored(gated):
    w = gated
    cm, ws = start(w)
    send_audio(ws, BURST)
    until(ws, "thinking")
    ws.send_bytes(SYNC)
    assert types(until(ws, "error")) == ["error"]       # the rest of BURST was handled (ignored)
    assert w.agent.entered.wait(5)
    calls = w.prob.calls
    send_audio(ws, BURST + BURST)                      # loud speech while the agent thinks
    ws.send_bytes(SYNC)
    assert types(until(ws, "error")) == ["error"]       # no speech_start, no second thinking
    assert w.prob.calls == calls                       # never reached the detector
    w.agent.gate.set()
    got = until(ws, "listening")
    assert "speech_start" not in types(got) and types(got)[-2:] == ["turn_result", "listening"]
    assert len(w.agent.completed) == 1
    send_audio(ws, BURST)                              # listening again: a new turn starts
    assert types(until(ws, "listening"))[:2] == ["speech_start", "thinking"]
    leave(w, cm)


# ---------------------------------------------------------------- one connection at a time, disconnects

def test_a_second_simultaneous_connection_is_refused(world):
    cm, ws = start(world)
    with connect(world, settle=False) as ws2:
        got = until(ws2, "<close>")
    assert got[0] == {"type": "error", "code": "busy", "message": BUSY_ACTIVE, "retry": False}
    assert got[1]["code"] == CLOSE_TRY_AGAIN
    send_audio(ws, BURST)                              # the first one is unaffected
    assert until(ws, "listening")[-2]["status"] == "ok"
    leave(world, cm)


def test_a_disconnect_mid_turn_finishes_the_turn_and_keeps_the_slot_until_then(gated, capsys):
    w = gated
    cm, ws = start(w)
    send_audio(ws, BURST)
    until(ws, "thinking")
    assert w.agent.entered.wait(5)
    ws.close()                                         # the browser goes away mid-turn
    wait_for(lambda: w.state.finishing)
    with connect(w, settle=False) as ws2:              # refused, not queued
        got = until(ws2, "<close>")
    assert got[0] == {"type": "error", "code": "busy", "message": BUSY_FINISHING, "retry": True}
    assert got[1]["code"] == CLOSE_TRY_AGAIN
    h = w.client.get("/health").json()
    assert h["status"] == "ok" and h["busy"] is True and h["finishing"] is True
    w.agent.gate.set()                                 # the turn goes on to the end
    wait_for(lambda: len(w.agent.completed) == 1 and not w.state.active)
    assert w.agent.completed[0]["status"] == "ok" and w.agent.completed[0]["audio_chunks"] == 3
    assert "client left mid-turn; turn finished, status ok" in capsys.readouterr().err
    assert w.client.get("/health").json() == {"status": "ok", "mode": "stub", "busy": False, "finishing": False,
                                              "preset": "smoke_cpu"}
    cm.__exit__(None, None, None)
    cm2, ws3 = start(w)                                # the server takes new connections again
    leave(w, cm2)


def test_a_new_connection_starts_with_a_clean_detector(world):
    cm, ws = start(world)
    send_audio(ws, pcm(0.3) + pcm(0.5, loud=True))   # speech in progress ...
    until(ws, "speech_start")
    assert world.det.in_turn
    leave(world, cm)                                   # ... when the connection drops
    cm, ws = start(world, user="bob")
    assert not world.det.in_turn
    send_audio(ws, pcm(0.6))                           # silence: would end the old turn if it were still there
    ws.send_bytes(SYNC)
    assert types(until(ws, "error")) == ["error"]       # no thinking: nothing left over
    assert world.agent.turns == 0
    send_audio(ws, BURST)
    got = until(ws, "listening")
    assert got[-2]["turn_id"] == 1 and got[1]["duration"] < 0.8   # only this connection's speech
    leave(world, cm)


# ---------------------------------------------------------------- a slow client

class SlowWS:
    """A connection whose every send takes 0.15 s."""

    headers = {}

    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []

    async def accept(self):
        pass

    async def receive(self):
        return await self.incoming.get()

    async def send_text(self, text):
        await asyncio.sleep(0.15)
        self.sent.append((time.perf_counter(), "text", json.loads(text)))

    async def send_bytes(self, data):
        await asyncio.sleep(0.15)
        self.sent.append((time.perf_counter(), "bytes", data))

    async def close(self, code=1000, reason=""):
        self.sent.append((time.perf_counter(), "close", code))


def test_a_slow_client_never_slows_the_turn_the_callback_only_enqueues(tmp_path):
    consent = MemoryConsent()
    finished = []

    class TimedStub(StubAgent):
        def run_turn(self, *a, **k):
            r = super().run_turn(*a, **k)
            finished.append(time.perf_counter())
            return r

    agent = TimedStub(consent, sentence_delay=0.01, tone_seconds=0.1)
    state = ServerState(agent, TurnDetector(SETTINGS, CountingProb()), consent, CFG, "stub", 8765)
    ws = SlowWS()

    async def main():
        task = asyncio.create_task(serve_connection(state, ws))
        await ws.incoming.put({"type": "websocket.receive",
                               "text": json.dumps({"type": "hello", "user_id": "alice", "consent": True})})
        for f in frames(BURST):
            await ws.incoming.put({"type": "websocket.receive", "bytes": f})
        for _ in range(400):                           # until the last audio frame has been sent
            if sum(kind == "bytes" for _, kind, _ in ws.sent) == 3:
                break
            await asyncio.sleep(0.05)
        await ws.incoming.put({"type": "websocket.disconnect"})
        await asyncio.wait_for(task, 10)

    try:
        asyncio.run(main())
    finally:
        state.executor.shutdown(wait=True)
    frame_times = [t for t, kind, _ in ws.sent if kind == "bytes"]
    assert len(frame_times) == 3 and len(finished) == 1
    assert max(agent.callback_seconds) < 0.05            # enqueue only: never waits on a send
    assert finished[0] < frame_times[-1] - 0.5           # the turn was done long before the client caught up
    sent_types = [m["type"] if kind == "text" else "<bytes>" for _, kind, m in ws.sent]
    assert sent_types[:2] == ["ready", "listening"] and "turn_result" in sent_types
    assert not state.active


# ---------------------------------------------------------------- origin check

@pytest.mark.parametrize("origin", [None, *ORIGIN_OK])
def test_allowed_origins_and_no_origin_are_accepted(world, origin):
    cm, ws = start(world, origin=origin)
    leave(world, cm)


@pytest.mark.parametrize("origin", ["http://evil.example", "http://localhost:9999", "https://localhost:8765",
                                    "http://127.0.0.1:8765.evil.example", "null"])
def test_a_foreign_origin_is_refused_before_the_hello_is_read(world, origin):
    with connect(world, origin=origin) as ws:
        ws.send_json({"type": "hello", "user_id": "alice", "consent": True})
        send_audio(ws, BURST)
        got = until(ws, "<close>")
    assert types(got) == ["error", "<close>"]
    assert got[0]["code"] == "origin_refused" and got[1]["code"] == CLOSE_POLICY
    assert world.consent.users == set() and world.prob.calls == 0 and world.agent.turns == 0
    assert not world.state.active


# ---------------------------------------------------------------- config and binding

def test_host_and_port_come_from_the_config_file_and_default_to_loopback():
    raw = yaml.safe_load((CODE_DIR / "gpu" / "gpu_config.yaml").read_text(encoding="utf-8"))["base"]["server"]
    assert raw == {"host": "127.0.0.1", "port": 8765}
    for preset in ("smoke_cpu", "gpu_12gb", "gpu_16gb", "gpu_24gb"):
        assert resolve_bind(load_config(preset)) == ("127.0.0.1", 8765)
    assert resolve_bind({}) == ("127.0.0.1", 8765)                       # no server: block at all
    assert resolve_bind(CFG, port=9000) == ("127.0.0.1", 9000)
    assert resolve_bind(CFG, host="localhost") == ("localhost", 8765)
    assert server.allowed_origins(8765) == frozenset(ORIGIN_OK)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "::"])
def test_a_non_loopback_host_needs_allow_remote(host):
    with pytest.raises(ValueError, match="--allow-remote"):
        resolve_bind(CFG, host=host)
    with pytest.raises(ValueError, match="--allow-remote"):
        resolve_bind({"server": {"host": host, "port": 8765}})              # also when the config file says so
    assert resolve_bind(CFG, host=host, allow_remote=True) == (host, 8765)


def test_the_command_line_refuses_0000_before_loading_anything(monkeypatch, capsys):
    monkeypatch.setattr(live_agent_gpu, "build_vad_detector", lambda *a, **k: pytest.fail("VAD loaded"))
    monkeypatch.setattr(live_agent_gpu, "build_live_agent", lambda *a, **k: pytest.fail("models loaded"))
    with pytest.raises(SystemExit):
        server._main(["--stub", "--host", "0.0.0.0"])
    assert "--allow-remote" in capsys.readouterr().err


def test_real_mode_builds_the_agent_like_the_vad_command_line(monkeypatch):
    calls = []
    det = TurnDetector(SETTINGS, CountingProb())
    monkeypatch.setattr(live_agent_gpu, "build_vad_detector", lambda preset: calls.append(("vad", preset)) or det)
    agent = SimpleNamespace(consent_path=Path("x.json"))
    monkeypatch.setattr(live_agent_gpu, "build_live_agent",
                        lambda preset, play: calls.append(("agent", preset, play)) or (CFG, agent))
    ran = {}
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, host, port, **k: ran.update(app=app, host=host, port=port))
    assert server._main(["--preset", "smoke_cpu"]) == 0
    assert calls == [("vad", "smoke_cpu"), ("agent", "smoke_cpu", False)]     # play=False: the browser plays
    st = ran["app"].state.server
    assert (ran["host"], ran["port"]) == ("127.0.0.1", 8765) and st.mode == "real" and st.agent is agent
    assert isinstance(st.consent, FileConsent) and st.consent.path == Path("x.json") and st.detector is det
    st.executor.shutdown()


# ---------------------------------------------------------------- optional: a real clip through the real Silero VAD

needs_silero = pytest.mark.skipif(importlib.util.find_spec("silero_vad") is None,
                                  reason="silero-vad not installed (pin in gpu/requirements_gpu.txt)")


@needs_silero
@pytest.mark.skipif(not CLIP.is_file(), reason=f"{CLIP.relative_to(CODE_DIR)} not found (personal recordings)")
def test_a_real_clip_through_silero_gives_one_turn(tmp_path, monkeypatch):
    import librosa
    import vad_turns

    monkeypatch.chdir(tmp_path)
    y, _ = librosa.load(str(CLIP), sr=SR, mono=True)
    clip = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    consent = MemoryConsent()
    agent = StubAgent(consent, sentence_delay=0.01, tone_seconds=0.05)
    det = TurnDetector(VadSettings.from_config(CFG), vad_turns.load_silero())       # the config's 3000 ms
    w = SimpleNamespace(app=create_app(agent, det, consent, CFG, mode="stub"), agent=agent)
    w.state = w.app.state.server
    with running(w):
        cm, ws = start(w)
        send_audio(ws, clip + pcm(3.5))
        got = until(ws, "listening", timeout=60)
        assert types(got)[:3] == ["speech_start", "thinking", "speaking"] and got[-2]["status"] == "ok"
        leave(w, cm)
    assert len(agent.completed) == 1


# ---------------------------------------------------------------- step 5: the browser page

WEB_DIR = CODE_DIR / "gpu" / "web"
WEB_FILES = {"app.js": "text/javascript", "audio.js": "text/javascript", "protocol.js": "text/javascript",
             "mic-worklet.js": "text/javascript", "styles.css": "text/css"}
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed (optional: the page's JS unit tests)")


def test_the_page_is_served_at_the_root(world):
    r = world.client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert r.headers["cache-control"] == "no-store"
    for text in ("Before we talk", "I understand and agree to start a conversation", "Start talking", "No thanks",
                 "Why did it answer this way?", "Memories used"):
        assert text in r.text


@pytest.mark.parametrize("name", sorted(WEB_FILES))
def test_static_files_are_served_with_the_right_type(world, name):
    r = world.client.get(f"/static/{name}")
    assert r.status_code == 200 and r.headers["content-type"].startswith(WEB_FILES[name])
    assert r.headers["cache-control"] == "no-store"
    assert r.content == (WEB_DIR / name).read_bytes()


@pytest.mark.parametrize("path", ["/static/missing.js", "/static/../server.py", "/static/..%2Fserver.py",
                                  "/static/%2e%2e/server.py", "/server.py", "/static/"])
def test_missing_files_and_paths_outside_the_web_folder_are_not_served(world, path):
    r = world.client.get(path)
    assert r.status_code == 404
    assert "import" not in r.text                     # never the server's source


def test_the_page_loads_scripts_from_static_only_and_no_cdn():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script\b[^>]*>", html)
    assert scripts and all(re.search(r'\bsrc="/static/[\w.-]+\.js"', s) for s in scripts)   # no inline, no CDN
    external = [h for h in re.findall(r'\bhref="([^"]+)"', html) if not h.startswith("/")]
    assert external and all(h.startswith(("https://fonts.googleapis.com", "https://fonts.gstatic.com")) for h in external)
    for js in WEB_DIR.glob("*.js"):
        imports = re.findall(r'\bfrom\s+"([^"]+)"', js.read_text(encoding="utf-8"))
        assert all(i.startswith("./") for i in imports), (js.name, imports)                    # local modules only


def test_the_microphone_is_only_requested_by_the_start_button():
    app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    audio_js = (WEB_DIR / "audio.js").read_text(encoding="utf-8")
    assert "getUserMedia" not in app_js and "getUserMedia" not in (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert audio_js.count("getUserMedia(") == 1                   # one call: MicCapture.start
    assert app_js.count("mic.start()") == 1 and app_js.count("new MicCapture(") == 1
    start_body = app_js.split("async function start()", 1)[1].split("\n}\n", 1)[0]
    assert "new MicCapture(" in start_body and "s.mic.start()" in start_body               # only inside start()
    assert '$("start").addEventListener("click", start)' in app_js
    for flag in ("echoCancellation: true", "noiseSuppression: true", "autoGainControl: true"):
        assert flag in audio_js


def test_with_the_page_mounted_binding_and_the_origin_check_are_unchanged(world):
    assert resolve_bind(CFG) == ("127.0.0.1", 8765)
    with pytest.raises(ValueError, match="--allow-remote"):
        resolve_bind(CFG, host="0.0.0.0")
    assert world.client.get("/").status_code == 200
    cm, ws = start(world, origin="http://127.0.0.1:8765")        # the page's own origin
    leave(world, cm)
    with connect(world, origin="http://evil.example") as ws:
        got = until(ws, "<close>")
    assert got[0]["code"] == "origin_refused" and got[1]["code"] == CLOSE_POLICY


@needs_node
def test_every_page_script_parses():
    for js in sorted(WEB_DIR.glob("*.js")):
        out = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, f"{js.name}: {out.stderr}"


@needs_node
def test_the_page_js_unit_tests_pass():
    out = subprocess.run([NODE, "--test", str(CODE_DIR / "tests" / "web" / "audio.test.mjs")], cwd=CODE_DIR,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]
    assert re.search(r"# pass \d+|ℹ pass \d+|pass \d+", out.stdout) and "fail 0" in out.stdout


# ---------------------------------------------------------------- step 6: latency

def test_the_server_passes_the_end_of_speech_to_run_turn(world):
    cm, ws = start(world)
    send_audio(ws, BURST)
    until(ws, "listening")
    t_now = time.perf_counter()
    t_eos = world.agent.last_t_end_of_speech
    assert isinstance(t_eos, float)
    assert t_now - t_eos >= SETTINGS.silence_ms / 1000            # at least the pause the VAD waited for
    leave(world, cm)


def test_turn_result_never_carries_latency_even_when_run_turn_returns_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    consent = MemoryConsent()

    class LatencyStub(StubAgent):
        def run_turn(self, *a, **k):
            r = super().run_turn(*a, **k)
            r["latency"] = {"t_first_audio": 1.23, "reference": "end_of_speech"}
            r["timings"] = {"total": 1.0}
            return r

    w = make_world(tmp_path, consent=consent, agent=LatencyStub(consent, sentence_delay=0.01, tone_seconds=0.05))
    with running(w):
        cm, ws = start(w)
        send_audio(ws, BURST)
        r = until(ws, "turn_result")[-1]
        assert "latency" not in r and "timings" not in r
        assert set(r) == {"type", *server.TURN_RESULT_KEYS, "status_label", "capped"}
        until(ws, "listening")
        leave(w, cm)
    assert "latency" not in server.TURN_RESULT_KEYS
