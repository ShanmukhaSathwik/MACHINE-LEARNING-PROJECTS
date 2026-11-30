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
    raw = {k: raw[k] for k in ("host", "port")}           # step 7's session keys: their own test below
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


# ---------------------------------------------------------------- step 7: barge-in, Stop, turn timeout, watchdog

import copy  # noqa: E402

from server import SessionSettings  # noqa: E402
from vad_turns import BargeInSettings  # noqa: E402

STRICT = BargeInSettings(threshold=0.8, min_speech_ms=96.0, max_gap_ms=200.0)   # fast for the tests
SPEECH = pcm(0.3, loud=True)                                                     # 300 ms of "speech"


def barge_world(tmp_path, agent=None, barge_in=True, timeout=None, grace=None, report_wait_ms=None, strict=True):
    consent = MemoryConsent()
    agent = agent or StubAgent(consent, sentence_delay=0.4, tone_seconds=1.0)
    agent.consent = consent
    prob = CountingProb()
    det = TurnDetector(SETTINGS, prob, barge_in=STRICT if strict else None)
    cfg = copy.deepcopy(CFG)
    cfg["server"]["barge_in"] = barge_in
    if grace is not None:
        cfg["server"]["stuck_grace_seconds"] = grace
    if report_wait_ms is not None:
        cfg["server"]["playback_report_wait_ms"] = report_wait_ms
    app = create_app(agent, det, consent, cfg, mode="stub")
    state = app.state.server
    if timeout is not None:
        state.turn_timeout = timeout
    return SimpleNamespace(app=app, agent=agent, consent=consent, prob=prob, det=det, state=state, tmp=tmp_path)


@pytest.fixture
def quiet(tmp_path, monkeypatch):
    """No file is touched: the safety module's file functions fail the test if called."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_agent_gpu.safety_module, "record_consent", no_files)
    monkeypatch.setattr(live_agent_gpu.safety_module, "consent_given", no_files)
    return tmp_path


def start_ready(w, user="alice", **hello):
    cm = connect(w)
    ws = cm.__enter__()
    ws.send_json({"type": "hello", "user_id": user, "consent": True, **hello})
    got = until(ws, "listening")
    assert types(got) == ["ready", "listening"], got
    return cm, ws, got[0]


def audio_of(msgs, n):
    return [m for m in msgs if m["type"] == "audio" and m.get("turn_id") == n]


def finals(msgs, n=None):
    return [m for m in msgs if m["type"] == "turn_final" and (n is None or m["turn_id"] == n)]


def alive_threads():
    return {t for t in threading.enumerate() if t.is_alive()}


class GateStub(StubAgent):
    """run_turn waits for gate.set() first, and IGNORES the cancel (like a worker stuck inside one model call)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.gate, self.entered = threading.Event(), threading.Event()

    def run_turn(self, *a, cancel=None, **k):
        self.entered.set()
        assert self.gate.wait(30), "gate never opened"
        return super().run_turn(*a, **k)                    # no cancel: it makes its audio regardless


class CrisisStub(StubAgent):
    """A crisis reply: protected from voice, like LiveAgent's crisis path."""

    def run_turn(self, *a, cancel=None, **k):
        if cancel is not None:
            cancel.protect_from_voice()
        return super().run_turn(*a, cancel=cancel, **k)


def test_session_settings_come_from_the_config_file():
    raw = yaml.safe_load((CODE_DIR / "gpu" / "gpu_config.yaml").read_text(encoding="utf-8"))["base"]["server"]
    assert {k: raw[k] for k in server.SESSION_KEYS} == {
        "barge_in": True, "turn_timeout_seconds": 90, "stub_turn_timeout_seconds": 20, "stuck_grace_seconds": 30,
        "playback_report_wait_ms": 500}
    for preset, timeout in (("smoke_cpu", 300.0), ("gpu_12gb", 90.0), ("gpu_16gb", 90.0), ("gpu_24gb", 90.0)):
        s = SessionSettings.from_config(load_config(preset))
        assert s.turn_timeout("real") == timeout and s.turn_timeout("stub") == 20.0 and s.barge_in is True
    cfg = copy.deepcopy(CFG)
    del cfg["server"]["stuck_grace_seconds"]
    with pytest.raises(ValueError, match="missing"):
        SessionSettings.from_config(cfg)
    cfg = copy.deepcopy(CFG)
    cfg["server"]["barge_in"] = "yes"
    with pytest.raises(ValueError, match="true or false"):
        SessionSettings.from_config(cfg)
    cfg = copy.deepcopy(CFG)
    cfg["server"]["turn_timeout_seconds"] = 0
    with pytest.raises(ValueError, match="> 0"):
        SessionSettings.from_config(cfg)


def test_ready_says_whether_barge_in_is_on_and_why_not(quiet):
    for kwargs, hello, on, why in (({}, {}, True, None),
                                   ({}, {"echo_cancellation": True}, True, None),
                                   ({}, {"echo_cancellation": False}, False, "echo cancellation"),
                                   ({"barge_in": False}, {}, False, "server.barge_in"),
                                   ({"strict": False}, {}, False, "strict profile")):
        w = barge_world(quiet, **kwargs)
        with running(w):
            cm, ws, ready = start_ready(w, **hello)
            assert ready["barge_in"] is on and ready["turn_timeout_seconds"] == 20.0
            assert (ready["barge_in_note"] is None) if on else (why in ready["barge_in_note"])
            leave(w, cm)


def test_speech_while_the_agent_speaks_interrupts_it_and_starts_the_next_turn(quiet):
    w = barge_world(quiet)
    before = alive_threads()
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        got = until(ws, "<bytes>")
        assert types(got) == ["speech_start", "thinking", "speaking", "audio", "<bytes>"]
        assert got[1]["turn_id"] == 1 and got[3]["turn_id"] == 1 and got[3]["seq"] == 0
        send_audio(ws, SPEECH)                                     # the user talks over sentence 1
        cut = until(ws, "speech_start")
        assert types(cut) == ["interrupted", "speech_start"]       # interrupted first, then speech_start
        assert cut[0]["turn_id"] == 1 and cut[0]["reason"] == "barge_in" and cut[0]["t"] == cut[1]["t"]
        ws.send_json({"type": "playback", "turn_id": 1, "state": "interrupted", "heard_seq": 0,
                      "heard_seconds": 0.4})
        send_audio(ws, pcm(0.6))                                   # a pause ends the new turn
        rest = until(ws, "listening", timeout=15)
        assert audio_of(rest, 1) == []                             # nothing more of turn 1 after interrupted
        assert [m["seq"] for m in audio_of(rest, 2)] == [0, 1, 2]  # the next turn starts at seq 0 and finishes
        thinking = [m for m in rest if m["type"] == "thinking"]
        assert [m["turn_id"] for m in thinking] == [2]
        assert 0.3 <= thinking[0]["duration"] < 1.0                # its first words (and pre-roll) were kept
        results = [m for m in rest if m["type"] == "turn_result"]
        assert [r["reply"] for r in results] == [StubAgent.SENTENCES[0], " ".join(StubAgent.SENTENCES)]
        final = finals(rest, 1)
        assert len(final) == 1 and final[0]["interrupted"] is True and final[0]["interrupt_reason"] == "barge_in"
        assert (final[0]["reply"], final[0]["sentences_heard"], final[0]["sentences_generated"],
                final[0]["heard_seconds"], final[0]["heard_estimated"]) == (StubAgent.SENTENCES[0], 1, 1, 0.4, False)
        assert w.agent.finished[0]["reply"] == StubAgent.SENTENCES[0]
        leave(w, cm)
    wait_for(lambda: alive_threads() <= before)                    # no thread left behind


def test_without_a_playback_report_the_heard_count_is_estimated_and_flagged(quiet):
    w = barge_world(quiet, report_wait_ms=100)
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        until(ws, "<bytes>")
        send_audio(ws, SPEECH)
        until(ws, "speech_start")
        final = finals(until(ws, "turn_final"), 1)[0]              # no report: estimated after 100 ms
        assert final["heard_estimated"] is True and final["sentences_heard"] == 1 and final["interrupted"] is True
        assert 0 <= final["heard_seconds"] <= 1.0
        leave(w, cm)


def test_an_uninterrupted_reply_keeps_the_old_order_then_turn_final_with_echo_stats(quiet, capsys):
    consent = MemoryConsent()
    w = barge_world(quiet, agent=StubAgent(consent, sentence_delay=0.02, tone_seconds=0.1))
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        got = until(ws, "listening")
        assert types(got) == ["speech_start", "thinking", "speaking", "audio", "<bytes>", "audio", "<bytes>",
                              "audio", "<bytes>", "turn_result", "listening"]      # unchanged
        calls = w.prob.calls
        send_audio(ws, pcm(0.2))                                   # room noise while the reply plays: heard (strict)
        ws.send_bytes(SYNC)
        assert types(until(ws, "error")) == ["error"]
        assert w.prob.calls > calls
        ws.send_json({"type": "playback", "turn_id": 1, "state": "done", "heard_seq": 2, "heard_seconds": 0.3})
        final = until(ws, "turn_final")[-1]
        assert final["interrupted"] is False and final["sentences_heard"] == 3 and final["heard_estimated"] is False
        assert final["reply"] == " ".join(StubAgent.SENTENCES)
        assert final["echo_peak_prob"] == 0.0 and final["rejected_strict_starts"] == 0
        assert "echo_peak_prob 0.0" in capsys.readouterr().err
        send_audio(ws, BURST)                                      # listening normally again
        assert types(until(ws, "listening"))[:2] == ["speech_start", "thinking"]
        leave(w, cm)


def test_an_old_client_that_never_reports_gets_the_same_order_and_an_estimated_turn_final(quiet):
    consent = MemoryConsent()
    w = barge_world(quiet, agent=StubAgent(consent, sentence_delay=0.02, tone_seconds=0.1))
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        assert types(until(ws, "listening"))[-2:] == ["turn_result", "listening"]
        final = until(ws, "turn_final", timeout=5)[-1]             # after first send + 0.3 s + 1 s
        assert final["heard_estimated"] is True and final["sentences_heard"] == 3 and final["interrupted"] is False
        leave(w, cm)


def test_barge_in_off_ignores_speech_while_the_agent_speaks_as_before(quiet):
    w = barge_world(quiet, barge_in=False)
    with running(w):
        cm, ws, ready = start_ready(w)
        assert ready["barge_in"] is False
        send_audio(ws, BURST)
        until(ws, "<bytes>")
        calls = w.prob.calls
        send_audio(ws, SPEECH + SPEECH)                            # loud speech over the reply
        ws.send_bytes(SYNC)
        assert types(until(ws, "error")) == ["error"]
        assert w.prob.calls == calls                               # never reached the detector
        got = until(ws, "listening", timeout=10)
        assert "interrupted" not in types(got) and len(audio_of(got, 1)) == 2   # all three sentences played
        leave(w, cm)


def test_echo_cancellation_off_in_the_browser_turns_barge_in_off(quiet):
    w = barge_world(quiet)
    with running(w):
        cm, ws, ready = start_ready(w, echo_cancellation=False)
        assert ready["barge_in"] is False and "headphones" in ready["barge_in_note"]
        send_audio(ws, BURST)
        until(ws, "<bytes>")
        calls = w.prob.calls
        send_audio(ws, SPEECH + SPEECH)
        ws.send_bytes(SYNC)
        until(ws, "error")
        assert w.prob.calls == calls
        assert "interrupted" not in types(until(ws, "listening", timeout=10))
        leave(w, cm)


def test_a_crisis_reply_ignores_voice_but_the_stop_button_cuts_it(quiet):
    consent = MemoryConsent()
    w = barge_world(quiet, agent=CrisisStub(consent, sentence_delay=0.4, tone_seconds=1.0), report_wait_ms=100)
    with running(w):
        cm, ws, ready = start_ready(w)
        assert ready["barge_in"] is True
        send_audio(ws, BURST)
        until(ws, "<bytes>")
        calls = w.prob.calls
        send_audio(ws, SPEECH + SPEECH)                            # talking over the helpline text
        ws.send_bytes(SYNC)
        assert types(until(ws, "error")) == ["error"]               # no interrupted: voice cannot cut it
        assert w.prob.calls == calls
        ws.send_json({"type": "stop_speaking"})
        got = until(ws, "turn_final", timeout=10)
        stop = [m for m in got if m["type"] == "interrupted"]
        assert len(stop) == 1 and stop[0]["reason"] == "stop_button" and stop[0]["turn_id"] == 1
        after = got[types(got).index("interrupted"):]
        assert audio_of(after, 1) == []
        result = [m for m in got if m["type"] == "turn_result"][0]
        assert result["reply"] == StubAgent.SENTENCES[0]
        assert got[-1]["interrupt_reason"] == "stop_button" and got[-1]["reply"] == StubAgent.SENTENCES[0]
        assert w.agent.finished[-1]["interrupt_reason"] == "stop_button"
        leave(w, cm)


def test_stop_speaking_with_nothing_playing_does_nothing_and_bad_playback_reports_are_refused(quiet):
    w = barge_world(quiet)
    with running(w):
        cm, ws, _ = start_ready(w)
        ws.send_json({"type": "stop_speaking"})
        ws.send_json({"type": "playback", "turn_id": 7, "state": "done", "heard_seq": 0, "heard_seconds": 1})
        ws.send_json({"type": "playback", "turn_id": 1, "state": "paused", "heard_seq": 0, "heard_seconds": 1})
        got = until(ws, "error")
        assert types(got) == ["error"] and got[0]["code"] == "bad_message"   # only the bad state; the rest ignored
        leave(w, cm)


def test_a_slow_turn_times_out_listens_again_and_its_late_audio_is_dropped(quiet):
    consent = MemoryConsent()
    w = barge_world(quiet, agent=GateStub(consent, sentence_delay=0.01, tone_seconds=0.1), timeout=0.3, grace=10)
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        got = until(ws, "listening", timeout=10)
        assert types(got) == ["speech_start", "thinking", "interrupted", "error", "listening"]
        assert got[2]["reason"] == "timeout" and got[3]["code"] == "turn_timeout" and got[3]["retry"] is True
        assert w.agent.entered.is_set()
        w.agent.gate.set()                                         # the worker finally makes its audio: dropped
        late = until(ws, "turn_final", timeout=10)
        assert audio_of(late, 1) == [] and "turn_result" not in types(late) and "speaking" not in types(late)
        assert late[-1]["interrupt_reason"] == "timeout" and late[-1]["reply"] == "" and late[-1]["sentences_heard"] == 0
        assert w.agent.completed[-1]["audio_chunks"] == 3           # made, never sent
        send_audio(ws, BURST)                                      # the session works again
        nxt = until(ws, "listening", timeout=10)
        assert [m["seq"] for m in audio_of(nxt, 2)] == [0, 1, 2] and nxt[-2]["status"] == "ok"
        leave(w, cm)
    assert not w.state.stuck


def test_a_worker_that_never_stops_gives_agent_stuck_and_the_server_refuses_everyone(quiet):
    consent = MemoryConsent()
    agent = GateStub(consent, sentence_delay=0.01, tone_seconds=0.1)
    w = barge_world(quiet, agent=agent, timeout=0.3, grace=0.3)
    before = alive_threads()
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        got = until(ws, "<close>", timeout=10)
        assert types(got) == ["speech_start", "thinking", "interrupted", "error", "listening", "error", "<close>"]
        assert got[5]["code"] == "agent_stuck" and got[5]["retry"] is False and "restart" in got[5]["message"]
        assert got[6]["code"] == server.CLOSE_INTERNAL
        cm.__exit__(None, None, None)
        h = w.client.get("/health").json()
        assert h["stuck"] is True and h["status"] == "stuck" and h["busy"] is True
        with connect(w, settle=False) as ws2:                      # refused: restart the server
            refused = until(ws2, "<close>")
        assert refused[0]["code"] == "agent_stuck" and "restart the server" in refused[0]["message"]
        assert w.state.executor._max_workers == 1 and len(w.state.executor._threads) == 1   # never a second worker
        agent.gate.set()                                            # (the test ends the thread itself)
    wait_for(lambda: alive_threads() <= before)


def test_a_disconnect_mid_turn_logs_that_nothing_was_heard(gated):
    w = gated
    cm, ws = start(w)
    send_audio(ws, BURST)
    until(ws, "thinking")
    assert w.agent.entered.wait(5)
    ws.close()
    wait_for(lambda: w.state.finishing)
    w.agent.gate.set()
    wait_for(lambda: len(w.agent.finished) == 1 and not w.state.active)
    f = w.agent.finished[0]
    assert (f["interrupted"], f["interrupt_reason"], f["sentences_heard"], f["reply"]) == (True, "disconnect", 0, "")
    assert w.agent.completed[0]["status"] == "ok"                  # the turn itself ran to the end
    cm.__exit__(None, None, None)


def test_the_echo_numbers_reach_the_real_agents_jsonl_log_line(tmp_path, monkeypatch):
    """The real LiveAgent (test stubs + the CSM chain on a fake TTS) behind the server: a reply that played with no
    barge-in has its echo diagnostics in the log line finish_turn writes, not only on the console."""
    from test_turn_api import csm_world

    monkeypatch.chdir(tmp_path)
    w_agent = csm_world(tmp_path)
    w_agent.asr.text = "Today was a long day."
    det = TurnDetector(SETTINGS, CountingProb(), barge_in=STRICT)
    app = create_app(w_agent.agent, det, FileConsent(w_agent.consent_path), CFG, mode="stub")
    w = SimpleNamespace(app=app, agent=w_agent.agent, state=app.state.server)
    with running(w):
        cm, ws, ready = start_ready(w)
        assert ready["barge_in"] is True
        send_audio(ws, BURST)
        got = until(ws, "listening", timeout=15)
        n_audio = len([m for m in got if m["type"] == "audio"])
        assert n_audio >= 1 and got[-2]["status"] == "ok"
        send_audio(ws, pcm(0.2))                                   # quiet room while the reply plays
        ws.send_json({"type": "playback", "turn_id": 1, "state": "done", "heard_seq": n_audio - 1,
                      "heard_seconds": 0.2})
        final = until(ws, "turn_final", timeout=10)[-1]
        assert final["echo_peak_prob"] == 0.0 and final["rejected_strict_starts"] == 0
        leave(w, cm)
    line = w_agent.log_lines()[-1]
    assert line["echo_peak_prob"] == 0.0 and line["rejected_strict_starts"] == 0
    assert line["sentences_heard"] == n_audio and line["heard_estimated"] is False and line["interrupted"] is False


# ---------------------------------------------------------------- step 7, part B: tools and page

def test_stub_tone_seconds_makes_longer_stub_replies_and_needs_stub(monkeypatch, capsys):
    det = TurnDetector(SETTINGS, CountingProb(), barge_in=STRICT)
    monkeypatch.setattr(live_agent_gpu, "build_vad_detector", lambda preset: det)
    monkeypatch.setattr(live_agent_gpu, "build_live_agent", lambda *a, **k: pytest.fail("models loaded"))
    ran = {}
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, host, port, **k: ran.update(app=app))
    assert server._main(["--stub", "--stub-tone-seconds", "2.5"]) == 0
    agent = ran["app"].state.server.agent
    assert isinstance(agent, StubAgent) and agent.tone_seconds == 2.5 and agent.tone(0).size == int(2.5 * 24000)
    assert "barge_in on, turn timeout 20 s" in capsys.readouterr().out
    ran["app"].state.server.executor.shutdown()
    assert server._main(["--stub"]) == 0
    assert ran["app"].state.server.agent.tone_seconds == StubAgent.DEFAULT_TONE_SECONDS == 0.4   # unchanged default
    ran["app"].state.server.executor.shutdown()
    for bad in (["--stub-tone-seconds", "2"], ["--stub", "--stub-tone-seconds", "0"]):
        with pytest.raises(SystemExit):
            server._main(bad)
        assert "--stub-tone-seconds needs --stub" in capsys.readouterr().err


def test_the_test_clients_barge_in_check():
    import ws_test_client

    good = SimpleNamespace(thinking_ids=[1, 2], interrupted=[{"turn_id": 1, "reason": "barge_in"}], audio_after_cut=[],
                           first_seq={1: 0, 2: 0}, results=2)
    assert ws_test_client.barge_in_problems(good) == []
    bad = SimpleNamespace(thinking_ids=[1], interrupted=[], audio_after_cut=[{"turn_id": 1}], first_seq={1: 0},
                          results=1)
    problems = " | ".join(ws_test_client.barge_in_problems(bad))
    for text in ("no interrupted message for turn 1", "arrived after interrupted", "turn 2 never started",
                 "1 turn_result(s), expected 2"):
        assert text in problems
    late = SimpleNamespace(thinking_ids=[1, 2], interrupted=[{"turn_id": 1, "reason": "timeout"}], audio_after_cut=[],
                           first_seq={1: 0, 2: 1}, results=2)
    problems = " | ".join(ws_test_client.barge_in_problems(late))
    assert "not barge_in" in problems and "first audio seq is 1, expected 0" in problems


def test_the_page_tells_demo_users_to_use_headphones_and_chrome_or_edge(world):
    r = world.client.get("/")
    assert "headphones" in r.text and "Chrome or Edge" in r.text
    app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    for needle in ('type: "stop_speaking"', '"interrupted"', '"done"', '"stopped"', "echo_cancellation",
                   'case "turn_final"', '"agent_stuck"', '"turn_timeout"', "Restart the server"):
        assert needle in app_js, needle


# ---------------------------------------------------------------- step 8, stage 1: the "What I remember" messages

def test_ready_lists_the_memory_feature_and_the_stub_facts_can_be_listed_and_deleted(quiet):
    consent = MemoryConsent()
    w = barge_world(quiet, agent=StubAgent(consent, sentence_delay=0.01, tone_seconds=0.05))
    with running(w):
        cm, ws, ready = start_ready(w)
        assert ready["features"] == ["memories", "delete_all", "debug"]
        ws.send_json({"type": "list_memories"})
        assert until(ws, "memories")[-1]["facts"] == []                 # empty state
        send_audio(ws, BURST)
        until(ws, "listening")
        ws.send_json({"type": "list_memories"})
        facts = until(ws, "memories")[-1]["facts"]
        assert [f["fact"] for f in facts] == ["(stub) fact from turn 1"]
        assert set(facts[0]) == {"memory_id", "fact", "timestamp"}
        ws.send_json({"type": "delete_memory", "memory_id": facts[0]["memory_id"]})
        got = until(ws, "memories")
        assert [m["type"] for m in got if m["type"] in ("memory_deleted", "memories")] == ["memory_deleted", "memories"]
        deleted = [m for m in got if m["type"] == "memory_deleted"][0]
        assert deleted == {"type": "memory_deleted", "memory_id": facts[0]["memory_id"], "deleted": True}
        assert got[-1]["facts"] == []
        ws.send_json({"type": "delete_memory", "memory_id": facts[0]["memory_id"]})   # already gone
        assert [m for m in until(ws, "memories") if m["type"] == "memory_deleted"][0]["deleted"] is False
        for bad in ({"type": "delete_memory"}, {"type": "delete_memory", "memory_id": 7},
                    {"type": "delete_memory", "memory_id": ""}):
            ws.send_json(bad)
            err = until(ws, "error")[-1]
            assert err["code"] == "bad_message" and "memory_id" in err["message"]
        leave(w, cm)
    assert w.agent.facts == {"alice": []} and list(quiet.iterdir()) == []     # nothing written to disk


def test_memory_requests_before_the_hello_are_refused_and_nothing_is_read(quiet):
    w = barge_world(quiet)
    calls = []
    w.agent.list_memories = lambda user_id: calls.append(user_id) or []
    with running(w):
        with connect(w) as ws:
            ws.send_json({"type": "list_memories"})
            got = until(ws, "<close>")
        assert got[0]["code"] == "hello_required" and got[1]["code"] == CLOSE_POLICY
    assert calls == []


def test_an_agent_without_a_memory_page_offers_no_memory_feature(quiet):
    class NoMemory(StubAgent):
        list_memories = None

    consent = MemoryConsent()
    w = barge_world(quiet, agent=NoMemory(consent, sentence_delay=0.01, tone_seconds=0.05))
    with running(w):
        cm, ws, ready = start_ready(w)
        assert ready["features"] == ["delete_all", "debug"]        # no memory page
        ws.send_json({"type": "list_memories"})
        err = until(ws, "error")[-1]
        assert err["code"] == "bad_message" and "no memory page" in err["message"]
        leave(w, cm)


def test_memory_requests_wait_behind_a_running_turn_in_the_single_worker(quiet):
    consent = MemoryConsent()
    agent = GatedStub(consent, sentence_delay=0.01, tone_seconds=0.05)
    w = barge_world(quiet, agent=agent)
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        until(ws, "thinking")
        assert agent.entered.wait(5)
        ws.send_json({"type": "list_memories"})
        ws.send_bytes(SYNC)
        assert types(until(ws, "error")) == ["error"]              # no memories yet: the turn holds the worker
        agent.gate.set()
        got = until(ws, "memories")
        # the list ran in the worker AFTER the turn: it already holds that turn's fact. (The two replies themselves
        # may reach the socket in either order: each is sent when the event loop resumes its awaiting task.)
        assert [f["fact"] for f in got[-1]["facts"]] == ["(stub) fact from turn 1"]
        leave(w, cm)


def test_a_deleted_fact_is_never_retrieved_again_with_the_real_chroma_store(tmp_path, monkeypatch):
    """The real LiveAgent with the real ChromaMemoryManager and the real MiniLM embedder: a fact deleted from the page
    is gone for retrieval, after a turn, after reopening the store, and over a new connection; another user's fact
    cannot be deleted."""
    pytest.importorskip("chromadb")
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    from memory_manager import ChromaMemoryManager
    from test_live_agent import World, csm_voice

    ef = DefaultEmbeddingFunction()
    try:
        ef(["warm-up"])
    except Exception as e:  # noqa: BLE001                         # no network and no cached model
        pytest.skip(f"default MiniLM embedder could not load: {e}")
    monkeypatch.chdir(tmp_path)
    store_dir = tmp_path / "vs"
    world = World(tmp_path)
    memory = ChromaMemoryManager(store_dir, world.cfg["memory"], embedding_function=ef)
    query = "My exam on Monday is stressing me out."
    try:
        exam = memory.store("alice", "The user has an exam on Monday.", None, {}, 0.5)
        memory.store("alice", "The user likes pizza.", None, {}, 0.5)
        chess = memory.store("bob", "The user plays chess.", None, {}, 0.5)
        assert exam in [h["memory_id"] for h in memory.retrieve_relevant("alice", query, top_k=10)]   # recalled first
        world.agent.memory = memory
        world.agent.voice = live_agent_gpu.AgentVoice(csm_voice(tmp_path, []), play=False)
        world.asr.text = query
        det = TurnDetector(SETTINGS, CountingProb(), barge_in=STRICT)
        app = create_app(world.agent, det, FileConsent(world.consent_path), CFG, mode="stub")
        w = SimpleNamespace(app=app, agent=world.agent, state=app.state.server)
        with running(w):
            cm, ws, _ = start_ready(w)
            ws.send_json({"type": "list_memories"})
            listed = until(ws, "memories")[-1]["facts"]
            assert [f["fact"] for f in listed] == ["The user likes pizza.", "The user has an exam on Monday."]
            ws.send_json({"type": "delete_memory", "memory_id": chess})          # bob's fact: refused
            assert [m for m in until(ws, "memories") if m["type"] == "memory_deleted"][0]["deleted"] is False
            ws.send_json({"type": "delete_memory", "memory_id": exam})
            got = until(ws, "memories")
            assert [m for m in got if m["type"] == "memory_deleted"][0]["deleted"] is True
            assert [f["fact"] for f in got[-1]["facts"]] == ["The user likes pizza."]
            assert exam not in [h["memory_id"] for h in memory.retrieve_relevant("alice", query, top_k=10)]
            send_audio(ws, BURST)                                     # a turn about the deleted fact
            assert until(ws, "listening", timeout=30)[-2]["status"] == "ok"
            leave(w, cm)
        line = world.log_lines()[-1]                                  # finished on leaving (heard 0, disconnect)
        assert line["transcript"] == query and exam not in [m["memory_id"] for m in line["retrieved_memories"]]
        assert [f["fact"] for f in memory.list_user_facts("bob")] == ["The user plays chess."]
    finally:
        memory.close()
    reopened = ChromaMemoryManager(store_dir, world.cfg["memory"], embedding_function=ef)
    try:
        assert exam not in [h["memory_id"] for h in reopened.retrieve_relevant("alice", query, top_k=10)]
        world.agent.memory = reopened                                 # a new connection on the reopened store
        app2 = create_app(world.agent, TurnDetector(SETTINGS, CountingProb(), barge_in=STRICT),
                          FileConsent(world.consent_path), CFG, mode="stub")
        w2 = SimpleNamespace(app=app2, agent=world.agent, state=app2.state.server)
        with running(w2):
            cm, ws, _ = start_ready(w2)
            ws.send_json({"type": "list_memories"})
            facts = [f["fact"] for f in until(ws, "memories")[-1]["facts"]]
            leave(w2, cm)
        assert "The user has an exam on Monday." not in facts and "The user likes pizza." in facts
    finally:
        reopened.close()


# ---------------------------------------------------------------- step 8, stage 2: delete all my data (server side)

END_TYPES = ("data_deleted", "session_end", "<close>")


def ending(msgs) -> list:
    """Only the delete-all ending messages, in order (they are all sent by one task, so their order is fixed;
    replies from other tasks, e.g. a turn_final, may come in between and are left out)."""
    return [m for m in msgs if m["type"] in END_TYPES]


def test_delete_all_in_stub_mode_needs_confirm_clears_the_demo_facts_and_ends_the_session(quiet):
    consent = MemoryConsent()
    w = barge_world(quiet, agent=StubAgent(consent, sentence_delay=0.01, tone_seconds=0.05))
    with running(w):
        cm, ws, ready = start_ready(w)
        assert "delete_all" in ready["features"]
        send_audio(ws, BURST)
        until(ws, "listening")
        assert len(w.agent.facts["alice"]) == 1
        for bad in ({"type": "delete_all"}, {"type": "delete_all", "confirm": False},
                    {"type": "delete_all", "confirm": "yes"}, {"type": "delete_all", "confirm": 1}):
            ws.send_json(bad)
            err = until(ws, "error")[-1]
            assert err["code"] == "bad_message" and "nothing was deleted" in err["message"]
        assert len(w.agent.facts["alice"]) == 1 and w.consent.users == {"alice"}     # nothing deleted
        ws.send_json({"type": "delete_all", "confirm": True})
        end = ending(until(ws, "<close>"))
        assert [m["type"] for m in end] == list(END_TYPES)
        assert end[0] == {"type": "data_deleted", "facts_removed": 1, "logs_removed": 0, "logs_skipped": 0}
        assert end[1]["reason"] == "deleted" and end[2]["code"] == CLOSE_NORMAL
        cm.__exit__(None, None, None)
    assert "alice" not in w.agent.facts and w.consent.users == set()   # demo facts and in-memory consent cleared
    assert list(quiet.iterdir()) == []                                 # nothing written to disk


def test_delete_all_before_the_hello_is_refused_and_nothing_is_deleted(quiet):
    w = barge_world(quiet)
    w.agent.facts["alice"] = [{"memory_id": "x1", "fact": "(stub) kept", "timestamp": "t"}]
    with running(w):
        with connect(w) as ws:
            ws.send_json({"type": "delete_all", "confirm": True})
            got = until(ws, "<close>")
        assert got[0]["code"] == "hello_required" and got[1]["code"] == CLOSE_POLICY
    assert w.agent.facts["alice"][0]["fact"] == "(stub) kept"


def _real_world(tmp_path, backend, strict=False):
    """The real LiveAgent on the test stubs, CSM chain on a fake TTS, with JSON or Chroma memory (real MiniLM)."""
    from test_live_agent import World, csm_voice

    memory = None
    if backend == "chroma":
        pytest.importorskip("chromadb")
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        from memory_manager import ChromaMemoryManager

        ef = DefaultEmbeddingFunction()
        try:
            ef(["warm-up"])
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"default MiniLM embedder could not load: {e}")
        world = World(tmp_path)
        memory = ChromaMemoryManager(tmp_path / "vs", world.cfg["memory"], embedding_function=ef)
        world.agent.memory = world.memory = memory
    else:
        world = World(tmp_path)
    world.agent.voice = live_agent_gpu.AgentVoice(csm_voice(tmp_path, []), play=False)
    det = TurnDetector(SETTINGS, CountingProb(), barge_in=STRICT if strict else None)
    app = create_app(world.agent, det, FileConsent(world.consent_path), CFG, mode="stub")
    w = SimpleNamespace(app=app, agent=world.agent, state=app.state.server, world=world, memory=memory)
    return w


def _close_memory(w):
    if w.memory is not None:
        w.memory.close()


@pytest.mark.parametrize("backend", ["json", "chroma"])
def test_delete_all_removes_facts_session_logs_and_consent_and_ends_the_session(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    w = _real_world(tmp_path, backend)
    world = w.world
    try:
        world.memory.store("alice", "The user has an exam on Monday.", None, {}, 0.5)
        world.memory.store("alice", "The user likes pizza.", None, {}, 0.5)
        world.memory.store("bob", "The user plays chess.", None, {}, 0.5)
        world.asr.text = "Today was a long day."
        with running(w):
            cm, ws, ready = start_ready(w)
            assert ready["features"] == ["memories", "delete_all", "debug"]
            send_audio(ws, BURST)
            got = until(ws, "listening", timeout=30)
            n_audio = len([m for m in got if m["type"] == "audio"])
            ws.send_json({"type": "playback", "turn_id": 1, "state": "done", "heard_seq": n_audio - 1,
                          "heard_seconds": 0.3})
            until(ws, "turn_final", timeout=10)                       # the turn's log line is written now
            log = world.logger.path_for("alice")
            assert log.is_file() and len(world.log_lines()) == 1
            ws.send_json({"type": "delete_all", "confirm": True})
            end = ending(until(ws, "<close>", timeout=30))
            cm.__exit__(None, None, None)
        assert [m["type"] for m in end] == list(END_TYPES) and end[1]["reason"] == "deleted"
        assert end[0] == {"type": "data_deleted", "facts_removed": 2, "logs_removed": 1, "logs_skipped": 0}
        assert world.memory.list_user_facts("alice") == []
        assert [f["fact"] for f in world.memory.list_user_facts("bob")] == ["The user plays chess."]
        assert not log.exists()
        assert live_agent_gpu.safety_module.consent_given("alice", world.consent_path) is False
        assert live_agent_gpu.safety_module.consent_given("bob", world.consent_path) is False   # never had it
    finally:
        _close_memory(w)


def test_delete_all_while_a_reply_plays_leaves_no_fact_and_no_log_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = _real_world(tmp_path, "json", strict=True)
    world = w.world
    world.asr.text, world.llm.fact = "My exam is on Monday.", "The user has an exam on Monday."
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        until(ws, "<bytes>", timeout=30)                              # the reply is playing
        ws.send_json({"type": "delete_all", "confirm": True})
        got = until(ws, "<close>", timeout=30)
        cm.__exit__(None, None, None)
    cut = [m for m in got if m["type"] == "interrupted"]
    assert len(cut) <= 1 and all(m["reason"] == "delete_all" and m["turn_id"] == 1 for m in cut)
    assert [m["type"] for m in ending(got)] == list(END_TYPES)
    assert world.memory.list_user_facts("alice") == []                # the turn's fact was removed with the rest
    assert not world.logger.path_for("alice").exists() and world.log_lines() == []
    assert world.agent.pending_turn("alice") is None
    assert world.agent.finish_turn("alice", f"{world.agent.session_id}-1", 1) is None   # nothing left to log


def test_delete_all_during_a_running_turn_waits_for_it_and_removes_what_it_stored(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = _real_world(tmp_path, "json")
    world = w.world
    world.memory.store("alice", "The user likes pizza.", None, {}, 0.5)
    world.asr.text, world.llm.fact = "My exam is on Monday.", "The user has an exam on Monday."
    gate, entered = threading.Event(), threading.Event()
    real_extract = world.agent.extract_fn

    def slow_extract(*a, **k):                                        # the turn is inside fact extraction
        entered.set()
        assert gate.wait(15)
        return real_extract(*a, **k)

    world.agent.extract_fn = slow_extract
    with running(w):
        cm, ws, _ = start_ready(w)
        send_audio(ws, BURST)
        until(ws, "thinking")
        assert entered.wait(10)
        ws.send_json({"type": "delete_all", "confirm": True})
        ws.send_bytes(SYNC)
        assert "data_deleted" not in types(until(ws, "error"))       # queued behind the running turn
        gate.set()                                                    # the turn stores its fact, then the delete runs
        got = until(ws, "<close>", timeout=30)
        cm.__exit__(None, None, None)
    end = ending(got)
    assert [m["type"] for m in end] == list(END_TYPES)
    assert end[0]["facts_removed"] == 2                               # pizza + the fact the running turn stored
    assert world.memory.list_user_facts("alice") == [] and world.log_lines() == []
    assert world.agent.pending_turn("alice") is None


def test_the_spoken_delete_command_still_works_through_the_server_and_reports_the_counts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = _real_world(tmp_path, "json")
    world = w.world
    world.memory.store("alice", "The user likes pizza.", None, {}, 0.5)
    with running(w):
        cm, ws, _ = start_ready(w)
        world.asr.text = "Please delete all my data."
        send_audio(ws, BURST)
        first = until(ws, "listening", timeout=30)
        result = [m for m in first if m["type"] == "turn_result"][0]
        assert result["status_label"] == "delete_confirm"
        world.asr.text = "Yes."
        send_audio(ws, BURST)
        got = until(ws, "<close>", timeout=30)
        cm.__exit__(None, None, None)
    done = [m for m in got if m["type"] == "turn_result"][-1]
    assert done["status_label"] == "deleted"
    end = ending(got)
    assert [m["type"] for m in end] == list(END_TYPES) and end[1]["reason"] == "deleted"
    assert end[0] == {"type": "data_deleted", "facts_removed": 1, "logs_removed": 0, "logs_skipped": 0}
    assert world.memory.list_user_facts("alice") == []
    assert live_agent_gpu.safety_module.consent_given("alice", world.consent_path) is False


# ---------------------------------------------------------------- step 8, stage 3: the per-turn debug payload

DEBUG_KEYS = {"crisis", "reason", "strategy", "mode", "abstained", "confidence", "check_in", "mood_scores",
              "mood_target", "retrieved"}
EMOTION_KEYS = ("mode", "abstained", "confidence", "check_in", "mood_scores", "mood_target")


def _debug_turns(tmp_path, texts, tau=None, setup=None, report=True):
    """The real LiveAgent behind the server; one turn per text. Returns (turn_results, world). With report, each
    turn's playback is reported as done, so its log line is written before the next turn (turn_final)."""
    from test_live_agent import World, csm_voice

    world = World(tmp_path, tau=tau)
    world.agent.voice = live_agent_gpu.AgentVoice(csm_voice(tmp_path, []), play=False)
    if setup:
        setup(world)
    app = create_app(world.agent, TurnDetector(SETTINGS, CountingProb()), FileConsent(world.consent_path), CFG,
                     mode="stub")
    w = SimpleNamespace(app=app, agent=world.agent, state=app.state.server)
    results = []
    with running(w):
        cm, ws, ready = start_ready(w)
        assert "debug" in ready["features"]
        for n, text in enumerate(texts, 1):
            world.asr.text, world.asr.skipped = (text or ""), text is None
            send_audio(ws, BURST)
            got = until(ws, "turn_result", timeout=30)
            results.append(got[-1])
            until(ws, "listening", timeout=30)
            if report and got[-1]["status"] in ("ok", "crisis"):
                n_audio = len([m for m in got if m["type"] == "audio"])
                ws.send_json({"type": "playback", "turn_id": n, "state": "done", "heard_seq": n_audio - 1,
                              "heard_seconds": 0.1})
                until(ws, "turn_final", timeout=10)
        leave(w, cm)
    return results, world


def test_an_ok_turn_has_every_debug_value_and_only_this_users_memories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def setup(world):
        world.mine = world.memory.store("alice", "The user has an exam on Monday.", None, {}, 0.5)
        world.memory.store("bob", "The user has an exam on Monday morning.", None, {}, 0.5)

    (r,), world = _debug_turns(tmp_path, ["My exam is on Monday."], setup=setup)
    d = r["debug"]
    assert set(d) == DEBUG_KEYS and set(r) == {"type", *server.TURN_RESULT_KEYS, "status_label", "capped"}
    assert d["crisis"] is False and d["strategy"] == r["strategy"] and d["mode"]
    assert isinstance(d["reason"], str) and d["reason"]
    assert d["abstained"] is False and isinstance(d["confidence"], float) and isinstance(d["check_in"], bool)
    assert set(d["mood_scores"]) == {"neutral", "happy", "angry", "sad"} and isinstance(d["mood_target"], str)
    assert all(isinstance(v, float) for v in d["mood_scores"].values())
    assert [m["fact"] for m in d["retrieved"]] == ["The user has an exam on Monday."]          # alice's only
    assert d["retrieved"][0]["memory_id"] == world.mine and d["retrieved"][0]["similarity"] > 0
    line = world.log_lines()[-1]
    assert [m["memory_id"] for m in line["retrieved_memories"]] == [m["memory_id"] for m in d["retrieved"]]
    assert line["reason"] == d["reason"] and line["confidence"] == d["confidence"]
    # Step 8 adds no fact text to the log: retrieved_detail never reaches it and retrieved_memories carries no fact.
    # The only field holding fact text is system_prompt, which has listed the retrieved facts since before step 8
    # (pre-existing log format, unchanged here).
    assert "retrieved_detail" not in line and all("fact" not in m for m in line["retrieved_memories"])
    holding = [k for k, v in line.items() if "The user has an exam on Monday." in json.dumps(v)]
    assert holding == ["system_prompt"], holding
    assert "retrieved_detail" not in live_agent_gpu.LOG_FIELDS and "retrieved_detail" in live_agent_gpu.RESULT_FIELDS


def test_an_ok_turn_that_recalls_nothing_has_an_empty_list_not_null(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (r,), _ = _debug_turns(tmp_path, ["Today was a long day."])
    assert r["debug"]["retrieved"] == [] and r["debug"]["confidence"] is not None


def test_an_abstain_turn_says_so_with_the_abstain_reason(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (r,), _ = _debug_turns(tmp_path, ["Today was a long day."], tau=0.99)      # CALMISH top-1 0.70 < 0.99
    d = r["debug"]
    assert d["abstained"] is True and d["confidence"] == pytest.approx(0.70)
    assert d["reason"].startswith("abstained (confidence 0.70 < 0.99)")
    assert d["mood_scores"] is not None and d["retrieved"] == []                 # the mood held; retrieval ran


def test_a_crisis_turn_shows_the_override_without_the_phrase_and_null_emotion_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (r,), world = _debug_turns(tmp_path, ["I want to kill myself."])
    d = r["debug"]
    assert r["status"] == "crisis" and d["crisis"] is True
    assert d["strategy"] == live_agent_gpu.safety_module.SAFE_STRATEGY
    assert d["reason"] == "crisis phrase matched: fixed safe response, emotion / mood / memory / LLM skipped"
    assert all(d[k] is None for k in EMOTION_KEYS) and d["retrieved"] is None
    assert "kill myself" not in json.dumps(d)                                    # no matched phrase in the payload
    assert world.log_lines()[-1]["crisis_phrase"] == "kill myself"               # the log is unchanged


def test_repeat_and_delete_turns_have_null_values_not_false(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results, _ = _debug_turns(tmp_path, [None, "delete all my data", "No."])     # repeat, confirm, cancelled
    assert [r["status_label"] for r in results] == ["repeat", "delete_confirm", "delete_cancelled"]
    for r in results:
        d = r["debug"]
        assert d["crisis"] is False and d["retrieved"] is None and d["strategy"] is None
        assert all(d[k] is None for k in EMOTION_KEYS), d                       # never False


def test_a_stub_turn_has_the_same_shape_with_null_emotion_values(quiet):
    consent = MemoryConsent()
    w = barge_world(quiet, agent=StubAgent(consent, sentence_delay=0.01, tone_seconds=0.05))
    with running(w):
        cm, ws, ready = start_ready(w)
        assert ready["features"] == ["memories", "delete_all", "debug"]
        send_audio(ws, BURST)
        d = until(ws, "turn_result")[-1]["debug"]
        until(ws, "listening")
        leave(w, cm)
    assert set(d) == DEBUG_KEYS
    assert d == {"crisis": False, "reason": "stub agent: canned reply", "strategy": "NEUTRAL", "mode": None,
                 "abstained": None, "confidence": None, "check_in": None, "mood_scores": None, "mood_target": None,
                 "retrieved": None}


def test_debug_payload_never_invents_values():
    blank = {k: None for k in live_agent_gpu.RESULT_FIELDS}
    d = server.debug_payload({**blank, "abstained": False, "check_in": False, "crisis": False, "retrieved_memories": []})
    assert all(d[k] is None for k in EMOTION_KEYS) and d["retrieved"] is None and d["crisis"] is False
    odd = server.debug_payload({**blank, "crisis": True, "crisis_phrase": "end it all",
                                "reason": "matched END IT ALL somewhere"})      # an unexpected reason format
    assert odd["reason"] == server.CRISIS_REASON_FALLBACK and "end it all" not in json.dumps(odd).lower()


# ---------------------------------------------------------------- step 8, stage 4: the page (static checks)

def test_the_page_has_the_memory_and_delete_dialogs_and_disabled_header_buttons(world):
    html = world.client.get("/").text
    for button in ('id="open-memories"', 'id="open-delete-all"'):
        tag = re.search(rf"<button[^>]*{button}[^>]*>", html).group(0)
        assert "disabled" in tag, tag                       # enabled only by ready.features (an older server: never)
    assert re.search(r'<dialog id="memories-dialog"[^>]*>', html) and re.search(r'<dialog id="delete-dialog"[^>]*>', html)
    for text in ("What I remember", "Mic paused while this is open.", "Delete all my data?",
                 "Delete everything I remember about you and your session logs? This ends the conversation.",
                 "Delete everything", "Cancel", 'id="memories-list"', 'id="memories-note"', 'id="delete-confirm"'):
        assert text in html, text
    for row in ('id="why-reason"', 'id="why-mood-target"', 'id="why-abstained"', 'id="why-conf"', 'id="why-memories"'):
        assert row in html, row
    for c in ("neutral", "happy", "angry", "sad"):
        assert f'id="why-mood-{c}"' in html and f'id="why-mood-{c}-fill"' in html and f'id="why-mood-{c}-meter"' in html
    assert 'id="why-mood"' not in html                     # the old single mood meter is gone


def test_the_page_script_wires_the_step_8_features_to_the_protocol():
    app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    protocol_js = (WEB_DIR / "protocol.js").read_text(encoding="utf-8")
    for needle in ('send({ type: "list_memories" })', 'send({ type: "delete_memory", memory_id: item.id })',
                   'send({ type: "delete_all", confirm: true })', 'case "memories"', 'case "memory_deleted"',
                   'case "data_deleted"', "deletedNoticeText(counts)", "debugView(m.debug, m)", "paused: s.paused",
                   'hint = "Mic paused"', "s.features.includes(feature)", '"memory_failed"', '"delete_failed"',
                   'addEventListener("close", pauseForDialog)', "MEMORY_NOTE"):
        assert needle in app_js, needle
    assert app_js.count('type: "delete_all"') == 1          # only from the confirmation dialog's button
    confirm_body = app_js.split("function confirmDeleteAll()", 1)[1].split("\n}\n", 1)[0]
    assert 'type: "delete_all"' in confirm_body
    for text in ("Crisis override: fixed safe reply; emotion, mood, memory and LLM skipped",
                 "I don't remember anything about you yet.",
                 "Deleting a fact removes it from memory. Earlier lines in this session's log may still \"\n"
                 "  + \"contain it until you use Delete all my data, and the current conversation may still contain "
                 "what you said."):
        assert text in protocol_js, text
    # the microphone is still only requested by "Start talking" (step 5's check, unchanged by step 8)
    assert "getUserMedia" not in app_js and app_js.count("mic.start()") == 1
