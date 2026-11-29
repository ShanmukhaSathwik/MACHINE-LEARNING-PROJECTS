"""
server.py - localhost WebSocket server for the live conversation (step 4 of the web plan).

    python gpu/server.py --stub                        (fake agent: no models, writes nothing; Silero VAD still runs)
    python gpu/server.py --preset gpu_24gb             (the real agent, built exactly like live_agent_gpu.py --vad)
    options: --host / --port (default: server: in gpu_config.yaml, 127.0.0.1:8765), --allow-remote

Endpoints: GET / (the browser page, gpu/web/index.html; step 5), GET /static/* (gpu/web/), GET /health,
WebSocket /ws. Open http://127.0.0.1:8765/?user=NAME in a browser. Loopback only: a host other than 127.0.0.1 / localhost / ::1 is refused
unless --allow-remote is given (also when the config file names it).

Protocol on /ws
  Browser -> server
    {"type":"hello","user_id":"...","consent":true}   first message; consent must be the JSON value true
    binary frames                                    16 kHz mono int16 little-endian PCM, any size (an odd byte
                                                     count is refused with bad_audio and dropped)
    {"type":"end_of_audio"}                          optional: the browser stopped sending; a turn in progress ends
  Server -> browser (JSON, except the binary frame after each "audio" header)
    ready         {user_id, mode, sample_rate, format, silence_ms, max_turn_seconds}
    listening     after ready and after every turn
    speech_start  {t}
    thinking      {duration, capped}           the turn ended; the agent is working (incoming audio is ignored)
    speaking      just before the first audio header of a turn (not sent if the turn made no audio)
    audio         {seq, sample_rate, text, byte_length, format} followed IMMEDIATELY by one binary frame of
                  byte_length bytes (int16 PCM). One sender task writes everything and sends a header and its frame
                  back to back, so nothing ever comes between them.
    turn_result   {turn_id, status, status_label, delete_step, transcript, reply, strategy, crisis, check_in,
                   audio_chunks, capped}
    session_end   {reason} after a deletion or a refusal (like vad_loop); the server then closes the connection
    error         {code, message, retry}  codes: origin_refused, busy, hello_required, bad_hello, consent_required,
                  bad_audio, bad_message, turn_failed

Consent (minimal until the consent screen of step 8): the hello must carry "consent": true, else consent_required
and the connection closes before any audio is read: nothing is processed or stored. Real mode records it with the
existing safety.record_consent (the same data/consent.json the command line's ask_consent writes) if it is not on
record yet; run_turn's own consent check is unchanged. Stub mode keeps consent in memory only.

Concurrency: one connection at a time; run_turn runs in a single worker thread (LiveAgent is not thread-safe) with
play=False (the browser plays the audio). The on_audio callback only puts the chunk into the outgoing queue
(loop.call_soon_threadsafe); the sender task converts and sends it, so a slow connection never slows generation.
No barge-in: audio that arrives while the agent is thinking or speaking never reaches the detector.
Disconnects: a turn in progress finishes normally (memory, history, logging); only the sending stops. The connection
slot is kept until that turn ends; a new connection meanwhile is refused with "busy, finishing previous turn".
"""
import argparse
import asyncio
import itertools
import json
import mimetypes
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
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
from live_agent_gpu import RESULT_FIELDS, check_user_id, status_label  # noqa: E402

SAMPLE_RATE = 16000                          # what the browser sends (same as vad_turns.SAMPLE_RATE)
PCM_FORMAT = "pcm_s16le"
DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 8765
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
CLOSE_NORMAL, CLOSE_POLICY, CLOSE_INTERNAL, CLOSE_TRY_AGAIN = 1000, 1008, 1011, 1013
TURN_RESULT_KEYS = ("turn_id", "status", "delete_step", "transcript", "reply", "strategy", "crisis", "check_in",
                    "audio_chunks")
BUSY_ACTIVE = "busy: another session is active"
BUSY_FINISHING = "busy, finishing previous turn, retry shortly"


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
    msg.update(status_label=status_label(r), capped=bool(capped))
    return msg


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


# ---------------------------------------------------------------------------------------------
# Stub agent
# ---------------------------------------------------------------------------------------------

class StubAgent:
    """Same run_turn signature and result keys (RESULT_FIELDS) as LiveAgent; a canned reply. Per sentence it sleeps
    sentence_delay (pretend generation), then calls on_audio(tone, 24000, sentence) with a tone of its own pitch
    (440, 550, 660 Hz...) so the order can be heard. No models, no mic, no speakers, no files. Consent is checked
    against the store it is given (refused without it), like run_turn checks the consent file."""

    SENTENCES = ("Hello, this is the stub agent.", "No models are loaded.", "Each sentence has its own tone.")
    SAMPLE_RATE = 24000

    def __init__(self, consent, sentence_delay=0.3, tone_seconds=0.4, sentences=None):
        self.consent = consent
        self.sentence_delay = float(sentence_delay)
        self.tone_seconds = float(tone_seconds)
        self.sentences = tuple(sentences or self.SENTENCES)
        self.turns = 0
        self.completed = []            # every finished result (tests check a turn finished after a disconnect)
        self.callback_seconds = []     # time spent inside each on_audio call

    def tone(self, i) -> np.ndarray:
        t = np.arange(int(self.tone_seconds * self.SAMPLE_RATE)) / self.SAMPLE_RATE
        fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01) if t.size else t   # 10 ms fades: no clicks
        return (0.3 * fade * np.sin(2 * np.pi * (440.0 + 110.0 * i) * t)).astype(np.float32)

    def run_turn(self, user_id, audio, sr=None, *, play=None, on_audio=None, t_end_of_speech=None) -> dict:
        check_user_id(user_id)
        t0 = time.perf_counter()
        self.last_t_end_of_speech = t_end_of_speech    # accepted like LiveAgent's; the stub logs nothing
        rec = {k: None for k in RESULT_FIELDS}
        rec.update(user_id=user_id, session_id="stub", timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   crisis=False, abstained=False, check_in=False, retrieved_memories=[], tts_tags=[],
                   audio_produced=False, audio_chunks=0)
        if not self.consent.given(user_id):
            rec.update(status="refused", reason="no consent on record: nothing was recorded or stored")
            return rec
        y, sr = live_agent_gpu._load_audio(audio, sr)
        self.turns += 1
        rec.update(status="ok", turn_id=self.turns, transcript=f"(stub) heard {np.asarray(y).size / sr:.1f} s of audio",
                   strategy="NEUTRAL", reason="stub agent: canned reply", reply=" ".join(self.sentences),
                   llm_backend="stub", voice_path="stub")
        for i, text in enumerate(self.sentences):
            time.sleep(self.sentence_delay)
            clip = self.tone(i)
            rec["audio_chunks"] += 1
            rec["audio_produced"] = True
            if on_audio is not None and rec["on_audio_error"] is None:     # like tts_gpu._deliver
                c0 = time.perf_counter()
                try:
                    on_audio(clip, self.SAMPLE_RATE, text)
                except Exception as e:  # noqa: BLE001
                    rec["on_audio_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                self.callback_seconds.append(time.perf_counter() - c0)
        rec["timings"] = {"total": round(time.perf_counter() - t0, 4)}
        self.completed.append(rec)
        return rec


# ---------------------------------------------------------------------------------------------
# Server state and one connection
# ---------------------------------------------------------------------------------------------

class ServerState:
    """Everything the connections share. active / finishing are only touched on the event loop."""

    def __init__(self, agent, detector, consent, cfg, mode, port):
        self.agent, self.detector, self.consent, self.cfg, self.mode = agent, detector, consent, cfg, mode
        self.origins = allowed_origins(port)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")   # one turn at a time
        self.active = False       # a connection holds the slot
        self.finishing = False    # ... its browser has gone, its last turn is still running


def make_on_audio(loop, out):
    """The on_audio callback for one turn (runs in the worker thread). It ONLY puts the chunk into the outgoing
    queue; conversion and sending happen in the sender task, so a slow connection never slows generation."""
    seq = itertools.count()

    def on_audio(audio, sr, text):
        loop.call_soon_threadsafe(out.put_nowait, ("audio", next(seq), audio, sr, text))

    return on_audio


class Session:
    """One accepted connection. All writes go through self.out -> _sender (one writer)."""

    def __init__(self, state: ServerState, ws):
        self.state, self.ws = state, ws
        self.loop = asyncio.get_running_loop()
        self.out = asyncio.Queue()
        self.user_id = None
        self.busy = False            # thinking or speaking: incoming audio is ignored
        self.gone = False            # the browser disconnected (or a send failed): drop what is left to send
        self.closed = asyncio.Event()
        self.turn_task = None
        self.ignored_bytes = 0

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
            if self.gone:
                continue
            try:
                if item[0] == "json":
                    await self.ws.send_text(json.dumps(item[1], default=live_agent_gpu._json_default))
                elif item[0] == "audio":
                    _, seq, audio, sr, text = item
                    pcm = to_pcm16(audio)
                    if seq == 0:
                        await self.ws.send_text(json.dumps({"type": "speaking"}))
                    header = {"type": "audio", "seq": seq, "sample_rate": int(sr), "text": text,
                              "byte_length": len(pcm), "format": PCM_FORMAT}
                    await self.ws.send_text(json.dumps(header))      # header, then its frame: nothing in between
                    await self.ws.send_bytes(pcm)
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
                if self.turn_task is not None and not self.turn_task.done():
                    self.state.finishing = True        # new connections: "busy, finishing previous turn"
                    self.gone = True
                    await asyncio.shield(self.turn_task)
            except Exception:  # noqa: BLE001  (_turn reports its own errors)
                pass
            finally:
                self.out.put_nowait(("stop",))
                try:
                    await sender
                except asyncio.CancelledError:         # the server itself is shutting down
                    sender.cancel()
                    raise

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
        self.state.detector.reset()                    # nothing left over from an earlier connection
        s = self.state.detector.s
        self.send({"type": "ready", "user_id": user_id, "mode": self.state.mode, "sample_rate": SAMPLE_RATE,
                   "format": PCM_FORMAT, "silence_ms": s.silence_ms, "max_turn_seconds": s.max_turn_seconds})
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
            if not self.busy:
                self._handle_events(self.state.detector.flush())
        elif kind == "hello":
            self.error("bad_message", "hello was already received on this connection")
        else:
            self.error("bad_message", f"unknown message type {kind!r} (expected end_of_audio or binary audio)")

    def _on_audio(self, data):
        if len(data) % 2:
            self.error("bad_audio", f"audio frames must be 16-bit PCM (an even byte count), got {len(data)} bytes")
            return
        if self.busy:                                  # no barge-in: never reaches the detector
            self.ignored_bytes += len(data)
            return
        self._handle_events(self.state.detector.feed(np.frombuffer(data, dtype="<i2")))

    def _handle_events(self, events):
        for ev in events:
            if ev.kind == "speech_start":
                self.send({"type": "speech_start", "t": round(ev.t, 3)})
            elif ev.kind == "turn_end":
                t_detected = time.perf_counter()       # same clock as run_turn's latency marks
                s = self.state.detector.s
                t_eos = live_agent_gpu.end_of_speech_time(ev, t_detected, s.preroll_ms, s.silence_ms)
                self.busy = True
                self.send({"type": "thinking", "duration": round(ev.duration, 3), "capped": bool(ev.capped)})
                self.turn_task = asyncio.create_task(self._turn(ev, t_eos))
                return                                 # the rest of this block is ignored like any audio while busy

    async def _turn(self, ev, t_end_of_speech=None):
        r = None
        try:
            run = partial(self.state.agent.run_turn, self.user_id, (ev.audio, SAMPLE_RATE), play=False,
                          on_audio=make_on_audio(self.loop, self.out), t_end_of_speech=t_end_of_speech)
            r = await self.loop.run_in_executor(self.state.executor, run)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.error("turn_failed", f"{type(e).__name__}: {e}")
        if r is not None:
            self.send(turn_result_message(r, ev.capped))     # after every audio item (queued before run_turn returned)
            if self.gone:
                print(f"server: client left mid-turn; turn finished, status {status_label(r)}", file=sys.stderr)
            if status_label(r) == "deleted" or r.get("status") == "refused":
                self.send({"type": "session_end", "reason": status_label(r)})
                self.close(CLOSE_NORMAL, "session ended")
                return
        self.state.detector.reset()
        self.busy = False
        self.send({"type": "listening"})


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
        state.executor.shutdown(wait=True)             # a turn in progress finishes before the process exits

    app = FastAPI(title="Emotion-aware voice agent (localhost)", lifespan=lifespan)
    app.state.server = state

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": state.mode, "busy": state.active or state.finishing,
                "finishing": state.finishing, "preset": (cfg or {}).get("preset")}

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
    args = ap.parse_args(argv)

    from device import load_config

    try:
        cfg = load_config(args.preset)
        host, port = resolve_bind(cfg, args.host, args.port, args.allow_remote)
    except ValueError as e:
        ap.error(str(e))
    try:
        detector = live_agent_gpu.build_vad_detector(args.preset)
    except (ValueError, ImportError, RuntimeError, OSError) as e:
        print(f"ERROR: VAD not available: {e}", file=sys.stderr)
        return 1
    if args.stub:
        consent = MemoryConsent()
        agent, mode = StubAgent(consent), "stub"
    else:
        try:
            cfg, agent = live_agent_gpu.build_live_agent(args.preset, play=False)
        except (ValueError, RuntimeError, OSError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        consent, mode = FileConsent(agent.consent_path), "real"
    app = create_app(agent, detector, consent, cfg, mode=mode, port=port)
    shown = f"[{host}]" if ":" in host else host
    print(f"server: {mode} mode, preset {cfg['preset']}, silence_ms {detector.s.silence_ms:.0f}")
    print(f"server: ws://{shown}:{port}/ws   health: http://{shown}:{port}/health   Ctrl+C stops")
    print(f"server: open http://{shown}:{port}/?user=YOUR_NAME in a browser")
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
