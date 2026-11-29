// app.js - Voice Companion page (step 5): consent screen, conversation screen, /ws protocol, UI state.
// Protocol: gpu/server.py docstring. Nothing is requested from the microphone until "Start talking".

import { AudioPairer, formatStrategy, isValidUserId } from "./protocol.js";
import { MicCapture, Player, int16ToFloat32 } from "./audio.js";

const RESUME_DELAY_MS = 300;     // after the reply stops playing, wait this long before mic frames are sent again

const $ = (id) => document.getElementById(id);
const user = new URLSearchParams(location.search).get("user");
const userOk = isValidUserId(user);

const s = {
  ws: null,
  ctx: null,
  mic: null,
  player: null,
  pairer: new AudioPairer(),
  phase: "connecting",   // the server's side: connecting | listening | thinking | speaking
  muted: false,
  gate: null,            // the RESUME_DELAY_MS timer after playback
  dropAudio: false,      // "Stop speaking" was pressed: ignore the rest of this turn's audio
  closing: false,        // we closed the socket ourselves
  ended: null,           // session_end reason, while the last reply finishes playing
  lastError: null,
  hint: null,
  capped: false,
  userBubble: null,
  agentBubble: null,
  status: "",
};

// ---------------------------------------------------------------- screens

function showScreen(name) {
  for (const id of ["screen-consent", "screen-talk", "screen-notice"]) $(id).hidden = id !== `screen-${name}`;
  window.scrollTo(0, 0);
}

function showConsent() {
  $("agree").checked = false;
  $("start").disabled = true;
  showScreen("consent");
  $("agree").focus();
}

function showNotice(title, text, actions) {
  $("notice-title").textContent = title;
  $("notice-text").textContent = text;
  const box = $("notice-actions");
  box.replaceChildren();
  actions.forEach((a, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `btn ${i === 0 ? "btn-primary" : "btn-ghost"}`;
    b.textContent = a.label;
    b.addEventListener("click", a.action);
    box.append(b);
  });
  showScreen("notice");
  (box.firstElementChild || $("notice-title")).focus();
}

const BACK = { label: "Back to start", action: () => showConsent() };

// ---------------------------------------------------------------- consent screen

function initConsent() {
  if (!userOk) {
    const err = $("user-error");
    const example = `${location.origin}${location.pathname}?user=yourname`;
    err.replaceChildren(
      document.createTextNode("Add your name to the address to start, for example "),
      Object.assign(document.createElement("code"), { textContent: example }),
      document.createTextNode(". Use letters, digits, '_', '.' or '-', starting with a letter or digit."),
    );
    err.hidden = false;
  }
  $("agree").addEventListener("change", () => { $("start").disabled = !($("agree").checked && userOk); });
  $("start").addEventListener("click", start);
  $("decline").addEventListener("click", () =>
    showNotice("No problem", "Nothing was recorded and the microphone was never turned on. You can close this page.",
      [BACK]));
}

// ---------------------------------------------------------------- start / stop

async function start() {
  if (!userOk) return;
  $("start").disabled = true;
  try {
    s.ctx = new AudioContext();           // created on the click: browsers only allow audio after a gesture
    await s.ctx.resume();
    s.mic = new MicCapture(s.ctx, onFrame);
    await s.mic.start();                  // the browser's microphone prompt appears here, not before
  } catch (e) {
    teardown();
    showNotice("The microphone is not available", micErrorText(e), [BACK]);
    return;
  }
  s.player = new Player(s.ctx, onPlaybackIdle);
  resetConversation();
  $("signed-in").textContent = `Signed in as ${user}`;
  showScreen("talk");
  connect();
}

function micErrorText(e) {
  const name = e && e.name;
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Microphone access was blocked. Allow the microphone for this page in the browser's address bar, then try again.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No microphone was found. Plug one in or pick one in your system settings, then try again.";
  }
  return `The microphone could not be started (${name || "error"}: ${(e && e.message) || e}).`;
}

function teardown() {
  clearTimeout(s.gate);
  s.gate = null;
  if (s.ws) {
    s.closing = true;
    try { s.ws.close(1000, "conversation ended"); } catch (e) { /* already closed */ }
    s.ws = null;
  }
  if (s.player) s.player.onIdle = null;
  if (s.player) s.player.stop();
  if (s.mic) s.mic.stop();
  if (s.ctx) s.ctx.close().catch(() => {});
  s.player = s.mic = s.ctx = null;
  s.ended = null;
}

function endConversation() {
  teardown();
  showConsent();
}

// ---------------------------------------------------------------- the socket

function connect() {
  s.closing = false;
  s.lastError = null;
  s.pairer.reset();
  s.phase = "connecting";
  render();
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${scheme}://${location.host}/ws`);   // same host: the Origin check accepts it
  ws.binaryType = "arraybuffer";
  s.ws = ws;
  ws.onopen = () => ws.send(JSON.stringify({ type: "hello", user_id: user, consent: true }));
  ws.onmessage = (ev) => { if (ws === s.ws) onMessage(ev.data); };
  ws.onclose = (ev) => { if (ws === s.ws) onClose(ev); };
}

function onFrame(buf) {
  if (canSend()) s.ws.send(buf);
}

function canSend() {
  return Boolean(s.ws && s.ws.readyState === WebSocket.OPEN && !s.muted && s.phase === "listening" && !s.ended
    && s.player && !s.player.playing && s.gate === null);
}

function onMessage(data) {
  if (typeof data !== "string") {
    const r = s.pairer.binary(data);
    if (!r.ok) { console.warn("audio:", r.error); return; }
    onAudio(r.header, r.data);
    return;
  }
  let m;
  try { m = JSON.parse(data); } catch (e) { console.warn("not JSON:", data); return; }
  const problem = s.pairer.text(m);
  if (problem) console.warn("audio:", problem);

  switch (m.type) {
    case "audio":
      return;                                  // its frame comes next
    case "ready":
      $("signed-in").textContent = `Signed in as ${m.user_id}`;
      break;
    case "listening":
      s.phase = "listening";
      s.hint = null;
      break;
    case "speech_start":
      s.hint = "I'm hearing you…";
      break;
    case "thinking":
      s.phase = "thinking";
      s.hint = null;
      s.capped = Boolean(m.capped);
      s.pairer.newTurn();
      s.userBubble = addBubble("user", "…", true);
      break;
    case "speaking":
      s.phase = "speaking";
      break;
    case "turn_result":
      finishTurn(m);
      break;
    case "session_end":
      endSession(m.reason);
      return;
    case "error":
      onError(m);
      break;
    default:
      console.warn("unknown message", m);
  }
  render();
}

function onAudio(header, buf) {
  if (s.dropAudio || !s.player) return;
  s.player.enqueue(int16ToFloat32(buf), header.sample_rate);
  if (!s.agentBubble) s.agentBubble = addBubble("agent", "");
  if (header.text) setBubble(s.agentBubble, `${s.agentBubble.textContent} ${header.text}`.trim());
  render();
}

function finishTurn(m) {
  const showUser = typeof m.transcript === "string" && m.transcript.trim() && m.status !== "repeat";
  if (s.userBubble) {
    if (showUser) setBubble(s.userBubble, m.transcript); else s.userBubble.remove();
  } else if (showUser) {
    addBubble("user", m.transcript);
  }
  if (typeof m.reply === "string" && m.reply.trim()) {
    if (!s.agentBubble) s.agentBubble = addBubble("agent", "");
    setBubble(s.agentBubble, m.reply);        // the full reply is the reference text
  }
  s.userBubble = s.agentBubble = null;
  s.dropAudio = false;
  updatePanel(m);
  refreshEmpty();
}

function onError(m) {
  s.lastError = m;
  if (m.code === "turn_failed") {
    if (s.userBubble) { s.userBubble.remove(); s.userBubble = null; }
    addBubble("agent", "Sorry, something went wrong on my side. Please say that again.");
    s.agentBubble = null;
  } else if (m.code === "bad_audio" || m.code === "bad_message") {
    console.warn("server:", m.message);
  }
  // busy / origin_refused / consent_required / hello problems: the server closes next (onClose shows why)
}

function endSession(reason) {
  s.ended = reason || "ended";
  s.closing = true;
  if (s.mic) s.mic.stop();
  render();
  if (!s.player || !s.player.playing) finishEnd();   // else after the last words have played (onPlaybackIdle)
}

function finishEnd() {
  const reason = s.ended;
  teardown();
  if (reason === "deleted") {
    showNotice("Your data was deleted", "Everything stored about you has been removed and the conversation has ended.",
      [BACK]);
  } else if (reason === "refused") {
    showNotice("Consent is needed", "The conversation ended because there is no consent on record. Start again to give it.",
      [BACK]);
  } else {
    showNotice("The conversation has ended", "", [BACK]);
  }
}

function onClose(ev) {
  s.ws = null;
  if (s.closing) return;                 // we ended it, or session_end is finishing it
  const err = s.lastError;
  teardown();
  if (ev.code === 1013 || (err && err.code === "busy")) {
    const retry = !err || err.retry;
    showNotice("The companion is busy",
      retry ? "It is finishing another conversation. Please try again in a moment."
            : "Another conversation is open (maybe in another tab). Close it, then try again.",
      [{ label: "Try again", action: start }, BACK]);
    return;
  }
  if (ev.code === 1008 || err) {
    const text = {
      origin_refused: "This page is not allowed to talk to the companion. Open it from the address the server prints.",
      consent_required: "The companion needs your consent before it can listen.",
      bad_hello: "Your name in the address is not valid. Use letters, digits, '_', '.' or '-'.",
    }[err && err.code] || (err && err.message) || ev.reason || "The server refused the connection.";
    showNotice("Could not start the conversation", text, [BACK]);
    return;
  }
  showNotice("Connection lost", "The connection to the companion was interrupted.",
    [{ label: "Reconnect", action: start }, BACK]);
}

// ---------------------------------------------------------------- playback, mute, stop

function onPlaybackIdle() {
  if (s.ended) { finishEnd(); return; }
  clearTimeout(s.gate);
  s.gate = setTimeout(() => { s.gate = null; render(); }, RESUME_DELAY_MS);   // let the room go quiet
  render();
}

function stopSpeaking() {
  if (!s.player || !s.player.playing) return;
  s.dropAudio = s.phase !== "listening";     // the server may still be producing this turn's audio
  s.player.stop();                            // -> onPlaybackIdle -> the 300 ms pause, then listening
}

function toggleMute() {
  s.muted = !s.muted;
  const b = $("mute");
  b.setAttribute("aria-pressed", String(s.muted));
  const label = s.muted ? "Unmute microphone" : "Mute microphone";
  b.setAttribute("aria-label", label);
  b.title = label;
  render();
}

// ---------------------------------------------------------------- rendering

function render() {
  const playing = Boolean(s.player && s.player.playing);
  let mode, status, hint;
  if (s.phase === "connecting") {
    mode = "thinking"; status = "Connecting"; hint = "One moment…";
  } else if (playing || (s.phase === "speaking" && !s.dropAudio) || s.gate !== null || s.ended) {
    mode = "speaking"; status = "Speaking"; hint = s.ended ? "Saying goodbye…" : "You can stop me at any time.";
  } else if (s.phase === "thinking" || s.phase === "speaking") {
    mode = "thinking"; status = "Thinking";
    hint = s.capped ? "That was a long turn, so I listened to the first part." : "Give me a moment…";
  } else {
    mode = "listening"; status = "Listening";
    hint = s.muted ? "Your microphone is muted." : (s.hint || "Go ahead, I'm listening.");
  }
  $("orb").dataset.mode = mode;
  if (s.status !== status) { $("status").textContent = status; s.status = status; }
  $("hint").textContent = hint;
  $("stop-speaking").disabled = !playing;
}

function addBubble(who, text, pending = false) {
  const p = document.createElement("p");
  p.className = `bubble ${who}${pending ? " pending" : ""}`;
  p.textContent = text;
  $("transcript").append(p);
  refreshEmpty();
  p.scrollIntoView({ block: "nearest" });
  return p;
}

function setBubble(el, text) {
  el.textContent = text;
  el.classList.remove("pending");
  el.scrollIntoView({ block: "nearest" });
}

function refreshEmpty() {
  $("transcript-empty").hidden = $("transcript").querySelector(".bubble") !== null;
}

function resetConversation() {
  for (const b of $("transcript").querySelectorAll(".bubble")) b.remove();
  refreshEmpty();
  Object.assign(s, { phase: "connecting", muted: false, dropAudio: false, ended: null, hint: null, capped: false,
                     userBubble: null, agentBubble: null, status: "" });
  $("mute").setAttribute("aria-pressed", "false");
  $("mute").setAttribute("aria-label", "Mute microphone");
  updatePanel({});
}

// The panel shows only what turn_result carries; anything missing is "n/a" (mood, confidence, abstained and
// memories are not sent yet: step 8).
function updatePanel(m) {
  const chip = $("why-strategy");
  const strategy = m.crisis === true ? "Safety" : formatStrategy(m.strategy);
  chip.textContent = strategy || "n/a";
  chip.classList.toggle("chip-empty", !strategy);

  // confidence / abstained / retrieved_memories: run_turn's own field names, shown if the server ever sends them.
  meter("why-conf", "Emotion confidence", typeof m.confidence === "number" ? m.confidence : null);
  meter("why-mood", "Mood", null);            // no mood value in the protocol yet (step 8 decides what it shows)
  $("why-abstained").textContent = typeof m.abstained === "boolean" ? (m.abstained ? "Yes" : "No") : "n/a";

  const list = $("why-memories");
  list.replaceChildren();
  const memories = Array.isArray(m.retrieved_memories) ? m.retrieved_memories : null;
  if (!memories || !memories.length) {
    list.append(Object.assign(document.createElement("li"), { className: "muted", textContent: memories ? "None" : "n/a" }));
  } else {
    for (const mem of memories) {
      const text = typeof mem === "string" ? mem : (mem && (mem.fact || mem.text)) || JSON.stringify(mem);
      list.append(Object.assign(document.createElement("li"), { textContent: text }));
    }
  }
}

function meter(id, label, value) {
  const ok = typeof value === "number" && Number.isFinite(value);
  const pct = ok ? Math.round(Math.max(0, Math.min(1, value)) * 100) : 0;
  $(`${id}-fill`).style.width = `${pct}%`;
  $(id).textContent = ok ? `${pct}%` : "n/a";
  $(`${id}-meter`).setAttribute("aria-label", `${label}: ${ok ? `${pct}%` : "n/a"}`);
}

// ---------------------------------------------------------------- wire up

initConsent();
$("mute").addEventListener("click", toggleMute);
$("stop-speaking").addEventListener("click", stopSpeaking);
$("end").addEventListener("click", endConversation);
window.addEventListener("pagehide", () => { if (s.ws || s.mic) teardown(); });
