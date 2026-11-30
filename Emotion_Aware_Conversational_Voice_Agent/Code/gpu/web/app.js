// app.js - Voice Companion page (step 5; barge-in, Stop and turn timeout: step 7; memory page, delete all and the
// debug panel: step 8): consent screen, conversation screen, /ws protocol, UI state. Protocol: gpu/server.py
// docstring. Nothing is requested from the microphone until "Start talking".
//
// Turns are matched by the connection's turn number (turn_id in thinking / audio / interrupted / turn_final /
// playback). turn_result.turn_id is the agent's log id only: turn_results come in turn order, so each one belongs to
// the oldest turn still waiting for it (a timed-out turn gets none).

import { AudioPairer, MEMORY_NOTE, NA, canSendFrame, debugView, deletedNoticeText, finalBubbleText, isValidUserId,
  memoriesModel, parseReady, playbackReport } from "./protocol.js";
import { MicCapture, Player, int16ToFloat32 } from "./audio.js";

const RESUME_DELAY_MS = 300;     // barge-in off only: after the reply stops playing, wait this long before mic frames
                                 // are sent again (with barge-in on, frames flow all the time)
const TIP = "For demos, use headphones and Chrome or Edge, so I don't hear my own voice.";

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
  gate: null,            // the RESUME_DELAY_MS timer after playback (barge-in off)
  closing: false,        // we closed the socket ourselves
  ended: null,           // session_end reason, while the last reply finishes playing
  lastError: null,
  hint: null,
  capped: false,
  status: "",
  bargeIn: false,        // ready.barge_in: mic frames flow while the reply plays
  reports: false,        // the server understands playback / stop_speaking (step 7)
  turns: new Map(),      // turn number -> {userBubble, agentBubble, resultIn, finalIn, reported, hadAudio, timedOut}
  awaiting: [],          // turn numbers waiting for their turn_result, oldest first
  turnId: null,          // the turn the server is working on (thinking.turn_id)
  localTurn: 0,          // numbering for an older server that sends no turn_id
  dropTurns: new Set(),  // turns whose remaining audio is ignored (Stop pressed, or interrupted)
  features: [],          // ready.features: "memories", "delete_all", "debug" (step 8)
  paused: false,         // a memory / delete-all dialog is open: the mic sends nothing
  deleting: false,       // delete_all was sent: waiting for data_deleted + session_end
  deletedCounts: null,   // data_deleted, for the "Your data was deleted" notice
  memoryNote: null,      // "That fact was already gone." for the next memories list
};

const FEATURE_BUTTONS = [["open-memories", "memories"], ["open-delete-all", "delete_all"]];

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
  for (const id of ["memories-dialog", "delete-dialog"]) if ($(id).open) $(id).close();
  s.paused = false;
  s.features = [];
  setFeatureButtons();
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
  ws.onopen = () => {
    const hello = { type: "hello", user_id: user, consent: true };
    const ec = s.mic ? s.mic.echoCancellation : null;   // what the browser really applied to the mic track
    if (typeof ec === "boolean") hello.echo_cancellation = ec;
    ws.send(JSON.stringify(hello));
  };
  ws.onmessage = (ev) => { if (ws === s.ws) onMessage(ev.data); };
  ws.onclose = (ev) => { if (ws === s.ws) onClose(ev); };
}

function send(msg) {
  if (s.ws && s.ws.readyState === WebSocket.OPEN) s.ws.send(JSON.stringify(msg));
}

function onFrame(buf) {
  if (canSend()) s.ws.send(buf);
}

function canSend() {
  return canSendFrame({
    open: Boolean(s.ws && s.ws.readyState === WebSocket.OPEN), muted: s.muted, ended: Boolean(s.ended),
    paused: s.paused, bargeIn: s.bargeIn, phase: s.phase, playing: Boolean(s.player && s.player.playing), gate: s.gate,
  });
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
      onReady(m);
      break;
    case "listening":
      s.phase = "listening";
      s.hint = null;
      break;
    case "speech_start":
      s.hint = "I'm hearing you…";
      break;
    case "thinking":
      onThinking(m);
      break;
    case "speaking":
      s.phase = "speaking";
      break;
    case "turn_result":
      finishTurn(m);
      break;
    case "interrupted":
      onInterrupted(m);
      break;
    case "turn_final":
      onTurnFinal(m);
      break;
    case "memories":
      renderMemories(m.facts);
      break;
    case "memory_deleted":
      s.memoryNote = m.deleted === true ? null : "That fact was already gone.";   // shown with the fresh list
      break;
    case "data_deleted":
      s.deletedCounts = m;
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

function onReady(m) {
  $("signed-in").textContent = `Signed in as ${m.user_id}`;
  const r = parseReady(m);
  s.bargeIn = r.bargeIn;
  s.reports = r.reports;
  s.features = Array.isArray(m.features) ? m.features.filter((f) => typeof f === "string") : [];
  setFeatureButtons();
  if (r.note) $("tip").textContent = `Interrupting me by voice is off (${r.note}). ${TIP}`;
  else if (r.bargeIn) $("tip").textContent = `You can interrupt me by talking. ${TIP}`;
  else $("tip").textContent = TIP;
}

function onThinking(m) {
  s.phase = "thinking";
  s.hint = null;
  s.capped = Boolean(m.capped);
  s.pairer.newTurn();
  const n = Number.isInteger(m.turn_id) ? m.turn_id : ++s.localTurn;
  s.turnId = n;
  s.turns.set(n, { userBubble: addBubble("user", "…", true), agentBubble: null, resultIn: false, finalIn: false,
                   reported: false, hadAudio: false, timedOut: false });
  s.awaiting.push(n);
}

function onAudio(header, buf) {
  const n = Number.isInteger(header.turn_id) ? header.turn_id : s.turnId;
  if (s.dropTurns.has(n) || !s.player) return;
  s.player.enqueue(int16ToFloat32(buf), header.sample_rate, { seq: header.seq, turnId: n });
  const t = s.turns.get(n);
  if (t) {
    t.hadAudio = true;
    if (!t.agentBubble) t.agentBubble = addBubble("agent", "");
    if (header.text) setBubble(t.agentBubble, `${t.agentBubble.textContent} ${header.text}`.trim());
  }
  render();
}

function finishTurn(m) {
  const n = s.awaiting.shift();
  const t = n === undefined ? null : s.turns.get(n);
  const showUser = typeof m.transcript === "string" && m.transcript.trim() && m.status !== "repeat";
  if (t && t.userBubble) {
    if (showUser) setBubble(t.userBubble, m.transcript); else t.userBubble.remove();
    t.userBubble = null;
  } else if (showUser) {
    addBubble("user", m.transcript);
  }
  // the reply as generated; for a cut reply turn_final shows what was actually heard
  if (t && !s.dropTurns.has(n) && typeof m.reply === "string" && m.reply.trim()) {
    if (!t.agentBubble) t.agentBubble = addBubble("agent", "");
    setBubble(t.agentBubble, m.reply);
  }
  if (t) {
    t.resultIn = true;
    maybeReportDone(n);
    if (t.finalIn || !s.reports) s.turns.delete(n);     // an older server sends no turn_final
  }
  updatePanel(m);
  refreshEmpty();
}

function onInterrupted(m) {
  const n = m.turn_id;
  s.dropTurns.add(n);                                      // nothing more of this reply is played
  let progress = null;
  if (s.player && s.player.turnId === n) progress = s.player.stop();   // silence at once; how much was heard
  const t = s.turns.get(n);
  if (t && !t.reported && s.reports && Number.isInteger(n)) {
    t.reported = true;
    send(playbackReport(n, "interrupted", progress || { heardSeq: null, heardSeconds: 0 }));
  }
  if (m.reason === "timeout" && t) {
    t.timedOut = true;
    s.awaiting = s.awaiting.filter((x) => x !== n);       // a timed-out turn gets no turn_result
    if (t.userBubble) { t.userBubble.remove(); t.userBubble = null; }
  }
  s.phase = "listening";                                   // barge-in: the server is already hearing the new speech
  s.hint = m.reason === "barge_in" ? "I'm hearing you…" : null;
}

function onTurnFinal(m) {
  const t = s.turns.get(m.turn_id);
  if (!t) return;
  t.finalIn = true;
  const text = finalBubbleText(m);
  const hasReply = typeof m.reply === "string" && m.reply.trim();
  if (text !== null && (t.agentBubble || hasReply)) {
    if (!t.agentBubble) t.agentBubble = addBubble("agent", "");
    setBubble(t.agentBubble, text);                      // only what was heard ("…" when it was cut)
  }
  if (t.resultIn || t.timedOut) s.turns.delete(m.turn_id);
}

function onError(m) {
  s.lastError = m;
  if (m.code === "turn_failed") {
    const n = s.awaiting.shift();
    const t = n === undefined ? null : s.turns.get(n);
    if (t && t.userBubble) t.userBubble.remove();
    if (n !== undefined) s.turns.delete(n);
    addBubble("agent", "Sorry, something went wrong on my side. Please say that again.");
  } else if (m.code === "turn_timeout") {
    addBubble("agent", "That took me too long, so I stopped. Please say that again.");
    s.hint = "Go ahead, I'm listening.";
  } else if (m.code === "memory_failed") {
    $("memories-status").textContent = "The memory store did not answer. Please try again.";
    for (const b of $("memories-list").querySelectorAll("button")) b.disabled = false;
  } else if (m.code === "delete_failed") {
    s.deleting = false;
    $("delete-confirm").disabled = $("delete-cancel").disabled = false;
    $("delete-confirm").textContent = "Delete everything";
    addBubble("agent", "Deleting your data failed, so nothing was removed. Please try again.");
  } else if (m.code === "bad_audio" || m.code === "bad_message") {
    console.warn("server:", m.message);
  }
  // agent_stuck / busy / origin_refused / consent_required / hello problems: the server closes next (onClose)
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
  const counts = s.deletedCounts;          // data_deleted (button or spoken "delete all my data"), if sent
  teardown();
  if (reason === "deleted") {
    showNotice("Your data was deleted", deletedNoticeText(counts), [BACK]);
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
  if (err && err.code === "agent_stuck") {
    showNotice("The companion has stopped responding",
      "Its worker did not stop after a cancel. Restart the server, then open this page again.", [BACK]);
    return;
  }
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

// reason "ended": the queue ran dry (maybe only a gap before the next sentence); "stopped": stop() was called.
function onPlaybackIdle(reason, progress) {
  if (s.ended) { finishEnd(); return; }
  if (reason === "ended" && progress) maybeReportDone(progress.turnId);
  if (!s.bargeIn) {
    clearTimeout(s.gate);
    s.gate = setTimeout(() => { s.gate = null; render(); }, RESUME_DELAY_MS);   // let the room go quiet
  }
  render();
}

// "done" once the whole reply has played: its turn_result is in (no more audio can come) and nothing is playing.
function maybeReportDone(n) {
  const t = s.turns.get(n);
  if (!t || t.reported || !t.resultIn || !t.hadAudio || !s.player || s.player.playing || s.player.turnId !== n) return;
  t.reported = true;
  if (s.reports && Number.isInteger(n)) send(playbackReport(n, "done", s.player.progress()));
}

function stopSpeaking() {
  if (!s.player || !s.player.playing) return;
  const n = s.player.turnId;
  s.dropTurns.add(n);                         // the server may still be producing this turn's audio
  const progress = s.player.stop();           // -> onPlaybackIdle (barge-in off: the 300 ms pause, then listening)
  if (s.reports && Number.isInteger(n)) {
    send({ type: "stop_speaking" });          // the server cuts the reply (a crisis reply too) ...
    const t = s.turns.get(n);
    if (t && !t.reported) {
      t.reported = true;
      send(playbackReport(n, "stopped", progress));   // ... and logs only what was heard
    }
  }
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
  const speakingTurn = s.phase === "speaking" && !s.dropTurns.has(s.turnId);
  let mode, status, hint;
  if (s.phase === "connecting") {
    mode = "thinking"; status = "Connecting"; hint = "One moment…";
  } else if (playing || speakingTurn || s.gate !== null || s.ended) {
    mode = "speaking"; status = "Speaking";
    hint = s.ended ? "Saying goodbye…" : s.bargeIn ? "Talk any time to interrupt me." : "You can stop me at any time.";
  } else if (s.phase === "thinking" || s.phase === "speaking") {
    mode = "thinking"; status = "Thinking";
    hint = s.capped ? "That was a long turn, so I listened to the first part." : "Give me a moment…";
  } else {
    mode = "listening"; status = "Listening";
    hint = s.muted ? "Your microphone is muted." : (s.hint || "Go ahead, I'm listening.");
  }
  if (s.paused) hint = "Mic paused";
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
  Object.assign(s, { phase: "connecting", muted: false, ended: null, hint: null, capped: false, status: "",
                     bargeIn: false, reports: false, turns: new Map(), awaiting: [], turnId: null, localTurn: 0,
                     dropTurns: new Set(), features: [], paused: false, deleting: false, deletedCounts: null });
  setFeatureButtons();
  $("mute").setAttribute("aria-pressed", "false");
  $("mute").setAttribute("aria-label", "Mute microphone");
  $("tip").textContent = TIP;
  updatePanel({});
}

// The "Why did it answer this way?" panel, from turn_result.debug (step 8), on every turn_result. debugView turns every
// value the server did not have into "n/a" (a crisis turn shows the crisis override instead of a reason).
function updatePanel(m) {
  const v = debugView(m.debug, m);
  const chip = $("why-strategy");
  chip.textContent = v.strategy;
  chip.classList.toggle("chip-empty", v.strategy === NA);
  chip.classList.toggle("chip-crisis", v.crisis);
  $("why-reason").textContent = v.reason;
  $("why-reason").classList.toggle("crisis", v.crisis);
  meter("why-conf", "Emotion confidence", v.confidence);
  for (const bar of v.mood) meter(`why-mood-${bar.name}`, `Mood ${bar.name}`, bar);
  $("why-mood-target").textContent = v.moodTarget;
  $("why-abstained").textContent = v.abstained;

  const list = $("why-memories");
  list.replaceChildren();
  if (v.memories === null || !v.memories.length) {
    list.append(Object.assign(document.createElement("li"), { className: "muted", textContent: v.memoriesText || NA }));
  } else {
    for (const mem of v.memories) {
      const li = Object.assign(document.createElement("li"), { textContent: mem.fact });
      li.append(Object.assign(document.createElement("span"), { className: "similarity",
                                                                textContent: `similarity ${mem.similarity}` }));
      list.append(li);
    }
  }
}

// value: {pct (0-100) or null, text ("42%" or "n/a")}. n/a leaves the bar empty: no made-up number.
function meter(id, label, value) {
  $(`${id}-fill`).style.width = `${value.pct === null ? 0 : value.pct}%`;
  $(id).textContent = value.text;
  $(`${id}-meter`).setAttribute("aria-label", `${label}: ${value.text}`);
}

// ---------------------------------------------------------------- step 8: memory page and delete all

function setFeatureButtons() {
  for (const [id, feature] of FEATURE_BUTTONS) {
    const on = s.features.includes(feature);
    $(id).disabled = !on;
    $(id).title = on ? "" : "Not available on this server";
  }
}

function pauseForDialog() {
  s.paused = $("memories-dialog").open || $("delete-dialog").open;   // the mic sends nothing while one is open
  render();
}

function openMemories() {
  if (!s.features.includes("memories") || !s.ws) return;
  renderMemories(null);
  $("memories-note").textContent = MEMORY_NOTE;
  $("memories-dialog").showModal();
  pauseForDialog();
  send({ type: "list_memories" });                    // refreshed every time the dialog opens
}

function renderMemories(facts) {
  const list = $("memories-list");
  list.replaceChildren();
  if (facts === null) { $("memories-status").textContent = "Loading…"; return; }
  const model = memoriesModel(facts);
  $("memories-status").textContent = [s.memoryNote, model.empty ? model.emptyText : ""].filter(Boolean).join(" ");
  s.memoryNote = null;
  for (const item of model.items) {
    const li = Object.assign(document.createElement("li"), { className: "memory-item" });
    li.append(Object.assign(document.createElement("span"), { className: "memory-fact", textContent: item.fact }));
    const del = Object.assign(document.createElement("button"),
      { type: "button", className: "btn btn-ghost", textContent: "Delete" });
    del.setAttribute("aria-label", `Delete: ${item.fact}`);
    del.addEventListener("click", () => {
      del.disabled = true;
      send({ type: "delete_memory", memory_id: item.id });   // memory_deleted, then a fresh memories list
    });
    li.append(del);
    list.append(li);
  }
}

function openDeleteAll() {
  if (!s.features.includes("delete_all") || !s.ws) return;
  $("delete-confirm").disabled = $("delete-cancel").disabled = false;
  $("delete-confirm").textContent = "Delete everything";
  $("delete-dialog").showModal();
  pauseForDialog();
}

function confirmDeleteAll() {
  if (s.deleting) return;
  s.deleting = true;
  $("delete-confirm").disabled = $("delete-cancel").disabled = true;
  $("delete-confirm").textContent = "Deleting…";
  send({ type: "delete_all", confirm: true });         // data_deleted, session_end "deleted", then the notice
}

// ---------------------------------------------------------------- wire up

initConsent();
$("mute").addEventListener("click", toggleMute);
$("open-memories").addEventListener("click", openMemories);
$("open-delete-all").addEventListener("click", openDeleteAll);
$("memories-close").addEventListener("click", () => $("memories-dialog").close());
$("delete-cancel").addEventListener("click", () => $("delete-dialog").close());
$("delete-confirm").addEventListener("click", confirmDeleteAll);
for (const id of ["memories-dialog", "delete-dialog"]) $(id).addEventListener("close", pauseForDialog);   // resume
$("delete-dialog").addEventListener("cancel", (ev) => { if (s.deleting) ev.preventDefault(); });   // Esc mid-delete
$("stop-speaking").addEventListener("click", stopSpeaking);
$("end").addEventListener("click", endConversation);
window.addEventListener("pagehide", () => { if (s.ws || s.mic) teardown(); });
