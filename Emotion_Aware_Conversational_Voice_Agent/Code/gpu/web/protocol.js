// protocol.js - pure helpers for the /ws protocol (no DOM, no Web Audio: unit-tested with node, tests/web/).

// Same rule as live_agent_gpu.USER_ID_RE (the server checks it too): it becomes part of a log file name.
export const USER_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;

export function isValidUserId(userId) {
  return typeof userId === "string" && USER_ID_RE.test(userId);
}

// Pairs each JSON "audio" header with the binary frame that must come right after it, and checks that the
// sequence numbers of a turn go 0, 1, 2, ... The server never sends anything in between; if something does,
// it is reported (console) and the frame is dropped rather than played out of order.
export class AudioPairer {
  constructor() {
    this.reset();
  }

  reset() {
    this.expect = null;      // the header waiting for its frame
    this.nextSeq = 0;
  }

  newTurn() {
    this.nextSeq = 0;
  }

  // Every JSON message goes through here. Returns a problem description, or null.
  text(msg) {
    let problem = null;
    if (this.expect) {
      problem = `${msg && msg.type} arrived before the audio frame of seq ${this.expect.seq}`;
      this.expect = null;
    }
    if (msg && msg.type === "audio") {
      if (msg.seq !== this.nextSeq) {
        problem = problem || `audio seq ${msg.seq}, expected ${this.nextSeq}`;
      }
      this.nextSeq = msg.seq + 1;
      this.expect = msg;
    }
    return problem;
  }

  // Every binary message goes through here. {ok: true, header, data} or {ok: false, error}.
  binary(buf) {
    const header = this.expect;
    this.expect = null;
    if (!header) {
      return { ok: false, error: `binary frame of ${buf.byteLength} bytes without an audio header` };
    }
    if (buf.byteLength !== header.byte_length) {
      return { ok: false, error: `seq ${header.seq}: frame is ${buf.byteLength} bytes, header said ${header.byte_length}` };
    }
    return { ok: true, header, data: buf };
  }
}

// ---------------------------------------------------------------- step 7: barge-in

// What the page needs out of the ready message. An older server sends no barge_in: the page keeps the old mic gate.
export function parseReady(m) {
  const known = Boolean(m) && typeof m.barge_in === "boolean";
  return {
    bargeIn: known && m.barge_in === true,
    reports: known,                                   // this server understands playback / stop_speaking
    note: (known && typeof m.barge_in_note === "string" && m.barge_in_note) || null,
    turnTimeoutSeconds: m && typeof m.turn_timeout_seconds === "number" ? m.turn_timeout_seconds : null,
  };
}

// The mic gate: may this 32 ms frame be sent? With barge-in on, frames flow all the time (also while the reply plays:
// that is how the server hears an interruption; it ignores them while it is thinking). With barge-in off (or an
// older server): only while listening, nothing playing, and after the short pause that follows playback (gate).
// paused (step 8): a memory / delete-all dialog is open, so nothing reaches the detector until it closes.
export function canSendFrame({ open, muted, ended, paused = false, bargeIn, phase, playing, gate }) {
  if (!open || muted || ended || paused) return false;
  if (bargeIn) return true;
  return phase === "listening" && !playing && gate === null;
}

// The playback report for turn turnId (the connection's turn number). state: "done" | "interrupted" | "stopped".
export function playbackReport(turnId, state, progress) {
  return {
    type: "playback",
    turn_id: turnId,
    state,
    heard_seq: progress && Number.isInteger(progress.heardSeq) ? progress.heardSeq : null,
    heard_seconds: progress && Number.isFinite(progress.heardSeconds) ? Math.round(progress.heardSeconds * 1000) / 1000 : null,
  };
}

// The agent bubble once turn_final says what was heard: the heard text, with "…" when the reply was cut.
// null = leave the bubble as it is (nothing to show).
export function finalBubbleText(final) {
  if (!final) return null;
  const reply = typeof final.reply === "string" ? final.reply.trim() : "";
  if (final.interrupted) return reply ? `${reply} …` : "…";
  return reply || null;
}

// ---------------------------------------------------------------- step 8: debug panel, memory page, delete all

export const NA = "n/a";
export const CRISIS_LABEL = "Crisis override: fixed safe reply; emotion, mood, memory and LLM skipped";
export const MOOD_CLASSES = ["neutral", "happy", "angry", "sad"];
export const NO_MEMORIES_TEXT = "I don't remember anything about you yet.";
export const MEMORY_NOTE = "Deleting a fact removes it from memory. Earlier lines in this session's log may still "
  + "contain it until you use Delete all my data, and the current conversation may still contain what you said.";

const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const pct = (x) => (isNum(x) ? Math.round(Math.max(0, Math.min(1, x)) * 100) : null);

// What the "Why did it answer this way?" panel shows for one turn_result. debug: turn_result.debug (null from an
// older server). Every value the server sent as null (or did not send) becomes "n/a": no "No", no number, no 0%.
export function debugView(debug, turnResult = {}) {
  const d = debug && typeof debug === "object" ? debug : {};
  const crisis = d.crisis === true || (!debug && turnResult.crisis === true);
  const strategy = typeof d.strategy === "string" ? d.strategy : (debug ? null : turnResult.strategy);
  const conf = pct(d.confidence);
  const scores = d.mood_scores && typeof d.mood_scores === "object" ? d.mood_scores : null;
  const retrieved = Array.isArray(d.retrieved) ? d.retrieved : null;
  return {
    crisis,
    strategy: crisis ? "Safety" : (formatStrategy(strategy) || NA),
    reason: crisis ? CRISIS_LABEL : (typeof d.reason === "string" && d.reason.trim() ? d.reason.trim() : NA),
    abstained: typeof d.abstained === "boolean" ? (d.abstained ? "Yes" : "No") : NA,
    confidence: { pct: conf, text: conf === null ? NA : `${conf}%` },
    mood: MOOD_CLASSES.map((name) => {
      const p = scores ? pct(scores[name]) : null;
      return { name, pct: p, text: p === null ? NA : `${p}%` };
    }),
    moodTarget: typeof d.mood_target === "string" && d.mood_target ? formatStrategy(d.mood_target) : NA,
    memories: retrieved === null ? null : retrieved
      .filter((m) => m && typeof m.fact === "string" && m.fact.trim())
      .map((m) => ({ fact: m.fact, similarity: isNum(m.similarity) ? m.similarity.toFixed(2) : NA })),
    memoriesText: retrieved === null ? NA : (retrieved.length ? null : "None"),
  };
}

// The "What I remember" list from a memories message: newest first, only well-formed facts.
export function memoriesModel(facts) {
  const items = (Array.isArray(facts) ? facts : [])
    .filter((f) => f && typeof f.memory_id === "string" && f.memory_id && typeof f.fact === "string" && f.fact.trim())
    .map((f) => ({ id: f.memory_id, fact: f.fact.trim(), timestamp: typeof f.timestamp === "string" ? f.timestamp : "" }))
    .sort((a, b) => (a.timestamp < b.timestamp ? 1 : a.timestamp > b.timestamp ? -1 : 0));
  return { empty: items.length === 0, emptyText: NO_MEMORIES_TEXT, items };
}

// The "Your data was deleted" notice text from data_deleted (null = an older server sent no counts).
export function deletedNoticeText(counts) {
  const base = "Everything stored about you has been removed and the conversation has ended.";
  if (!counts || !isNum(counts.facts_removed) || !isNum(counts.logs_removed)) return base;
  const n = (k, one, many) => `${k} ${k === 1 ? one : many}`;
  let text = `Removed ${n(counts.facts_removed, "remembered fact", "remembered facts")} and `
    + `${n(counts.logs_removed, "session log", "session logs")}.`;
  if (isNum(counts.logs_skipped) && counts.logs_skipped > 0) {
    const one = counts.logs_skipped === 1;
    text += ` ${n(counts.logs_skipped, "log file was", "log files were")} kept because git tracks `
      + `${one ? "it" : "them"} (or git could not check).`;
  }
  return `${text} The conversation has ended.`;
}

// "EMPATHETIC_SUPPORT" -> "Empathetic support"; anything that is not a non-empty string -> null.
export function formatStrategy(strategy) {
  if (typeof strategy !== "string" || !strategy.trim()) return null;
  const words = strategy.trim().toLowerCase().replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}
