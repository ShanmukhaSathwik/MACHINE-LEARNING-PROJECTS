// audio.test.mjs - unit tests for the browser page's pure helpers (gpu/web/), run by node's own test runner:
//     node --test tests/web/audio.test.mjs
// tests/test_server.py runs this file and skips it if node is not installed. No npm packages, no browser.

import { test } from "node:test";
import assert from "node:assert/strict";

import { Downsampler, FRAME_SAMPLES, TARGET_RATE } from "../../gpu/web/mic-worklet.js";
import { heardUpTo, int16ToFloat32, nextStart, MIN_AHEAD, Player } from "../../gpu/web/audio.js";
import { AudioPairer, CRISIS_LABEL, MEMORY_NOTE, NA, NO_MEMORIES_TEXT, canSendFrame, debugView, deletedNoticeText,
  finalBubbleText, formatStrategy, isValidUserId, memoriesModel, parseReady, playbackReport } from "../../gpu/web/protocol.js";

function sine(rate, seconds, freq, amp = 0.5) {
  const n = Math.round(rate * seconds);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = amp * Math.sin((2 * Math.PI * freq * i) / rate);
  return y;
}

function run(down, signal, block = 128) {
  const frames = [];
  for (let i = 0; i < signal.length; i += block) frames.push(...down.push(signal.subarray(i, i + block)));
  return frames;
}

function zeroCrossingFreq(frames, rate) {
  const all = Int16Array.from(frames.flatMap((f) => Array.from(f)));
  let crossings = 0;
  for (let i = 1; i < all.length; i++) if ((all[i - 1] < 0) !== (all[i] < 0)) crossings++;
  return crossings / 2 / (all.length / rate);
}

// ---------------------------------------------------------------- resampler

for (const inRate of [48000, 44100, 96000, 16000]) {
  test(`downsampler ${inRate} Hz -> 16 kHz: 512-sample int16 frames, pitch and level kept`, () => {
    const frames = run(new Downsampler(inRate), sine(inRate, 1.0, 440));
    assert.equal(frames.length, Math.floor(TARGET_RATE / FRAME_SAMPLES));        // 1 s -> 31 whole frames
    for (const f of frames) {
      assert.ok(f instanceof Int16Array);
      assert.equal(f.length, FRAME_SAMPLES);
    }
    assert.ok(Math.abs(zeroCrossingFreq(frames, TARGET_RATE) - 440) < 5);
    const peak = Math.max(...frames.flatMap((f) => Array.from(f, Math.abs)));
    assert.ok(peak > 0.47 * 32767 && peak <= 0.5 * 32767 + 1, `peak ${peak}`);  // a 440 Hz tone is not attenuated
  });
}

test("downsampler: the block size does not change the output", () => {
  const sig = sine(48000, 0.5, 300);
  const a = run(new Downsampler(48000), sig, 128).flatMap((f) => Array.from(f));
  const b = run(new Downsampler(48000), sig, 37).flatMap((f) => Array.from(f));
  assert.deepEqual(a, b);
});

test("downsampler: 16 kHz in is passed through sample for sample", () => {
  const sig = Float32Array.from({ length: 1024 }, (_, i) => ((i % 64) - 32) / 64);
  const out = run(new Downsampler(16000), sig).flatMap((f) => Array.from(f));
  assert.deepEqual(out, Array.from(sig, (x) => Math.round(x * 32767)));
});

test("downsampler: loud input is clipped to the int16 range", () => {
  const out = run(new Downsampler(16000), new Float32Array(512).fill(2.0)).flatMap((f) => Array.from(f));
  assert.ok(out.every((v) => v === 32767));
  const neg = run(new Downsampler(16000), new Float32Array(512).fill(-2.0)).flatMap((f) => Array.from(f));
  assert.ok(neg.every((v) => v === -32767));
});

test("downsampler: averaging removes energy above 8 kHz (no aliasing of a 12 kHz tone)", () => {
  const frames = run(new Downsampler(48000), sine(48000, 0.5, 12000));
  const peak = Math.max(...frames.flatMap((f) => Array.from(f, Math.abs)));
  assert.ok(peak < 0.2 * 32767, `peak ${peak}`);
});

// ---------------------------------------------------------------- playback helpers

test("int16ToFloat32 maps PCM to [-1, 1)", () => {
  const out = int16ToFloat32(Int16Array.from([0, 16384, -32768, 32767]).buffer);
  assert.deepEqual(Array.from(out), [0, 0.5, -1, 32767 / 32768]);
});

test("nextStart queues chunks back to back while one is playing, else starts shortly after now", () => {
  assert.equal(nextStart(10.0, 0), 10.05);                    // nothing queued
  assert.equal(nextStart(10.0, 10.4), 10.4);                  // previous chunk ends at 10.4: no gap
  assert.equal(nextStart(10.0, 10.0 + MIN_AHEAD), 10.0 + MIN_AHEAD);
  assert.equal(nextStart(10.0, 9.9), 10.05);                  // it arrived late: no start in the past
  let t = 0;
  const starts = [];
  for (const dur of [0.4, 0.4, 0.4]) { const st = nextStart(1.0, t); starts.push(st); t = st + dur; }
  assert.deepEqual(starts.map((x) => +x.toFixed(6)), [1.05, 1.45, 1.85]);        // gapless sequence
});

// ---------------------------------------------------------------- protocol helpers

test("header + frame pairs are matched and checked", () => {
  const p = new AudioPairer();
  assert.equal(p.text({ type: "thinking" }), null);
  for (const seq of [0, 1, 2]) {
    assert.equal(p.text({ type: "audio", seq, byte_length: 4 }), null);
    const r = p.binary(new ArrayBuffer(4));
    assert.ok(r.ok);
    assert.equal(r.header.seq, seq);
  }
  assert.equal(p.text({ type: "turn_result" }), null);
});

test("a wrong byte length, a frame without a header and a message in between are reported", () => {
  const p = new AudioPairer();
  p.text({ type: "audio", seq: 0, byte_length: 4 });
  assert.match(p.binary(new ArrayBuffer(6)).error, /6 bytes, header said 4/);
  assert.match(p.binary(new ArrayBuffer(4)).error, /without an audio header/);
  p.text({ type: "audio", seq: 1, byte_length: 4 });
  assert.match(p.text({ type: "turn_result" }), /before the audio frame of seq 1/);
  assert.match(p.text({ type: "audio", seq: 5, byte_length: 4 }), /seq 5, expected 2/);
  p.newTurn();
  p.binary(new ArrayBuffer(4));
  assert.equal(p.text({ type: "audio", seq: 0, byte_length: 4 }), null);   // a new turn starts at 0 again
});

test("user ids follow the server's rule", () => {
  for (const ok of ["sathwik", "alice_2", "a.b-c", "7up"]) assert.ok(isValidUserId(ok), ok);
  for (const bad of [null, "", "_x", ".x", "-x", "a b", "../x", "a/b", "é"]) assert.ok(!isValidUserId(bad), String(bad));
});

test("strategies are shown readably, missing ones as null (the page shows n/a)", () => {
  assert.equal(formatStrategy("NEUTRAL"), "Neutral");
  assert.equal(formatStrategy("EMPATHETIC_SUPPORT"), "Empathetic support");
  assert.equal(formatStrategy(null), null);
  assert.equal(formatStrategy(""), null);
});

// ---------------------------------------------------------------- step 7: how much was heard, the mic gate, reports

test("heardUpTo: the last clip that had started, and the seconds actually played", () => {
  const schedule = [{ seq: 0, start: 1.0, duration: 2.0 }, { seq: 1, start: 3.0, duration: 1.5 },
                    { seq: 2, start: 4.5, duration: 1.0 }];
  assert.deepEqual(heardUpTo(0.5, schedule), { heardSeq: null, heardSeconds: 0 });   // not started yet
  assert.deepEqual(heardUpTo(1.0, schedule), { heardSeq: 0, heardSeconds: 0 });       // clip 0 starts now
  assert.deepEqual(heardUpTo(2.25, schedule), { heardSeq: 0, heardSeconds: 1.25 });
  assert.deepEqual(heardUpTo(3.5, schedule), { heardSeq: 1, heardSeconds: 2.5 });     // clip 1 has started
  assert.deepEqual(heardUpTo(99, schedule), { heardSeq: 2, heardSeconds: 4.5 });      // all of it
  assert.deepEqual(heardUpTo(5, []), { heardSeq: null, heardSeconds: 0 });
  // a gap between clips (the next sentence arrived late) is not counted as heard
  const gap = [{ seq: 0, start: 0, duration: 1 }, { seq: 1, start: 3, duration: 1 }];
  assert.deepEqual(heardUpTo(2.5, gap), { heardSeq: 0, heardSeconds: 1 });
  assert.deepEqual(heardUpTo(3.2, gap), { heardSeq: 1, heardSeconds: 1.2 });
});

// A fake AudioContext: just enough for Player (time is set by the test; sources end when the test says so).
function fakeCtx() {
  const ctx = { currentTime: 0, destination: {}, sources: [] };
  ctx.createBuffer = (channels, length, rate) => ({ duration: length / rate, copyToChannel() {} });
  ctx.createBufferSource = () => {
    const src = { buffer: null, onended: null, started: null, stopped: false,
                  connect() {}, disconnect() {}, start(t) { this.started = t; }, stop() { this.stopped = true; } };
    ctx.sources.push(src);
    return src;
  };
  ctx.end = (src) => { if (src.onended) src.onended(); };
  return ctx;
}

test("Player keeps each clip's seq and start, survives a gap, and stop() clears the queue", () => {
  const ctx = fakeCtx();
  const idle = [];
  const p = new Player(ctx, (reason, progress) => idle.push([reason, progress]));
  const second = new Float32Array(24000);                          // 1 s at 24 kHz
  p.enqueue(second, 24000, { seq: 0, turnId: 1 });
  p.enqueue(second, 24000, { seq: 1, turnId: 1 });
  assert.deepEqual(p.schedule.map((x) => [x.seq, +x.start.toFixed(3)]), [[0, 0.05], [1, 1.05]]);   // back to back
  ctx.currentTime = 2.2;
  ctx.end(ctx.sources[0]);
  ctx.end(ctx.sources[1]);
  assert.deepEqual(idle, [["ended", { turnId: 1, heardSeq: 1, heardSeconds: 2 }]]);  // ran dry
  p.enqueue(second, 24000, { seq: 2, turnId: 1 });                 // the next sentence after a gap: same reply
  assert.equal(p.schedule.length, 3);
  ctx.currentTime = 2.75;                                           // 0.5 s into clip 2 (starts at 2.25)
  const progress = p.stop();
  assert.deepEqual(progress, { turnId: 1, heardSeq: 2, heardSeconds: 2.5 });
  assert.equal(ctx.sources[2].stopped, true);
  assert.deepEqual(idle[1], ["stopped", progress]);
  assert.equal(p.playing, false);
  assert.deepEqual(p.schedule, []);                                 // the queue is cleared
  assert.deepEqual(p.stop(), { turnId: 1, heardSeq: null, heardSeconds: 0 });   // nothing playing: no onIdle
  assert.equal(idle.length, 2);
  p.enqueue(second, 24000, { seq: 0, turnId: 2 });                 // a new reply: a new schedule
  assert.equal(p.turnId, 2);
  assert.deepEqual(p.schedule.map((x) => x.seq), [0]);
});

test("the mic gate: barge-in on sends all the time, off keeps the old listening-only gate", () => {
  const base = { open: true, muted: false, ended: false, phase: "listening", playing: false, gate: null };
  for (const phase of ["listening", "thinking", "speaking"]) {
    assert.equal(canSendFrame({ ...base, bargeIn: true, phase, playing: true }), true, phase);   // also while playing
  }
  assert.equal(canSendFrame({ ...base, bargeIn: false }), true);
  assert.equal(canSendFrame({ ...base, bargeIn: false, playing: true }), false);           // the reply plays
  assert.equal(canSendFrame({ ...base, bargeIn: false, gate: 123 }), false);              // the 300 ms pause
  assert.equal(canSendFrame({ ...base, bargeIn: false, phase: "thinking" }), false);
  assert.equal(canSendFrame({ ...base, bargeIn: false, phase: "speaking" }), false);
  for (const off of [{ open: false }, { muted: true }, { ended: true }]) {
    assert.equal(canSendFrame({ ...base, bargeIn: true, ...off }), false, JSON.stringify(off));
    assert.equal(canSendFrame({ ...base, bargeIn: false, ...off }), false, JSON.stringify(off));
  }
});

test("ready: barge-in only when the server says so; an older server keeps the old behaviour", () => {
  assert.deepEqual(parseReady({ barge_in: true, barge_in_note: null, turn_timeout_seconds: 90 }),
    { bargeIn: true, reports: true, note: null, turnTimeoutSeconds: 90 });
  assert.deepEqual(parseReady({ barge_in: false, barge_in_note: "barge-in is off in the config", turn_timeout_seconds: 20 }),
    { bargeIn: false, reports: true, note: "barge-in is off in the config", turnTimeoutSeconds: 20 });
  assert.deepEqual(parseReady({ user_id: "a", silence_ms: 3000 }),                    // before step 7
    { bargeIn: false, reports: false, note: null, turnTimeoutSeconds: null });
});

test("playback reports and the heard bubble text", () => {
  assert.deepEqual(playbackReport(3, "interrupted", { heardSeq: 1, heardSeconds: 2.34567 }),
    { type: "playback", turn_id: 3, state: "interrupted", heard_seq: 1, heard_seconds: 2.346 });
  assert.deepEqual(playbackReport(3, "done", { heardSeq: null, heardSeconds: 0 }),
    { type: "playback", turn_id: 3, state: "done", heard_seq: null, heard_seconds: 0 });
  assert.equal(playbackReport(1, "stopped", null).heard_seq, null);
  assert.equal(finalBubbleText({ interrupted: true, reply: "One is here." }), "One is here. …");
  assert.equal(finalBubbleText({ interrupted: true, reply: "" }), "…");
  assert.equal(finalBubbleText({ interrupted: false, reply: "All of it." }), "All of it.");
  assert.equal(finalBubbleText({ interrupted: false, reply: "" }), null);
  assert.equal(finalBubbleText(null), null);
});

// ---------------------------------------------------------------- step 8: debug panel, memory page, mic paused

const OK_DEBUG = {
  crisis: false, reason: "sad 0.55 >= 0.50 for 2 turns -> EMPATHETIC", strategy: "EMPATHETIC", mode: "EMPATHETIC",
  abstained: false, confidence: 0.8234, check_in: false,
  mood_scores: { neutral: 0.2, happy: 0.05, angry: 0.1, sad: 0.65 }, mood_target: "EMPATHETIC",
  retrieved: [{ memory_id: "m1", fact: "The user has an exam on Monday.", similarity: 0.4271, score: 0.4271 }],
};
const NULL_DEBUG = { crisis: false, reason: null, strategy: null, mode: null, abstained: null, confidence: null,
  check_in: null, mood_scores: null, mood_target: null, retrieved: null };

test("debugView: an ok turn shows its real values, the four mood bars and memories with similarity", () => {
  const v = debugView(OK_DEBUG);
  assert.equal(v.crisis, false);
  assert.equal(v.strategy, "Empathetic");
  assert.equal(v.reason, OK_DEBUG.reason);
  assert.equal(v.abstained, "No");                                   // a real false from the server
  assert.deepEqual(v.confidence, { pct: 82, text: "82%" });
  assert.deepEqual(v.mood.map((b) => [b.name, b.pct, b.text]),
    [["neutral", 20, "20%"], ["happy", 5, "5%"], ["angry", 10, "10%"], ["sad", 65, "65%"]]);
  assert.equal(v.moodTarget, "Empathetic");
  assert.deepEqual(v.memories, [{ fact: "The user has an exam on Monday.", similarity: "0.43" }]);
  assert.equal(v.memoriesText, null);
  assert.equal(debugView({ ...OK_DEBUG, abstained: true }).abstained, "Yes");
  assert.equal(debugView({ ...OK_DEBUG, retrieved: [] }).memoriesText, "None");     // retrieval ran, found none
});

test("debugView: every null is n/a: never No, never 0%, never a made-up number", () => {
  for (const d of [NULL_DEBUG, { ...NULL_DEBUG, reason: "stub agent: canned reply", strategy: "NEUTRAL" }]) {
    const v = debugView(d);
    assert.equal(v.abstained, NA);
    assert.deepEqual(v.confidence, { pct: null, text: NA });
    assert.ok(v.mood.every((b) => b.pct === null && b.text === NA));
    assert.equal(v.moodTarget, NA);
    assert.equal(v.memories, null);
    assert.equal(v.memoriesText, NA);
    assert.ok(!JSON.stringify(v).includes("0%") && !JSON.stringify(v).includes('"No"'));
  }
  const stub = debugView({ ...NULL_DEBUG, reason: "stub agent: canned reply", strategy: "NEUTRAL" });
  assert.equal(stub.strategy, "Neutral");
  assert.equal(stub.reason, "stub agent: canned reply");
  assert.equal(debugView(NULL_DEBUG).strategy, NA);                 // repeat / delete turns: no strategy either
  assert.equal(debugView(NULL_DEBUG).reason, NA);
  assert.equal(debugView({ ...NULL_DEBUG, confidence: 0 }).confidence.text, "0%");  // a real 0 is shown as 0%
});

test("debugView: a crisis turn shows the override label and n/a for emotion and memory", () => {
  const v = debugView({ ...NULL_DEBUG, crisis: true, strategy: "NEUTRAL",
    reason: "crisis phrase matched: fixed safe response, emotion / mood / memory / LLM skipped" });
  assert.equal(v.crisis, true);
  assert.equal(v.strategy, "Safety");
  assert.equal(v.reason, CRISIS_LABEL);
  assert.equal(CRISIS_LABEL, "Crisis override: fixed safe reply; emotion, mood, memory and LLM skipped");
  assert.equal(v.abstained, NA);
  assert.ok(v.mood.every((b) => b.text === NA));
  assert.equal(v.memoriesText, NA);
});

test("debugView: an older server without debug falls back to turn_result's own strategy and crisis only", () => {
  const v = debugView(undefined, { strategy: "CALMING", crisis: false });
  assert.equal(v.strategy, "Calming");
  assert.equal(v.reason, NA);
  assert.equal(v.abstained, NA);
  assert.equal(debugView(null, { crisis: true }).reason, CRISIS_LABEL);
  assert.equal(debugView(undefined, {}).strategy, NA);               // nothing yet (start of the conversation)
});

test("memoriesModel: newest first, only well-formed facts, and an empty state", () => {
  const m = memoriesModel([
    { memory_id: "a", fact: "The user likes pizza.", timestamp: "2026-11-29T10:00:00+00:00" },
    { memory_id: "b", fact: "The user has an exam on Monday.", timestamp: "2026-11-29T11:00:00+00:00" },
    { memory_id: "", fact: "no id" }, { memory_id: "c", fact: "   " }, null, { fact: "no id at all" },
  ]);
  assert.equal(m.empty, false);
  assert.deepEqual(m.items.map((i) => i.id), ["b", "a"]);
  assert.deepEqual(memoriesModel([]), { empty: true, emptyText: NO_MEMORIES_TEXT, items: [] });
  assert.equal(memoriesModel(undefined).empty, true);
  assert.equal(NO_MEMORIES_TEXT, "I don't remember anything about you yet.");
  assert.ok(MEMORY_NOTE.startsWith("Deleting a fact removes it from memory. Earlier lines in this session's log"));
  assert.ok(MEMORY_NOTE.endsWith("the current conversation may still contain what you said."));
});

test("deletedNoticeText: the real counts, and the old text when no counts came", () => {
  assert.equal(deletedNoticeText({ facts_removed: 3, logs_removed: 1, logs_skipped: 0 }),
    "Removed 3 remembered facts and 1 session log. The conversation has ended.");
  assert.equal(deletedNoticeText({ facts_removed: 1, logs_removed: 2, logs_skipped: 1 }),
    "Removed 1 remembered fact and 2 session logs. 1 log file was kept because git tracks it (or git could not check). "
    + "The conversation has ended.");
  assert.match(deletedNoticeText({ facts_removed: 0, logs_removed: 0, logs_skipped: 2 }), /2 log files were kept/);
  assert.equal(deletedNoticeText(null),
    "Everything stored about you has been removed and the conversation has ended.");
});

test("the mic gate: a dialog pauses the mic in every mode, and closing it resumes", () => {
  const base = { open: true, muted: false, ended: false, phase: "listening", playing: false, gate: null };
  for (const bargeIn of [true, false]) {
    assert.equal(canSendFrame({ ...base, bargeIn, paused: true }), false);
    assert.equal(canSendFrame({ ...base, bargeIn, paused: false }), true);
  }
  assert.equal(canSendFrame({ ...base, bargeIn: true, playing: true, paused: true }), false);   // no barge-in either
  assert.equal(canSendFrame({ ...base, bargeIn: true, playing: true }), true);    // without a dialog: unchanged
});
