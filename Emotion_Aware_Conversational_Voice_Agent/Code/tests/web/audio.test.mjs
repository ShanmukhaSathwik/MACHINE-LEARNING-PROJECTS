// audio.test.mjs - unit tests for the browser page's pure helpers (gpu/web/), run by node's own test runner:
//     node --test tests/web/audio.test.mjs
// tests/test_server.py runs this file and skips it if node is not installed. No npm packages, no browser.

import { test } from "node:test";
import assert from "node:assert/strict";

import { Downsampler, FRAME_SAMPLES, TARGET_RATE } from "../../gpu/web/mic-worklet.js";
import { int16ToFloat32, nextStart, MIN_AHEAD } from "../../gpu/web/audio.js";
import { AudioPairer, formatStrategy, isValidUserId } from "../../gpu/web/protocol.js";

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
