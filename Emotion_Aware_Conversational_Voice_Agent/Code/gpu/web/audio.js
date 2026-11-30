// audio.js - microphone capture (getUserMedia + mic-worklet.js) and gapless reply playback (Web Audio).
// Browser APIs are only touched inside methods, so node can import this file for the pure helpers (tests/web/).

// Start time for the next chunk: right after the previous one if it is still playing (no gap), otherwise a
// little in the future (lead) so the first samples are not cut.
export const MIN_AHEAD = 0.01;
export function nextStart(now, nextTime, lead = 0.05) {
  return nextTime >= now + MIN_AHEAD ? nextTime : now + lead;
}

// int16 little-endian PCM (ArrayBuffer) -> Float32Array in [-1, 1).
export function int16ToFloat32(buf) {
  const ints = new Int16Array(buf);
  const out = new Float32Array(ints.length);
  for (let i = 0; i < ints.length; i++) out[i] = ints[i] / 32768;
  return out;
}

// How much of a reply has played (step 7). schedule: [{seq, start, duration}] in playing order (start and now on the
// same clock, the AudioContext's). heardSeq = the last seq whose playback had STARTED by now (null = none yet);
// heardSeconds = seconds actually played, rounded to 1 ms.
export function heardUpTo(now, schedule) {
  let heardSeq = null;
  let heardSeconds = 0;
  for (const item of schedule) {
    if (item.start > now) break;
    heardSeq = item.seq;
    heardSeconds += Math.max(0, Math.min(item.duration, now - item.start));
  }
  return { heardSeq, heardSeconds: Math.round(heardSeconds * 1000) / 1000 };
}

// The reply audio: chunks are queued back to back in arrival order (the server sends them in order). Each chunk's
// seq and start time are kept (this.schedule) for the current turn, so the page can tell the server how much was
// heard. The schedule survives a gap (the next sentence arriving after the last one ended, on a slow GPU) and is
// cleared only by a new turn's first chunk or by stop(). onIdle(reason, progress) is called when the queue runs dry
// (reason "ended": possibly only a gap, more of the same turn may follow) or on stop() ("stopped");
// progress = {turnId, heardSeq, heardSeconds} at that moment.
export class Player {
  constructor(ctx, onIdle) {
    this.ctx = ctx;
    this.onIdle = onIdle;
    this.sources = new Set();
    this.nextTime = 0;
    this.turnId = null;              // the connection's turn number of the audio in the schedule
    this.schedule = [];
  }

  get playing() {
    return this.sources.size > 0;
  }

  progress() {
    return { turnId: this.turnId, ...heardUpTo(this.ctx.currentTime, this.schedule) };
  }

  enqueue(samples, sampleRate, meta = {}) {
    if (!samples.length) return;
    const turnId = meta.turnId ?? null;
    if (turnId !== this.turnId) {                             // a new reply: a new schedule
      this.schedule = [];
      this.turnId = turnId;
    }
    const buffer = this.ctx.createBuffer(1, samples.length, sampleRate);   // the browser resamples 24 kHz
    buffer.copyToChannel(samples, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.ctx.destination);
    const start = nextStart(this.ctx.currentTime, this.nextTime);
    src.onended = () => {
      this.sources.delete(src);
      if (!this.sources.size && this.onIdle) this.onIdle("ended", this.progress());
    };
    this.sources.add(src);
    src.start(start);
    this.nextTime = start + buffer.duration;
    this.schedule.push({ seq: meta.seq ?? this.schedule.length, start, duration: buffer.duration });
  }

  // Stops at once and clears the queue. Returns how much had played (also passed to onIdle when anything played).
  stop() {
    const had = this.sources.size > 0;
    const progress = this.progress();
    for (const src of this.sources) {
      src.onended = null;
      try { src.stop(); } catch (e) { /* already stopped */ }
      src.disconnect();
    }
    this.sources.clear();
    this.schedule = [];
    this.nextTime = 0;
    if (had && this.onIdle) this.onIdle("stopped", progress);
    return progress;
  }
}

// The microphone: asked for only when start() is called (the "Start talking" click). onFrame(ArrayBuffer) gets
// each 32 ms frame of 16 kHz int16 PCM.
export class MicCapture {
  constructor(ctx, onFrame) {
    this.ctx = ctx;
    this.onFrame = onFrame;
    this.stream = null;
    this.source = null;
    this.node = null;
    this.sink = null;
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      video: false,
    });
    await this.ctx.audioWorklet.addModule("/static/mic-worklet.js");
    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "mic-16k", { numberOfInputs: 1, numberOfOutputs: 1 });
    this.node.port.onmessage = (ev) => this.onFrame(ev.data);
    // Some browsers only run a node that leads to the speakers: route it through a muted gain (silence).
    this.sink = this.ctx.createGain();
    this.sink.gain.value = 0;
    this.source.connect(this.node);
    this.node.connect(this.sink);
    this.sink.connect(this.ctx.destination);
  }

  // Whether the browser actually applied echo cancellation to the mic track (true / false), or null if it does not
  // say. Sent in the hello: false turns barge-in off for the session (the agent would hear itself).
  get echoCancellation() {
    const track = this.stream && this.stream.getAudioTracks ? this.stream.getAudioTracks()[0] : null;
    const settings = track && track.getSettings ? track.getSettings() : {};
    return typeof settings.echoCancellation === "boolean" ? settings.echoCancellation : null;
  }

  stop() {
    if (this.node) this.node.port.onmessage = null;
    for (const n of [this.source, this.node, this.sink]) {
      if (n) { try { n.disconnect(); } catch (e) { /* not connected */ } }
    }
    if (this.stream) for (const track of this.stream.getTracks()) track.stop();
    this.stream = this.source = this.node = this.sink = null;
  }
}
