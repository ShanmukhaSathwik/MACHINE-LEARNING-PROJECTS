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

// The reply audio: chunks are queued back to back in arrival order (the server sends them in order).
export class Player {
  constructor(ctx, onIdle) {
    this.ctx = ctx;
    this.onIdle = onIdle;            // called when the last queued chunk has finished (or stop())
    this.sources = new Set();
    this.nextTime = 0;
  }

  get playing() {
    return this.sources.size > 0;
  }

  enqueue(samples, sampleRate) {
    if (!samples.length) return;
    const buffer = this.ctx.createBuffer(1, samples.length, sampleRate);   // the browser resamples 24 kHz
    buffer.copyToChannel(samples, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.ctx.destination);
    const start = nextStart(this.ctx.currentTime, this.nextTime);
    src.onended = () => {
      this.sources.delete(src);
      if (!this.sources.size && this.onIdle) this.onIdle();
    };
    this.sources.add(src);
    src.start(start);
    this.nextTime = start + buffer.duration;
  }

  stop() {
    const had = this.sources.size > 0;
    for (const src of this.sources) {
      src.onended = null;
      try { src.stop(); } catch (e) { /* already stopped */ }
      src.disconnect();
    }
    this.sources.clear();
    this.nextTime = 0;
    if (had && this.onIdle) this.onIdle();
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

  stop() {
    if (this.node) this.node.port.onmessage = null;
    for (const n of [this.source, this.node, this.sink]) {
      if (n) { try { n.disconnect(); } catch (e) { /* not connected */ } }
    }
    if (this.stream) for (const track of this.stream.getTracks()) track.stop();
    this.stream = this.source = this.node = this.sink = null;
  }
}
