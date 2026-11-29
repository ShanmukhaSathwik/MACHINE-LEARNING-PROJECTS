// mic-worklet.js - AudioWorklet: the microphone at the AudioContext's own rate (usually 48 kHz) -> 16 kHz mono
// int16 frames of 512 samples (32 ms, Silero VAD's window), posted to the page as transferred ArrayBuffers.
// Resampled here rather than with new AudioContext({sampleRate: 16000}): Firefox refuses to connect a 48 kHz
// microphone to a 16 kHz context. The Downsampler is exported so node can unit-test it (tests/web/).

export const TARGET_RATE = 16000;
export const FRAME_SAMPLES = 512;

// Each output sample is the average of the input samples it covers (a box low-pass, so speech energy above
// 8 kHz does not fold back), for any ratio, including fractional ones like 44.1 kHz -> 16 kHz.
export class Downsampler {
  constructor(inRate, outRate = TARGET_RATE, frameSamples = FRAME_SAMPLES) {
    if (!(inRate > 0) || !(outRate > 0)) throw new Error(`bad sample rates ${inRate} -> ${outRate}`);
    this.step = inRate / outRate;          // input samples per output sample
    this.buf = new Float32Array(0);        // input not used up yet
    this.t = 0;                            // where the next output sample starts in buf (fractional)
    this.frame = new Int16Array(frameSamples);
    this.n = 0;
  }

  // input: Float32Array block. Returns the complete frames (Int16Array) it finished, often none.
  push(input) {
    const merged = new Float32Array(this.buf.length + input.length);
    merged.set(this.buf, 0);
    merged.set(input, this.buf.length);
    const frames = [];
    let t = this.t;
    while (t + this.step <= merged.length) {
      const end = t + this.step;
      const a = Math.floor(t);
      const b = Math.max(a + 1, Math.floor(end));
      let sum = 0;
      for (let i = a; i < b; i++) sum += merged[i];
      const s = Math.max(-1, Math.min(1, sum / (b - a)));
      this.frame[this.n++] = Math.round(s * 32767);
      if (this.n === this.frame.length) {
        frames.push(this.frame);
        this.frame = new Int16Array(this.frame.length);
        this.n = 0;
      }
      t = end;
    }
    const used = Math.floor(t);
    this.buf = merged.slice(used);
    this.t = t - used;
    return frames;
  }
}

if (typeof AudioWorkletProcessor !== "undefined") {
  class Mic16kProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this.down = new Downsampler(sampleRate);    // sampleRate: the context's rate (AudioWorkletGlobalScope)
    }

    process(inputs) {
      const channels = inputs[0];
      if (channels && channels.length) {
        let mono = channels[0];
        if (channels.length > 1) {                // average the channels if the mic is stereo
          mono = new Float32Array(channels[0].length);
          for (const ch of channels) for (let i = 0; i < mono.length; i++) mono[i] += ch[i] / channels.length;
        }
        for (const frame of this.down.push(mono)) this.port.postMessage(frame.buffer, [frame.buffer]);
      }
      return true;
    }
  }

  registerProcessor("mic-16k", Mic16kProcessor);
}
