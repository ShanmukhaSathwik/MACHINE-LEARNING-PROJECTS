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

// "EMPATHETIC_SUPPORT" -> "Empathetic support"; anything that is not a non-empty string -> null.
export function formatStrategy(strategy) {
  if (typeof strategy !== "string" || !strategy.trim()) return null;
  const words = strategy.trim().toLowerCase().replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}
