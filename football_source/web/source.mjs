export function selectVideo(doc, selector) {
  const matches = doc.querySelectorAll(selector);
  if (!matches.length) throw Error("Missing video");
  if (matches.length !== 1) throw Error("Ambiguous video selector");
  if (matches[0].tagName !== "VIDEO") throw Error("Selector must identify a video");
  return matches[0];
}

export function cropRect(rect, width, height) {
  const [x, y, w, h] = rect;
  if (rect.length !== 4 || !rect.every(Number.isInteger) || x < 0 || y < 0 ||
      w <= 0 || h <= 0 || x + w > width || y + h > height) {
    throw Error("Invalid crop");
  }
  return rect;
}

export async function shareTab(getDisplayMedia) {
  const stream = await getDisplayMedia({video: {displaySurface: "browser"}, audio: false});
  const tracks = stream.getVideoTracks();
  if (tracks.length !== 1 || tracks[0].getSettings().displaySurface !== "browser") {
    stream.getTracks().forEach(track => track.stop());
    throw Error("Select a browser tab only");
  }
  return stream;
}

// Sampling precedes the pixel copy. Only encode once the worker is free.
export class Sampler {
  epoch = 0;
  sampled = 0;
  dropped = 0;
  pending = [];
  active = null;
  previous = -1;
  lastSample = -Infinity;
  closed = false;
  geometry = "";

  constructor(session, basis, send) {
    this.session = session;
    this.basis = basis;
    this.send = send;
  }

  sample(time, geometry, now, copy) {
    if (this.closed) return;
    if (time < this.previous || (this.geometry && geometry !== this.geometry)) this.reset();
    this.geometry = geometry;
    this.previous = time;
    if (time - this.lastSample < 100_000) return;
    this.lastSample = time;
    if (this.pending.length === 2) {
      this.pending.shift();
      this.dropped++;
    }
    const meta = {session_id: this.session, epoch: this.epoch, seq: ++this.sampled,
      time_basis: this.basis, source_time_us: time};
    this.pending.push({meta, now, pixels: copy()});
    this.flush();
  }

  flush() {
    if (this.active || !this.pending.length) return;
    this.active = this.pending.shift();
    this.send(this.active.meta, this.active.pixels);
  }

  accept(result, now) {
    if (!this.active || result.session_id !== this.session ||
        result.epoch !== this.epoch || result.seq !== this.active.meta.seq) return null;
    const latency = now - this.active.now;
    this.active = null;
    this.flush();
    return latency;
  }

  reset() {
    this.epoch++;
    this.dropped += this.pending.length + Number(!!this.active);
    this.pending.length = 0;
    this.active = null;
    this.lastSample = -Infinity;
    this.previous = -1;
    this.geometry = "";
  }

  close() {
    if (!this.closed) this.reset();
    this.closed = true;
  }
}
