// Image brightness is a camera-dependent heuristic, not a physical lux reading.
export function meanLuma(rgba) {
  if (!rgba.length) return null;
  let sum = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    sum += .2126 * rgba[i] + .7152 * rgba[i + 1] + .0722 * rgba[i + 2];
  }
  return sum / (rgba.length / 4);
}

export class LightingMonitor {
  reset() { this.low = false; this.since = null; this.last = null; }
  constructor() { this.reset(); }
  update(time, brightness) {
    if (!Number.isFinite(brightness)) { this.reset(); return false; }
    if (this.last !== null && (time < this.last || time - this.last > 1000)) this.reset();
    this.last = time;
    const change = this.low ? brightness >= 55 : brightness < 40;
    if (!change) this.since = null;
    else {
      this.since ??= time;
      if (time - this.since >= 1000) { this.low = !this.low; this.since = null; }
    }
    return this.low;
  }
}
