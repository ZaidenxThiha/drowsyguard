export class TrackingMonitor {
  constructor() { this.reset(); }
  reset() { this.since = null; this.last = null; }
  update(time, tracked) {
    if (tracked || (this.last !== null && (time < this.last || time - this.last > 1000))) this.since = null;
    this.last = time;
    if (tracked) return false;
    this.since ??= time;
    return time - this.since >= 2000;
  }
}