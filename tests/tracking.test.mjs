import test from "node:test";
import assert from "node:assert/strict";
import { TrackingMonitor } from "../src/core/tracking.js";
test("tracking warning waits two seconds and clears immediately on recovery", () => {
  const monitor = new TrackingMonitor();
  for (const time of [0, 500, 1000, 1500]) assert.equal(monitor.update(time, false), false);
  assert.equal(monitor.update(2000, false), true);
  assert.equal(monitor.update(2100, true), false);
  assert.equal(monitor.update(2200, false), false);
});
test("brief loss, frame gaps, timeline rewinds and reset cannot carry a warning", () => {
  const monitor = new TrackingMonitor();
  monitor.update(0, false);
  monitor.update(900, false);
  assert.equal(monitor.update(3000, false), false);
  assert.equal(monitor.update(100, false), false);
  monitor.update(600, true);
  assert.equal(monitor.update(1000, false), false);
  monitor.reset();
  assert.equal(monitor.update(3000, false), false);
});