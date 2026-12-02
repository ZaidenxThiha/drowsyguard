import test from "node:test";
import assert from "node:assert/strict";
import { meanLuma, LightingMonitor } from "../src/core/lighting.js";

test("brightness uses pixel RGB and ignores alpha", () => {
  assert.equal(meanLuma(new Uint8ClampedArray([0, 0, 0, 255, 100, 100, 100, 0])), 50);
  assert.equal(meanLuma([]), null);
});

test("low light requires sustained darkness and recovers with hysteresis", () => {
  const monitor = new LightingMonitor();
  assert.equal(monitor.update(0, 20), false);
  assert.equal(monitor.update(500, 20), false);
  assert.equal(monitor.update(1000, 20), true);
  assert.equal(monitor.update(1500, 45), true);
  assert.equal(monitor.update(2000, 70), true);
  assert.equal(monitor.update(2500, 70), true);
  assert.equal(monitor.update(3000, 70), false);
});

test("brief darkness and missing observations cannot carry warning timers", () => {
  const monitor = new LightingMonitor();
  monitor.update(0, 20);
  monitor.update(500, 80);
  assert.equal(monitor.update(1000, 20), false);
  assert.equal(monitor.update(3000, 20), false);
  assert.equal(monitor.update(3500, null), false);
  assert.equal(monitor.update(4000, 20), false);
  monitor.reset();
  assert.equal(monitor.low, false);
});
