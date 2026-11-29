import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createReadStream, existsSync } from "node:fs";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "playwright-core";

await import("../build.mjs");
const { serve } = await import("./serve.mjs");
const temp = await mkdtemp(join(tmpdir(), "drowsyguard-"));
const video = join(temp, "camera.y4m");
execFileSync("ffmpeg", ["-loglevel", "error", "-i", "test_videos/portrait.mp4", "-pix_fmt", "yuv420p", video]);
const chromePath = [
  process.env.CHROME_PATH,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].find((path) => path && existsSync(path));
const server = serve({ port: 0 });
let browser;
try {
  await new Promise((resolve, reject) => server.once("listening", resolve).once("error", reject));
  const url = `http://127.0.0.1:${server.address().port}/`;
  browser = await chromium.launch({
    executablePath: chromePath,
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-video-capture=${video}`],
  });
  const page = await browser.newPage({ acceptDownloads: true, viewport: { width: 1400, height: 1050 } });
  await page.addInitScript(() => {
    window.alertToneStarts = 0;
    const start = OscillatorNode.prototype.start;
    OscillatorNode.prototype.start = function (...args) {
      window.alertToneStarts++;
      return start.apply(this, args);
    };
  });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(url);
  assert.match(await page.locator('link[rel="stylesheet"]').getAttribute("href"), /styles\.css\?v=[a-f0-9]{12}$/);
  const strip = page.locator(".signal-strip");
  assert.equal(await strip.evaluate((element) => getComputedStyle(element).display), "grid");
  assert.equal((await strip.locator("svg").first().boundingBox()).width, 34);

  assert.equal(await page.getByLabel("Look-away angle (°)").inputValue(), "18");
  await page.getByRole("button", { name: "Try sample" }).click();
  await page.waitForFunction(() => Number(document.getElementById("ear").textContent) > 0);
  await page.waitForFunction(() => /°$/.test(document.getElementById("yaw").textContent));
  assert.equal(await page.locator("#signal-face").getAttribute("data-state"), "good");
  await page.locator("#mesh").uncheck();
  assert.equal(await page.locator("#overlay").evaluate((c) => c.getContext("2d").getImageData(0, 0, c.width, c.height).data.some(Boolean)), false);
  await page.locator("#mesh").check();
  await page.locator("#mirror").uncheck();
  assert.equal(await page.locator("#viewport").evaluate((el) => el.classList.contains("mirror")), false);
  await page.locator("#mirror").check();
  if (process.env.SCREENSHOT_DIR) {
    await mkdir(process.env.SCREENSHOT_DIR, { recursive: true });
    await page.screenshot({ path: join(process.env.SCREENSHOT_DIR, "dashboard.png"), fullPage: true });
  }
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export session CSV" }).click();
  const csv = [];
  for await (const chunk of createReadStream(await (await download).path())) csv.push(chunk);
  const rows = Buffer.concat(csv).toString().trimEnd().split(/\r?\n/);
  assert.ok(rows.length > 1);
  assert.ok(rows.every((row) => row.split(",").length === rows[0].split(",").length));
  assert.match(rows[1], /^sample,.*?,sample,1,/);

  await page.locator("#file").setInputFiles("test_videos/low-light.mp4");
  await page.waitForFunction(() => document.getElementById("feed-heading").textContent === "Video playback");
  await page.waitForFunction(() => Number(document.getElementById("ear").textContent) > 0);
  await page.waitForFunction(() => document.getElementById("tracking").textContent === "Playback finished");
  assert.equal(await page.locator("#export").isEnabled(), true);

  await page.getByRole("button", { name: "Start camera" }).click();
  await page.waitForFunction(() => Number(document.getElementById("ear").textContent) > 0);
  await page.locator("#method").selectOption("geometric");
  await page.waitForFunction(() => /°$/.test(document.getElementById("pitch").textContent));
  await page.locator("#calibrate").click();
  await page.waitForFunction(() => document.getElementById("calibration-info").textContent.includes("Calibration complete"), null, { timeout: 20_000 });
  const earThreshold = page.locator("#earThreshold");
  assert.equal(await page.locator("#signal-calibration").getAttribute("data-state"), "good");
  const normalFeed = await page.locator("#viewport").boundingBox();
  await page.getByRole("button", { name: "Full view", exact: true }).click();
  await page.getByRole("button", { name: "Exit full view" }).waitFor();
  assert.ok((await page.locator("#viewport").boundingBox()).height > normalFeed.height);
  assert.equal(await page.locator("#signal-face small").textContent(), "Detected");
  await page.getByRole("button", { name: "Exit full view" }).click();
  await page.getByRole("button", { name: "Full view", exact: true }).waitFor();
  const initialTones = await page.evaluate(() => window.alertToneStarts);
  const drivingMode = page.getByLabel("Vehicle mode");
  assert.equal(await drivingMode.inputValue(), "parked");
  await earThreshold.fill("0.65");
  await earThreshold.press("Tab");
  await page.waitForTimeout(1500);
  assert.equal(await page.locator("#signal-eyes small").textContent(), "Paused");
  assert.equal(await page.locator("#notice").isHidden(), true);
  assert.equal(await page.evaluate(() => window.alertToneStarts), initialTones);
  await drivingMode.selectOption("moving");
  await page.waitForFunction(() => document.getElementById("notice").textContent.includes("Urgent warning · Prolonged eye closure"));
  await page.waitForFunction((count) => window.alertToneStarts >= count + 3, initialTones);
  assert.equal(await page.locator("#signal-eyes").getAttribute("data-state"), "alert");
  await page.waitForFunction(() => document.getElementById("perclos-card").classList.contains("high-perclos"), null, { timeout: 25_000 });
  await page.locator("#sound").uncheck();
  const mutedTones = await page.evaluate(() => window.alertToneStarts);
  await page.waitForTimeout(1000);
  assert.equal(await page.evaluate(() => window.alertToneStarts), mutedTones);
  assert.match(await page.locator("#notice").textContent(), /Prolonged eye closure/);
  await page.locator("#sound").check();
  await page.waitForFunction((count) => window.alertToneStarts > count, mutedTones);
  await earThreshold.fill("0.05");
  await earThreshold.press("Tab");
  await page.locator("#notice").waitFor({ state: "hidden", timeout: 1500 });
  assert.equal(await page.locator("#perclos-card").evaluate((element) => element.classList.contains("high-perclos")), true);
  const clearedTones = await page.evaluate(() => window.alertToneStarts);
  assert.equal(await page.locator("#signal-eyes small").textContent(), "Clear");
  await page.waitForTimeout(1600);
  assert.equal(await page.evaluate(() => window.alertToneStarts), clearedTones);
  await earThreshold.fill("0.65");
  await earThreshold.press("Tab");
  await page.locator('#notice[data-urgent="true"]').waitFor({ state: "visible" });
  await drivingMode.selectOption("parked");
  assert.equal(await page.locator("#notice").isHidden(), true);
  const parkedTones = await page.evaluate(() => window.alertToneStarts);
  await page.waitForTimeout(750);
  assert.equal(await page.evaluate(() => window.alertToneStarts), parkedTones);
  await page.waitForFunction(() => window.Chart.getChart("chart").scales.x.max > 30.5);
  const timeAxis = await page.evaluate(() => {
    const { min, max, ticks } = window.Chart.getChart("chart").scales.x;
    return { min, max, ticks: ticks.map(({ value, label }) => ({ value, label })) };
  });
  assert.ok(Math.abs(timeAxis.max - timeAxis.min - 30) < 1e-9);
  assert.ok(timeAxis.ticks.length >= 5);
  for (const [index, { value, label }] of timeAxis.ticks.entries()) {
    assert.equal(label, `${value} s`);
    assert.equal(value % 5, 0);
    if (index) assert.equal(value - timeAxis.ticks[index - 1].value, 5);
  }
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  assert.equal(await page.locator("#video").evaluate((element) => element.srcObject), null);
  assert.equal(await page.locator("#tracking").textContent(), "Offline");
  assert.equal(await page.locator("#signal-face small").textContent(), "Offline");

  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await page.locator("#feed-card").evaluate((element) => { element.requestFullscreen = undefined; });
  await page.getByRole("button", { name: "Full view", exact: true }).click();
  await page.locator("#feed-card.expanded").waitFor();
  assert.equal((await page.locator("#feed-card").boundingBox()).width, 390);
  assert.equal(await strip.isVisible(), true);
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Full view", exact: true }).waitFor();
  if (process.env.SCREENSHOT_DIR) {
    await page.screenshot({ path: join(process.env.SCREENSHOT_DIR, "mobile.png"), fullPage: true });
  }
  assert.deepEqual(errors, []);
  console.log("Chrome passed camera, calibration, full view, parked alarm suppression, urgent alarm, mute, alert clearing, CSV and mobile layout checks.");
} finally {
  await browser?.close();
  server.close();
  await rm(temp, { recursive: true, force: true });
}
