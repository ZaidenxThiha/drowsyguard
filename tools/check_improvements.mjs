import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { copyFile, mkdir } from "node:fs/promises";
import { chromium } from "playwright-core";
import { serve } from "./serve.mjs";

await copyFile("test_videos/low-light.mp4", "dist/test_videos/low-light.mp4");
const server = serve({ port: 0 });
let browser;
try {
  await new Promise(resolve => server.once("listening", resolve));
  const executablePath = [process.env.CHROME_PATH,
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium"].find(p => p && existsSync(p));
  browser = await chromium.launch({ executablePath });
  const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}`);
  await page.locator("#explain").check();
  await page.locator("#mesh").uncheck();
  await page.locator("#sample").click();
  await page.waitForFunction(() => document.getElementById("explain-ear").textContent.includes("Mean EAR:"));
  assert.match(await page.locator("#explain-mar").textContent(), /threshold/);
  assert.equal(await page.locator("#overlay").evaluate(c => c.getContext("2d").getImageData(0, 0, c.width, c.height).data.some(Boolean)), true);
  await page.locator("#mirror").uncheck();
  await page.locator("#mirror").check();
  await mkdir("tmp/evidence", { recursive: true });
  await page.screenshot({ path: "tmp/evidence/explanation.png", fullPage: true });
  // A known dark source tests warning onset independently of fixture exposure.
  const darkVideo = await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 160;
    const context = canvas.getContext("2d");
    const stream = canvas.captureStream(15);
    const recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
    const chunks = [];
    recorder.ondataavailable = e => chunks.push(e.data);
    const done = new Promise(resolve => recorder.onstop = resolve);
    recorder.start();
    const paint = setInterval(() => { context.fillStyle = "#080808"; context.fillRect(0, 0, 160, 160); }, 65);
    await new Promise(resolve => setTimeout(resolve, 4000));
    recorder.stop();
    await done;
    clearInterval(paint);
    stream.getTracks().forEach(track => track.stop());
    return Array.from(new Uint8Array(await new Blob(chunks).arrayBuffer()));
  });
  await page.locator("#file").setInputFiles({ name: "dark.webm", mimeType: "video/webm", buffer: Buffer.from(darkVideo) });
  await page.waitForFunction(() => document.getElementById("lighting-status").dataset.low === "true", null, { timeout: 15000 });
  await page.waitForFunction(() => !document.getElementById("tracking-warning").hidden, null, { timeout: 10000 });
  await page.screenshot({ path: "tmp/evidence/low-light.png", fullPage: true });
  await page.locator("#sample").click();
  await page.waitForFunction(() => document.getElementById("signal-face").dataset.state === "good");
  assert.equal(await page.locator("#tracking-warning").isVisible(), false);
  await page.locator("#stop").click();
  assert.equal(await page.locator("#lighting-status").textContent(), "Lighting: waiting for video.");
  assert.equal(await page.locator("#tracking-warning").isVisible(), false);
  assert.match(await page.locator("#explain-ear").textContent(), /Waiting/);
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await page.screenshot({ path: "tmp/evidence/explanation-mobile.png", fullPage: true });
  await page.locator("#reset-settings").click();
  assert.equal(await page.locator("#explain").isChecked(), false);
  assert.equal(await page.locator("#landmark-explanation").isVisible(), false);
  assert.deepEqual(errors, []);
  console.log("Passed: real model explanation, overlay without mesh, low-light fixture, stop reset, defaults and mobile layout.");
} finally {
  await browser?.close();
  server.close();
}
