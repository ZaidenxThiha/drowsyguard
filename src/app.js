import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { AttentionDetector, calibrationFrom, DEFAULTS, EVENT_LABELS } from "./core/detector.js";
import { poseSigns, wrapDegrees } from "./core/geometry.js";
import { computeMetrics } from "./core/metrics.js";
import { TrackingMonitor } from "./core/tracking.js";
import { LANDMARKS } from "./core/landmarks.js";
import { meanLuma, LightingMonitor } from "./core/lighting.js";
import { angleFromPoseMatrix, buildFaceModel, PoseFromLandmarks } from "./core/pose.js";

const byId = (id) => document.getElementById(id);
const video = byId("video");
const overlay = byId("overlay");
const ctx = overlay.getContext("2d");
const lightCanvas = document.createElement("canvas");
lightCanvas.width = lightCanvas.height = 32;
const lightContext = lightCanvas.getContext("2d", { willReadFrequently: true });
const lighting = new LightingMonitor();
const tracking = new TrackingMonitor();
let lastLighting = -Infinity;
let latestLandmarks;
const settings = { ...DEFAULTS };
const drivingMode = byId("driving-mode");
const warningLabels = {
  lookingAway: "Attention warning · Looking away",
  headDown: "Distraction warning · Head down",
  eyeClosure: "Urgent warning · Prolonged eye closure",
};
const axes = ["pitch", "yaw", "roll"];
const target = (path) => new URL(path, document.baseURI).href;
const format = (value, places = 0) => Number.isFinite(value) ? value.toFixed(places) : "—";

let resources;
let detector = new AttentionDetector();
let geometric;
let engine;
let model;
let audio;
let tone;
let urgentSound = false;
let nextToneAt = 0;
let stream;
let objectURL;
let source;
let generation = 0;
let callback = null;
let calibration;
let neutral;
let filtered;
let previousMediaTime;
let lastTimestamp = -Infinity;
let sessionStart;
let lastFrame;
let lastSample;
let lastDisplay;
let lastTracking = false;
let meanFps;
let meanInference;
let samples = [];
let events = [];

const series = [
  { label: "EAR", data: [], borderColor: "#8ee9c3", borderWidth: 2, pointRadius: 0 },
  { label: "MAR", data: [], borderColor: "#f8bf83", borderWidth: 2, pointRadius: 0 },
];
const CHART_WINDOW_SECONDS = 30;
const CHART_TICK_SECONDS = 5;
const chart = new window.Chart(byId("chart"), {
  type: "line",
  data: { datasets: series },
  options: {
    animation: false, responsive: true, maintainAspectRatio: false,
    parsing: false, normalized: true,
    plugins: {
      legend: { labels: { color: "#a0b0b5", usePointStyle: true, boxWidth: 8 } },
      tooltip: {
        callbacks: {
          title: ([point]) => point ? `${point.parsed.x.toFixed(1)} s` : "",
          label: ({ dataset, parsed }) => `${dataset.label}: ${format(parsed.y, 3)}`,
        },
      },
    },
    scales: {
      x: {
        type: "linear", min: 0, max: CHART_WINDOW_SECONDS,
        grid: { color: "#2a373c" },
        ticks: { color: "#a0b0b5", maxRotation: 0, callback: (value) => `${value} s` },
        afterBuildTicks(scale) {
          const first = Math.ceil(scale.min / CHART_TICK_SECONDS) * CHART_TICK_SECONDS;
          scale.ticks = [];
          for (let value = first; value <= scale.max; value += CHART_TICK_SECONDS) {
            scale.ticks.push({ value });
          }
        },
      },
      y: { min: 0, suggestedMax: .6, grid: { color: "#2a373c" }, ticks: { color: "#a0b0b5" } },
    },
  },
});

function showTracking(text, tone = "idle") {
  const element = byId("tracking");
  if (element.textContent !== text) element.textContent = text;
  element.dataset.tone = tone;
}

function showNotice(message = "", urgent = false) {
  const element = byId("notice");
  if (element.textContent !== message) element.textContent = message;
  if (element.dataset.urgent !== String(urgent)) element.dataset.urgent = String(urgent);
  element.hidden = !message;
}

function initialize() {
  resources ??= (async () => {
    const files = await FilesetResolver.forVisionTasks(target("./wasm"));
    const csv = await fetch(target("./assets/data/canonical_face_model.csv"));
    if (!csv.ok) throw new Error("The canonical face model could not be loaded.");
    model = buildFaceModel((await csv.text()).trim().split(/\r?\n/).map((line) => {
      const [x, y, z] = line.split(",").map(Number);
      return { x, y, z };
    }));
    engine = await FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: target("./assets/models/face_landmarker.task"), delegate: "CPU" },
      runningMode: "VIDEO", numFaces: 1, outputFacialTransformationMatrixes: true,
    });
  })().catch((error) => {
    resources = null;
    throw error;
  });
  return resources;
}

function prepareAudio() {
  if (!byId("sound").checked) return;
  try {
    const AudioContext = window.AudioContext ?? window.webkitAudioContext;
    audio ??= new AudioContext();
    void audio.resume().catch(() => {});
  } catch { /* Visual alerts still work. */ }
}

function beep(start, urgent) {
  const oscillator = audio.createOscillator();
  const gain = audio.createGain();
  oscillator.frequency.value = urgent ? 980 : 760;
  gain.gain.setValueAtTime(0.0001, start);
  gain.gain.exponentialRampToValueAtTime(.12, start + .025);
  gain.gain.exponentialRampToValueAtTime(.0001, start + .24);
  oscillator.connect(gain).connect(audio.destination);
  oscillator.start();
  oscillator.stop(start + .25);
  tone = oscillator;
  oscillator.onended = () => {
    oscillator.disconnect();
    gain.disconnect();
    if (tone === oscillator) tone = null;
  };
}

function stopTone() {
  tone?.stop();
  tone = null;
}

function updateAlertSound(alerts) {
  if (!alerts.length || !byId("sound").checked || audio?.state !== "running") {
    stopAlertSound();
    return;
  }
  const urgent = alerts.includes("eyeClosure");
  if (urgent !== urgentSound) {
    stopAlertSound();
    urgentSound = urgent;
  }
  const now = audio.currentTime;
  if (now < nextToneAt) return;
  stopTone();
  beep(now, urgent);
  nextToneAt = now + (urgent ? .4 : .75);
}

function stopAlertSound() {
  stopTone();
  nextToneAt = 0;
  urgentSound = false;
}

function updateSignal(key, label, state = "idle") {
  const tile = byId(`signal-${key}`);
  if (tile.dataset.state !== state) tile.dataset.state = state;
  const detail = tile.querySelector("small");
  if (detail.textContent !== label) detail.textContent = label;
}

function renderSignals(status) {
  byId("mode-guidance").hidden = drivingMode.value !== "parked";
  updateSignal("face", lastTracking ? "Detected" : source ? "Searching" : "Offline",
    lastTracking ? "good" : source ? "pending" : "idle");
  updateSignal("calibration", calibration ? "In progress" : neutral ? "Ready" : "Not set",
    calibration ? "pending" : neutral ? "good" : "idle");

  const monitoring = lastTracking && !calibration && status;
  for (const [tile, rule] of [["eyes", "eyeClosure"], ["away", "lookingAway"], ["down", "headDown"]]) {
    const active = monitoring && status.alerts.includes(rule);
    const label = active ? (rule === "eyeClosure" ? "Urgent" : "Alert")
      : source && drivingMode.value === "parked" ? "Paused" : monitoring ? "Clear" : "—";
    updateSignal(tile, label, active ? "alert" : "idle");
  }
  const yawning = monitoring && status.yawning;
  updateSignal("yawn", yawning ? "Detected" : monitoring ? "Clear" : "—", yawning ? "pending" : "idle");
  const history = monitoring && status.valid >= 15_000;
  updateSignal("history", history ? (status.perclos * 100).toFixed(1) + "%" : monitoring ? "Collecting" : "—",
    monitoring && status.highPerclos ? "alert" : "idle");
}

function renderMetrics(metrics, status) {
  byId("ear").textContent = format(metrics?.ear, 3);
  byId("mar").textContent = format(metrics?.mar, 3);
  byId("perclos").textContent = status?.valid ? format(status.perclos * 100, 1) + "%" : "—";
  byId("perclos-card").classList.toggle("high-perclos", Boolean(status?.highPerclos));
  byId("perclos-label").textContent = status?.highPerclos ? "High PERCLOS · 30 s" : "PERCLOS · 30 s";
  for (const axis of axes) byId(axis).textContent = metrics && Number.isFinite(metrics[axis]) ? format(metrics[axis], 1) + "°" : "—";
  byId("yawns").textContent = detector.yawns;
  byId("blink-count").textContent = detector.blinks + (detector.blinks === 1 ? " blink" : " blinks");
  byId("fps").textContent = format(source ? meanFps : undefined, 1) + " FPS";
  byId("inference").textContent = format(source ? meanInference : undefined, 1) + " ms inference";
}

function cancelCalibration(message = "Look straight ahead with eyes open and mouth relaxed.") {
  calibration = null;
  byId("calibration-info").textContent = message;
  byId("calibrate").textContent = "Calibrate · 10 seconds";
}

function stop(message = "Offline", error = "") {
  generation++;
  source = null;
  updateAlertSound([]);
  lastTracking = false;
  tracking.reset();
  byId("tracking-warning").hidden = true;
  latestLandmarks = null;
  lighting.reset();
  lastLighting = -Infinity;
  byId("lighting-status").textContent = "Lighting: waiting for video.";
  byId("lighting-status").dataset.low = "false";
  byId("lighting-status").removeAttribute("title");
  updateExplanation(null);
  if (callback !== null) {
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callback);
    else cancelAnimationFrame(callback);
    callback = null;
  }
  video.pause();
  for (const track of stream?.getTracks() ?? []) track.stop();
  stream = null;
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = null;
  detector.interrupt();
  if (calibration) cancelCalibration("Calibration ended with the session.");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  byId("placeholder").hidden = false;
  byId("stop").disabled = true;
  byId("calibrate").disabled = true;
  showNotice(error);
  showTracking(message, error ? "warn" : "idle");
  renderMetrics(null, null);
  renderSignals();
}

function clearSession() {
  geometric = new PoseFromLandmarks({ model3D: model });
  detector = new AttentionDetector();
  detector.setDriving(drivingMode.value === "moving");
  neutral = null;
  filtered = null;
  previousMediaTime = undefined;
  sessionStart = undefined;
  lastFrame = undefined;
  lastSample = -Infinity;
  lastDisplay = -Infinity;
  meanFps = undefined;
  meanInference = undefined;
  samples = [];
  events = [];
  byId("events").replaceChildren();
  byId("event-count").textContent = "0 EVENTS";
  byId("empty-log").hidden = false;
  byId("export").disabled = true;
  cancelCalibration();
  for (const dataset of series) dataset.data.length = 0;
  chart.options.scales.x.min = 0;
  chart.options.scales.x.max = CHART_WINDOW_SECONDS;
  chart.update("none");
  renderMetrics(null, null);
}

async function start(kind, file) {
  stop();
  const id = generation;
  prepareAudio();
  showTracking("Loading model…");
  byId("stop").disabled = false;
  try {
    await initialize();
    if (id !== generation) return;
    if (kind === "camera") {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access needs HTTPS or localhost.");
      const incoming = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
      });
      if (id !== generation) {
        for (const track of incoming.getTracks()) track.stop();
        return;
      }
      stream = incoming;
      video.srcObject = stream;
      for (const track of stream.getVideoTracks()) {
        track.addEventListener("ended", () => {
          if (id === generation) stop("Camera disconnected");
        });
      }
    } else if (kind === "file") {
      objectURL = URL.createObjectURL(file);
      video.src = objectURL;
    } else {
      video.src = target("./test_videos/portrait.mp4");
    }

    await video.play();
    if (id !== generation) return;
    source = kind;
    byId("feed-heading").textContent = { camera: "Camera feed", file: "Video playback", sample: "Sample playback" }[kind];
    clearSession();
    byId("placeholder").hidden = true;
    showTracking("Detecting face…");
    schedule();
  } catch (error) {
    if (id !== generation) return;
    const detail = {
      NotAllowedError: "Camera access was declined. Enable it in the browser or open a video.",
      NotFoundError: "No camera found. Open a video or try the sample.",
      NotReadableError: "The camera is unavailable. Close other apps using it and retry.",
      NotSupportedError: "This video could not be played. Try an MP4 or WebM file.",
    }[error.name];
    stop("Could not start", detail ?? (error.message || "Loading failed. Try again."));
  }
}

function smooth(metrics, now) {
  const alpha = !filtered || !settings.smoothing ? 1 : 1 - Math.exp(-(now - filtered.time) / settings.smoothing);
  const values = {};
  for (const [key, value] of Object.entries(metrics)) {
    const prior = filtered?.values[key];
    const delta = value - prior;
    values[key] = Number.isFinite(prior) && Number.isFinite(value)
      ? prior + alpha * (axes.includes(key) ? wrapDegrees(delta) : delta)
      : value;
  }
  filtered = { time: now, values };
  return values;
}

function updateCalibration(raw, time) {
  if (!calibration) return;
  if (raw && axes.every((axis) => Number.isFinite(raw[axis]))) {
    if (time - calibration.last >= 65) {
      calibration.samples.push(raw);
      calibration.last = time;
    }
  }
  const remaining = Math.ceil((calibration.until - time) / 1000);
  if (remaining > 0) {
    byId("calibrate").textContent = `Calibrating · ${remaining} s`;
    return;
  }
  const result = calibration.samples.length >= 60 ? calibrationFrom(calibration.samples) : null;
  if (!result) {
    cancelCalibration("Calibration needs a clear, forward-facing view. Try again.");
    return;
  }
  for (const key of ["earThreshold", "marThreshold"]) {
    settings[key] = result[key];
    byId(key).value = result[key];
  }
  neutral = result.neutral;
  filtered = null;
  detector.interrupt();
  cancelCalibration("Calibration complete. Thresholds and neutral pose updated.");
  logEvent(time, "calibration", "Calibration complete");
}

function logEvent(time, key, label = EVENT_LABELS[key]) {
  const seconds = (time - sessionStart) / 1000;
  events.push({ seconds, key });
  const item = document.createElement("li");
  const stamp = document.createElement("time");
  stamp.textContent = seconds.toFixed(1) + " s";
  item.append(stamp, document.createTextNode(label));
  byId("events").prepend(item);
  if (byId("events").children.length > 100) byId("events").lastElementChild.remove();
  byId("empty-log").hidden = true;
  byId("event-count").textContent = events.length + (events.length === 1 ? " EVENT" : " EVENTS");
}

function plotAndLog(now, metrics, status, cost) {
  if (now - lastSample < 195) return;
  lastSample = now;
  const seconds = (now - sessionStart) / 1000;
  const max = Math.max(CHART_WINDOW_SECONDS, seconds);
  const min = max - CHART_WINDOW_SECONDS;
  for (const [index, key] of ["ear", "mar"].entries()) {
    const values = series[index].data;
    values.push({ x: seconds, y: metrics?.[key] ?? null });
    // Keep one point before the edge so the line reaches the window boundary.
    while (values[1]?.x <= min) values.shift();
  }
  chart.options.scales.x.min = min;
  chart.options.scales.x.max = max;
  chart.update("none");
  samples.push({
    seconds, source, tracking: Boolean(metrics), metrics, perclos: status.valid ? status.perclos : null,
    cost, fps: meanFps, method: byId("method").value, ...settings,
  });
  byId("export").disabled = false;
}

function draw(landmarks, width, height) {
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  ctx.clearRect(0, 0, width, height);
  if (!landmarks) return;
  ctx.fillStyle = "#a0f7cb";
  const size = Math.max(1.5, width / 550);
  if (byId("mesh").checked) {
    for (const p of landmarks.slice(0, 468)) ctx.fillRect(p.x * width, p.y * height, size, size);
  }
  if (!byId("explain").checked) return;
  const segment = (a, b, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, width / 400);
    ctx.beginPath();
    ctx.moveTo(landmarks[a].x * width, landmarks[a].y * height);
    ctx.lineTo(landmarks[b].x * width, landmarks[b].y * height);
    ctx.stroke();
  };
  const ids = new Set();
  for (const eye of [LANDMARKS.rightEye, LANDMARKS.leftEye]) {
    for (const [a, b] of [[eye.outer, eye.inner], [eye.top1, eye.bottom2], [eye.top2, eye.bottom1]]) {
      segment(a, b, "#69e7e5"); ids.add(a); ids.add(b);
    }
  }
  const mouth = LANDMARKS.mouth;
  for (const [a, b] of [[mouth.innerTop, mouth.innerBottom], [mouth.innerLeft, mouth.innerRight]]) {
    segment(a, b, "#ffc17a"); ids.add(a); ids.add(b);
  }
  ctx.font = `bold ${Math.max(11, width / 85)}px sans-serif`;
  for (const id of ids) {
    const p = landmarks[id];
    ctx.save();
    ctx.translate(p.x * width, p.y * height);
    // The preview mirrors the canvas; reverse label text to keep it readable.
    if (byId("mirror").checked) ctx.scale(-1, 1);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#101619";
    ctx.strokeText(String(id), 4, -4);
    ctx.fillStyle = "white";
    ctx.fillText(String(id), 4, -4);
    ctx.restore();
  }
}

function updateExplanation(landmarks) {
  if (!landmarks) {
    for (const key of ["ear", "mar"]) byId(`explain-${key}`).textContent = "Waiting for a tracked face.";
    return;
  }
  if (!byId("explain").checked) return;
  const distance = (a, b) => Math.hypot((landmarks[a].x - landmarks[b].x) * video.videoWidth,
    (landmarks[a].y - landmarks[b].y) * video.videoHeight);
  const eyeText = (eye) => {
    const a = distance(eye.top1, eye.bottom2), b = distance(eye.top2, eye.bottom1), w = distance(eye.outer, eye.inner);
    return `(${format(a, 1)} + ${format(b, 1)}) / (2 × ${format(w, 1)}) = ${format(w > 0 ? (a + b) / (2 * w) : NaN, 3)}`;
  };
  const raw = computeMetrics(landmarks, { aspect: video.videoWidth / video.videoHeight });
  byId("explain-ear").textContent = `Right eye: ${eyeText(LANDMARKS.rightEye)}. Left eye: ${eyeText(LANDMARKS.leftEye)}. Mean EAR: ${format(raw.ear, 3)}; closure threshold: ${format(settings.earThreshold, 3)}. Distances in pixels.`;
  const m = LANDMARKS.mouth;
  byId("explain-mar").textContent = `${format(distance(m.innerTop, m.innerBottom), 1)} / ${format(distance(m.innerLeft, m.innerRight), 1)} = ${format(raw.mar, 3)}; yawn threshold: ${format(settings.marThreshold, 3)}. Distances in pixels.`;
}

function updateLighting(time, landmarks) {
  if (time - lastLighting < 250) return;
  lastLighting = time;
  const width = video.videoWidth, height = video.videoHeight;
  // Fall back to the central view when tracking is lost, not the background edges.
  let x = .25, y = .2, w = .5, h = .6;
  if (landmarks) {
    const points = landmarks.slice(0, 468);
    const left = Math.max(0, Math.min(...points.map(p => p.x)));
    const top = Math.max(0, Math.min(...points.map(p => p.y)));
    const right = Math.min(1, Math.max(...points.map(p => p.x)));
    const bottom = Math.min(1, Math.max(...points.map(p => p.y)));
    x = left; y = top; w = right - left; h = bottom - top;
  }
  const label = byId("lighting-status");
  if (!(w > 0 && h > 0)) { lighting.reset(); label.dataset.low = "false"; label.textContent = "Lighting: face region unavailable."; return; }
  try {
    lightContext.drawImage(video, x * width, y * height, w * width, h * height, 0, 0, 32, 32);
    const brightness = meanLuma(lightContext.getImageData(0, 0, 32, 32).data);
    const low = lighting.update(time, brightness);
    label.dataset.low = String(low);
    label.title = `Image brightness: ${format(brightness, 0)}/255. Low-light trigger: below 40 for 1 s. Brightness alone does not verify eye or mouth measurement accuracy.`;
    label.textContent = low
      ? "Low light · Monitoring continues"
      : `Lighting: Normal${landmarks ? "" : " · No face tracked"}`;
  } catch {
    lighting.reset(); label.dataset.low = "false"; label.textContent = "Lighting check unavailable for this video.";
  }
}

function schedule() {
  callback = video.requestVideoFrameCallback ? video.requestVideoFrameCallback(frame) : requestAnimationFrame(frame);
}

function frame(browserTime, metadata) {
  callback = null;
  if (!source) return;
  if (video.ended) {
    stop("Playback finished");
    return;
  }
  const mediaTime = metadata?.mediaTime ?? video.currentTime;
  if (video.readyState < 2 || mediaTime === previousMediaTime) {
    schedule();
    return;
  }
  const now = source === "camera" ? browserTime : mediaTime * 1000;
  previousMediaTime = mediaTime;
  sessionStart ??= now;
  const delta = lastFrame === undefined ? 0 : browserTime - lastFrame;
  if (delta > 0 && delta < 1000) meanFps = meanFps === undefined ? 1000 / delta : .9 * meanFps + .1 * 1000 / delta;
  if (delta >= 500) {
    detector.interrupt();
    filtered = null;
    geometric.reset();
  }
  lastFrame = browserTime;
  const started = performance.now();
  const stamp = Math.max(browserTime, lastTimestamp + .001);
  lastTimestamp = stamp;
  let landmarks;
  let matrix;
  try {
    const result = engine.detectForVideo(video, stamp);
    landmarks = result.faceLandmarks[0];
    matrix = result.facialTransformationMatrixes[0]?.data;
  } catch (error) {
    stop("Tracking stopped", error.message || "The detector stopped responding.");
    return;
  }
  const cost = performance.now() - started;
  meanInference = meanInference === undefined ? cost : .9 * meanInference + .1 * cost;
  const { videoWidth: width, videoHeight: height } = video;
  let metrics = null;
  let raw;
  let relative;
  if (landmarks) {
    const facial = computeMetrics(landmarks, { aspect: width / height });
    let pose = matrix ? angleFromPoseMatrix(matrix) : {};
    if (byId("method").value === "geometric") {
      try {
        const fit = geometric.estimate(landmarks, width, height);
        pose = fit.reproj <= Math.max(5, width * .015) ? fit : {};
      } catch {
        geometric.reset();
        pose = {};
      }
    }
    raw = { ear: facial.ear, mar: facial.mar, ...Object.fromEntries(axes.map((axis) => [axis, pose[axis]])) };
    relative = Object.fromEntries(axes.map((axis) => [axis, wrapDegrees(raw[axis] - (neutral?.[axis] ?? 0))]));
    metrics = smooth({ ear: raw.ear, mar: raw.mar, ...relative }, now);
  } else {
    filtered = null;
    geometric.reset();
  }
  lastTracking = Boolean(landmarks);
  byId("tracking-warning").hidden = !tracking.update(now, lastTracking);
  latestLandmarks = landmarks;
  updateLighting(now, landmarks);
  updateCalibration(raw, now);
  const status = detector.update(now, !calibration && metrics ? { ...metrics, rawEar: raw.ear, rawPose: relative } : null, settings);
  for (const key of status.events) logEvent(now, key);
  showTracking(landmarks ? (status.alerts.length ? "Attention alert" : "Face tracked") : "Face not found",
    landmarks && !status.alerts.length ? "good" : "warn");
  showNotice(status.alerts.map((key) => warningLabels[key]).join(" · "), status.alerts.includes("eyeClosure"));
  updateAlertSound(status.alerts);
  renderSignals(status);
  draw(landmarks, width, height);
  if (browserTime - lastDisplay >= 95) {
    updateExplanation(landmarks);
    lastDisplay = browserTime;
    renderMetrics(metrics ? { ...metrics, ...poseSigns(metrics, byId("mirror").checked) } : null, status);
    byId("calibrate").disabled = !lastTracking || Boolean(calibration) || source === "sample";
  }
  plotAndLog(now, metrics, status, cost);
  schedule();
}

byId("camera").addEventListener("click", () => void start("camera"));
byId("sample").addEventListener("click", () => void start("sample"));
byId("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (file) void start("file", file);
});
byId("stop").addEventListener("click", () => stop());
drivingMode.addEventListener("change", () => {
  const moving = drivingMode.value === "moving";
  byId("mode-guidance").hidden = moving;
  detector.setDriving(moving);
  if (moving && source) prepareAudio();
  stopAlertSound();
  if (!source) return;
  showNotice();
  if (lastTracking) showTracking("Face tracked", "good");
  renderSignals();
});
const feed = byId("feed-card");
const fullView = byId("full-view");

function updateFullViewLabel() {
  const expanded = document.fullscreenElement === feed || feed.classList.contains("expanded");
  fullView.textContent = expanded ? "Exit full view" : "Full view";
}

function closeExpandedView() {
  feed.classList.remove("expanded");
  updateFullViewLabel();
  fullView.focus();
}

fullView.addEventListener("click", async () => {
  if (document.fullscreenElement === feed) {
    await document.exitFullscreen();
  } else if (feed.classList.contains("expanded")) {
    closeExpandedView();
  } else {
    try {
      await feed.requestFullscreen();
    } catch {
      feed.classList.add("expanded");
      updateFullViewLabel();
    }
  }
});
document.addEventListener("fullscreenchange", updateFullViewLabel);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && feed.classList.contains("expanded")) closeExpandedView();
});
video.addEventListener("ended", () => { if (source) stop("Playback finished"); });
video.addEventListener("error", () => {
  if (source) stop("Playback failed", "Try a different video file.");
});
window.addEventListener("pagehide", () => stop());
byId("mirror").addEventListener("change", updateMirror);
function updateMirror() { byId("viewport").classList.toggle("mirror", byId("mirror").checked); }
updateMirror();
byId("sound").addEventListener("change", () => {
  if (byId("sound").checked) prepareAudio();
  else stopAlertSound();
});
byId("mesh").addEventListener("change", () => {
  draw(latestLandmarks, overlay.width, overlay.height);
});
byId("explain").addEventListener("change", () => {
  byId("landmark-explanation").hidden = !byId("explain").checked;
  updateExplanation(latestLandmarks);
  draw(latestLandmarks, overlay.width, overlay.height);
});
byId("method").addEventListener("change", () => {
  neutral = null;
  filtered = null;
  detector.interrupt();
  geometric?.reset();
  cancelCalibration("Pose estimator changed. Calibrate to set a new neutral pose.");
});
byId("calibrate").addEventListener("click", () => {
  if (!lastTracking || !source || source === "sample" || calibration) return;
  detector.interrupt();
  calibration = { until: (source === "camera" ? lastFrame : video.currentTime * 1000) + 10_000, samples: [], last: -Infinity };
  byId("calibrate").disabled = true;
  byId("calibrate").textContent = "Calibrating · 10 s";
});
for (const key of Object.keys(DEFAULTS)) {
  byId(key).addEventListener("change", (event) => {
    if (event.target.value && event.target.checkValidity()) {
      settings[key] = Number(event.target.value);
      detector.interrupt();
    } else event.target.value = settings[key];
  });
}
byId("reset-settings").addEventListener("click", () => {
  byId("explain").checked = false;
  byId("landmark-explanation").hidden = true;
  Object.assign(settings, DEFAULTS);
  for (const [key, value] of Object.entries(DEFAULTS)) byId(key).value = value;
  for (const key of ["mesh", "mirror", "sound"]) byId(key).checked = true;
  byId("method").value = "matrix";
  detector.interrupt();
  geometric?.reset();
  neutral = null;
  filtered = null;
  updateMirror();
  cancelCalibration();
});
byId("export").addEventListener("click", () => {
  const header = "row_type,elapsed_s,source,face_tracked,ear,mar,perclos,pitch_deg,yaw_deg,roll_deg,inference_ms,fps,pose_estimator,ear_threshold,mar_threshold,yaw_limit_deg,smoothing_ms,event";
  const rows = samples.map((s) => [
    "sample", s.seconds.toFixed(3), s.source, Number(s.tracking), s.metrics?.ear, s.metrics?.mar, s.perclos,
    ...axes.map((axis) => s.metrics?.[axis]), s.cost, s.fps, s.method,
    s.earThreshold, s.marThreshold, s.yawThreshold, s.smoothing, "",
  ]);
  for (const event of events) rows.push(["event", event.seconds.toFixed(3), ...Array(15).fill(""), event.key]);
  rows.sort((a, b) => Number(a[1]) - Number(b[1]));
  const csv = [header, ...rows.map((row) => row.map((cell) => cell == null || Number.isNaN(cell) ? "" : cell).join(","))].join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "drowsyguard-session.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

byId("calibration-shortcut").addEventListener("click", (event) => {
  event.preventDefault();
  const heading = byId("settings-heading");
  heading.tabIndex = -1;
  heading.scrollIntoView({ behavior: "smooth", block: "start" });
  heading.focus({ preventScroll: true });
});