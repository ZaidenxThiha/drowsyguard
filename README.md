# DrowsyGuard

DrowsyGuard is a computer vision midterm project by Thiha Aung and Thin Lei Sandi. It uses MediaPipe Face Landmarker to track eye closure, yawns and head movement from a webcam or video file. Frames, landmarks and session logs stay in the browser. This is a classroom prototype for use while stationary.

[Open the demo](https://zaidenxthiha.github.io/drowsyguard/)

## Midterm report and demo

Read the [Word report](docs/DrowsyGuard%20Midterm%20Report.docx) for the comparison of dlib’s 68-point cascaded regression, MediaPipe’s dense landmark tracking, and 3D morphable model fitting. The interactive application uses MediaPipe. The dlib pipeline is included as a separate benchmark, and the report covers 3DMM as theory.

In the submission ZIP, extract the whole folder and run `node tools/serve.mjs` from its root using Node.js 22. Open `http://127.0.0.1:4173` in Chrome. The ZIP includes the built site, model, and sample video. Select **Try sample** to inspect the mesh, then choose **Start camera**, calibrate, and select **Moving (demo)** for the alert demonstration. While seated, hold a left or right turn, then look upward. Return to neutral between trials. Close your eyes until the alarm repeats, then reopen them while facing forward and listen for the sound to stop. The portrait sample demonstrates tracking only.

## Run locally

Install Node.js 22 and run:

```sh
npm ci
npm start
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). The camera requires localhost or HTTPS. The model, JavaScript and WASM files are served by the same site. Local use after setup requires no external model requests.

1. Choose **Start camera**, **Open video** or **Try sample**. The sample is a short portrait clip for checking tracking and the overlay.
2. For your camera, face forward with your eyes open and mouth relaxed, then select **Calibrate · 10 seconds**. Calibration updates EAR and MAR thresholds and sets the neutral pose for the selected estimator.
3. Select **Moving (demo)** under **Vehicle mode** to enable driving warnings during a stationary demonstration. **Parked** is the initial mode and silences driving warnings while facial monitoring continues. The selector represents vehicle motion manually.
4. View the signal chart and session events. Use **Export session CSV** to save the time series and detected events. The export remains available when the source stops or a clip ends.

In Moving mode, a brief mirror-style head turn leaves the app monitoring. A sustained sideways or upward turn gives an attention warning, and sustained head-down posture gives a distraction warning. These warnings repeat every 0.75 seconds. Prolonged eye closure gives an urgent warning with a higher tone every 0.4 seconds. Sound stops when all active warnings clear or the mode switches to Parked. The PERCLOS card shows eye closure over the previous 30 seconds and can remain highlighted silently after the eyes reopen.

The look-away alert starts timing at an 18° turn up, left, right, or diagonally upward. Small fluctuations down to 15° preserve the timer. After one second, a smoothed reading at or above 18° confirms the alert. It clears when your head returns inside 15°. After calibration, the angle is measured from your straight-ahead pose. Adjust the trigger angle under **Settings → Look-away angle**. Sustained downward pitch uses the head-down rule.

The 468-point overlay uses the canonical face surface. The MediaPipe task also predicts 10 iris points. Settings include thresholds, smoothing, mirrored display, sound, and a choice between MediaPipe's pose matrix and an independent seven-point geometric fit.

![DrowsyGuard tracking the portrait fixture](docs/dashboard.png)

## Verification and evaluation

## Lighting and landmark explanations

The lighting status beneath the camera controls checks a small face bounding-box crop four times per second. If tracking is lost, it checks the central video region instead. Sustained mean image brightness below 40/255 shows a low-light warning after one second; recovery requires brightness at least 55/255 for one second. These are camera-dependent heuristic values, not lux measurements or a guarantee of landmark accuracy. Backlighting, exposure and face appearance can affect the result. The warning does not suppress attention alerts or calibration.

Enable **Explain facial landmarks** below the feed to highlight the eye distances in cyan and inner mouth distances in orange, with MediaPipe point IDs. The panel shows pixel-distance substitutions for each eye's EAR, the mean EAR, MAR and the current thresholds. The explanation uses raw measurements, so it may differ slightly from the smoothed dashboard. It also works with Face mesh disabled. Stop clears live calculations; Reset defaults switches explanation mode off.

## Running verification

```sh
npm test
npm run verify:web    # Chrome or Chromium and FFmpeg required
node tools/benchmark.mjs
```

Set `CHROME_PATH` if the browser is installed in a nonstandard location. The browser check covers the actual MediaPipe model, sample playback, upload, a simulated camera stream, calibration, CSV, and responsive layout.

For the dlib benchmark, install `dlib` and `opencv-python-headless` in a Python environment. Get the compressed 68-point predictor from [dlib](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) and unpack it. See the [dlib example](https://dlib.net/face_landmark_detection.py.html) for the training data's usage terms.

```sh
python tools/benchmark_dlib.py --predictor /path/to/shape_predictor_68_face_landmarks.dat
```

The benchmark scripts record one timing and face-presence result per frame. Browser timings cover `detectForVideo`. Python timings cover grayscale conversion, face detection and the predictor when a face is found. Both exclude video decode, chart updates and rendering. The fixture videos are short controlled transformations of a still image plus a no-face control. Alert logic is exercised separately using scripted input signals. The fixtures support coverage and timing measurements. Driver-level precision and recall require annotated participant video.

## Deployment

`npm run build` writes the static demo to `dist/`. The included GitHub Actions workflow deploys that directory to GitHub Pages when the repository's Pages source is set to **GitHub Actions**.

## Credits

- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) and [canonical face mesh](https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/modules/face_geometry/data), Google.
- [Chart.js](https://www.chartjs.org/), under the MIT license. See its bundled license.
- Portrait fixtures adapted from NASA's photo of Eileen Collins as distributed in [scikit-image's example data](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut). See [fixture details](test_videos/README.md).

Tracking loss lasting two seconds shows a visual warning above the video. It clears immediately when a face is found and resets on Stop or source changes. Brief losses do not warn. This warning is independent of Parked mode and does not sound a drowsiness alarm.
