# Face me

*and I might agree*

A browser app that finds faces in photos and in the live camera, traces their features in 3D and reads expressions and head gestures. Several faces at once, each with its own number and colour. Everything runs on your device and nothing is uploaded. The 3D tracking is the groundwork for 3D masks over the faces, which will come in a later version.

**Live at:** [face-me.michels.world](https://face-me.michels.world)

## Features

### Start
- **Live camera**: starts the camera (front camera first) and shows the results right away.
- **Photo**: tap to choose a picture, drag and drop it (anywhere on the page), or paste it with Ctrl+V. JPG, PNG, WebP, AVIF and GIF work; EXIF orientation is respected and very large photos are scaled to at most 4096 px on the long side.
- The first start loads the face model and the detection engine (about 18 MB). After that the app works offline.

### Face features
- **478 points per face in 3D**: face outline, brows, eyes, irises, lips and the whole face mesh.
- Layers on the picture, each switched on or off with a chip below it: **Mesh** (the full 3D net), **Contours** (outline, brows, eyes, lips), **Irises**, **Points**, **Axes** (head direction: red sideways, green up, blue out of the face) and **Labels** (number and current chips above the head).
- **Several faces**: a badge shows how many faces are found. In the camera each face keeps its number and colour while it moves (tracking by position and size). In photos faces are numbered from left to right.
- Tap a face, or its card, to select it for the 3D view.

### Expressions
- Read from the 52 values of the face muscles (blendshapes) that the model gives per face: **Smile, Laugh, Mouth open, Surprised, Brows up, Frown, Kiss, Cheeks puffed, Squint, Sneer, Lips pressed, Eyes closed** and **Wink** (left/right is taken from the eye shapes, so it is the person's own eye).
- Thresholds with hysteresis and light smoothing in the camera, so chips don't flicker.
- Every face card shows the five strongest values as bars; *All 52 values* opens the complete list.

### Head gestures
- **Nod — yes** and **Shake — no**: detected from the head's turns around its own axes, i.e. the turn between two frames `ΔR = R_prevᵀ · R`, integrated over the last 1.6 s. A nod needs two turning points of at least 6° around the nodding axis, which must clearly lead over the other two axes. So nodding still counts while the head is tilted, and rocking the camera or the head sideways doesn't count as a nod.
- **Tilt ←/→** (over 15°), **Turned ←/→** (over 25°), **Looking up / down**: shown while the pose is held, also in photos. Directions are as seen on the screen.
- Each face card shows the head pose as **Turn**, **Up / down** and **Tilt** in degrees.

### 3D view
- The selected face as a wireframe in 3D that can be turned with the mouse or a finger (double-tap resets). Near edges are bright, far edges faint.
- **Frontal** (on by default) takes the head pose out (the inverse of the head rotation), so only the shape of the face itself is left.

### Photos: thorough scan
- The face detector inside the model is made for faces that fill a good part of the picture (selfies, webcams). Group photos are therefore scanned in addition in overlapping tiles (2×2, 3×3 and 4×4, a third overlap; small tiles are scaled up to at least 480 px). Faces cut off by a tile border are left to other tiles, and duplicates are merged by overlap. Up to 30 faces per photo.
- Can be switched off in **Settings** (then only the whole picture is searched).

### Camera
- Mirror toggle (front camera mirrored by default), **switch camera** (when there are several), **pause**, choice of 480p / 720p / 1080p.
- The badge shows frames per second, detections per second, the time per detection and where it runs (GPU/CPU).
- **Snapshot**: saves the picture with all drawn layers as PNG (camera and photos).

### General
- Dark mode by default, light mode via the menu; Settings, Help and About in the menu; fullscreen toggle in the header.
- **Settings**: faces at once in the camera (1–8, default 4), processing (Auto / GPU / CPU), camera resolution, own thread (Web Worker) on/off, smoothing, thorough photo scan, mirroring. Saved in the browser.
- Back button (phones) closes an open window, then goes from the viewer back to the start screen.
- Installable as an app (PWA) and works offline after the first visit.

## How it works

Face me is vanilla HTML/CSS/JS without a build step. The only third-party code is **MediaPipe Tasks Vision** (Google, Apache License 2.0, version 1.4.0) with its **Face Landmarker** model, both included in the repository (`vendor/mediapipe/`, `models/`) so that no request goes to another site.

- **`engine.js`**: wraps the FaceLandmarker. It imports the WebAssembly loader (the ES-module variant `vision_wasm_module_internal.js`) itself and hands it to MediaPipe, so the same file works in a module worker and on the main thread. Uses the **GPU** (WebGL2; in the worker on an `OffscreenCanvas`) and falls back to the **CPU** (WebAssembly with SIMD, XNNPACK). There is one landmarker per running mode (video for the camera, image for photos), each made on first use, so switching never rebuilds a graph. Results are packed into flat `Float32Array`s (landmarks, blendshapes, 4×4 matrices) that are transferred without copying.
- **`detector.worker.js` / `detector.js`**: the detection runs in a **Web Worker** (its own thread), so the page stays smooth. Camera frames are sent as transferred `ImageBitmap`s (at most 1280 px). **Latest frame only**: while the worker is busy, new frames are not queued, only drawn. If the worker can't start, `detector.js` runs the engine on the main thread instead (with the same interface).
- **`scan.js`**: the thorough photo scan in tiles (see above).
- **`analysis.js`**: tracking (stable ids by position and size), head pose from the facial transformation matrix (camera space: x right, y up, z towards the viewer), expressions from the blendshapes, head gestures from turns around the head's own axes.
- **`overlay.js`**: draws mesh, contours, irises, points, axes and labels onto the canvas (the connection lists come from MediaPipe).
- **`view3d.js`**: the 3D view: own small orthographic projection on a 2D canvas, edges grouped in depth bands.
- **`app.js`**: the UI: start screen, camera (`getUserMedia`, `requestVideoFrameCallback`) and photos, render loop, face cards, settings and snapshot. The video is drawn at full frame rate; the overlay uses the newest result.
- **Masks later**: `app.js` exports `renderHooks`. Functions in it are called after the picture and before the overlay with `(ctx, faces, info)`. Each face carries its pixel landmarks (x, y, z), the normalised landmarks, the 3×3 rotation, the MediaPipe 4×4 transformation matrix (column-major, translation in cm), pose and blendshapes. That is everything a 3D mask renderer (e.g. on the canonical face model) needs.

## Files

- `index.html`: markup
- `style.css`: all styling (base and components as in the other Michels Apps)
- `app.js`: UI logic, camera, photos, render loop
- `detector.js`: detector facade (worker or main thread)
- `detector.worker.js`: the detection worker
- `engine.js`: MediaPipe Face Landmarker wrapper (GPU/CPU, packing of results)
- `scan.js`: thorough photo scan in tiles
- `analysis.js`: tracking, head pose, expressions, head gestures
- `overlay.js`: drawing the face features
- `view3d.js`: 3D wireframe view
- `vendor/mediapipe/`: MediaPipe Tasks Vision 1.4.0 (`vision_bundle.mjs`, `wasm/`, `LICENSE`)
- `models/face_landmarker.task`: Face Landmarker model (float16)
- `sw.js`: service worker (app files stale-while-revalidate; engine and model cache-first in a cache of their own)
- `manifest.json`: PWA manifest
- `meta.json`, `_headers`: entry for the Michels Apps hub (CORS for `apps.michels.world`)
- `netlify.toml`: security headers (CSP allows only this site, plus `'wasm-unsafe-eval'` for WebAssembly)
- `favicon.ico`: at the repo root for crawlers
- `icons/`: `logo.svg`, `og-image.png` (link preview, 1200×630), `favicon-16x16.png`, `favicon-32x32.png`, `apple-touch-icon.png`, `android-chrome-192x192.png`, `android-chrome-512x512.png`
- `CHANGELOG.md`: version history

## Browser support

Current **Chrome / Edge** (best: GPU in the worker), **Safari 17+** and **Firefox**. Where WebGL2 isn't available in a worker, the detection uses the CPU. The camera needs a secure connection (https or localhost).

## Privacy

Photos and camera frames are processed only on your device and never leave it. No tracking, no cookies, no third-party requests. `localStorage` is used only for the theme and the settings.

## License notes

MediaPipe Tasks Vision and the Face Landmarker model: © Google LLC, Apache License 2.0 (see `vendor/mediapipe/LICENSE`).
