# Face me

*and I might agree*

A browser app that finds faces in photos and in the live camera, traces their features in 3D, reads expressions and head gestures, puts 3D masks on them and — if you want — recognises the people you teach it. Several faces at once, each with its own number and colour. Everything runs on your device and nothing is uploaded.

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

### 3D masks
- A strip of masks below the picture. Tap one to put it on **every face**, tap it again to take it off; *None* takes all off. The choice is remembered.
- **Face masks** lie on the 3D face mesh and follow every expression (mouth, eyes, brows): *Tiger, Skull, Cyborg* (half face), *Venetian* (eye mask), *Clown*. Eyes and mouth stay open. One face mask at a time.
- **Head objects** follow the head pose: *Sunglasses, Crown, Top hat, Bunny ears, Viking* helmet. They can be combined with each other and with a face mask. The head hides what is behind it (hat brims, ears, glasses arms).
- When the first mask goes on, the feature lines (mesh, contours, irises, points, axes) are switched off; the chips bring them back.
- **In step** (camera): while masks are on, the picture shown is the frame that was analysed, so masks never lag behind a moving face. Can be switched off in Settings (then the picture runs at full frame rate and the masks follow a moment later).
- Snapshots include the masks.
- **Own masks**: *＋ Own* (or dropping the files onto the app) takes a `mask.json` with its files, a picture in the face layout (face mask) or a `.glb` model (head object). They are kept in the browser (IndexedDB) and get a ✕ to remove them.
- **More masks for the app itself**: a folder in `masks/` with a `mask.json` and its files plus a line in `masks/index.json`. See [masks/README.md](masks/README.md) for the format, the face layout template (`masks/face-uv-template.png`) and the coordinate system for models.

### Recognising people (optional)
- Off by default. **Recognise** on the Faces card (or menu → **People**) switches it on. The first time, a notice explains what happens and asks before anything is loaded: an extra download of about 25 MB **from this site only**, nothing is sent anywhere, names and fingerprints stay in the browser, face fingerprints are biometric data — only teach the app people who agree.
- **Who is this?** on a face card: enter a name (or pick an existing one). In the camera the app collects up to 8 views over three seconds (turn your head a little); for photos each photo adds one view. More views in other light, angles, with and without glasses make it surer.
- **Face learner** (menu, or in People): enter a name and choose or drop several photos of the person (up to 60; 5–20 with different light and angles work best). Photos with one face are learned at once. Where a photo shows several faces the app asks **Who is …?** — tap the face in the photo or its picture; once the person is known, the most similar face is marked. A single face that looks very different from the person's other photos (similarity below 0.3) is shown for a check, photos without a face are skipped. Closing or *Stop* keeps what was confirmed.
- From then on the name appears on the face (label and card, with the similarity) — in photos and live, for several people at once. Faces below the threshold stay *Unknown*; *Not right? / add view* teaches the face again.
- **People** (menu): rename, delete a person, delete everybody; the switch turns recognition on or off.
- **Export / Import** (People): a JSON file `face-me-people-YYYYMMDD.json` with the names, their fingerprints (128 numbers per view) and a description of the model, alignment, normalisation, metric and threshold. *Import* adds the people of such a file (same names are merged), e.g. on another device; files of another model are refused.

#### Using the exported fingerprints elsewhere
Fingerprints only mean something to the model that made them. They can be compared with fingerprints of **SFace with the same alignment** — such as OpenCV's `FaceRecognizerSF` — but **not** with other face recognition tools (dlib / `face_recognition`, InsightFace / ArcFace, Google or Apple Photos …): there the people have to be taught again. Checked with OpenCV 5.1 (its own detector YuNet and the full SFace model): the same photo gives 0.94–0.96 similarity between Face me and OpenCV, different people stay low (≈0.2), another photo of the same person high (≈0.76).

```python
import json, numpy as np, cv2 as cv

people = json.load(open('face-me-people-20261216.json'))
detector = cv.FaceDetectorYN.create('face_detection_yunet_2023mar.onnx', '', (320, 320))
sface = cv.FaceRecognizerSF.create('face_recognition_sface_2021dec.onnx', '')

img = cv.imread('photo.jpg')
detector.setInputSize((img.shape[1], img.shape[0]))
for face in detector.detect(img)[1] or []:
    f = sface.feature(sface.alignCrop(img, face)).flatten()
    f /= np.linalg.norm(f)
    best = max(((p['name'], max(float(np.dot(f, v)) for v in p['fingerprints'])) for p in people['people']), key=lambda x: x[1])
    print(best if best[1] >= people['model']['threshold'] else 'unknown')
```
#### Face pictures in the export (optional)
For tools with other models the fingerprints are useless — but they can learn the people from pictures. Tick **Include face pictures** in menu → People → Export: each fingerprint then gets the face picture it was made from, as a JPEG data URL (`people[].pictures[k]` belongs to `people[].fingerprints[k]`, `null` where a view has none). The pictures are 224 × 224 px with the same alignment as the fingerprints shifted by 56 px: the **centre 112 × 112 is exactly the SFace input** and also the usual ArcFace/InsightFace alignment (same five reference points), and the margin lets tools with their own face detector (dlib / `face_recognition`, …) find the face. About 15–20 KB per view; the dialog shows the size of the file before saving. Pictures are kept for views learned from version 0.3.2 on; older views have none.

```python
import base64, json
for p in json.load(open('face-me-people-20261216.json'))['people']:
    for k, pic in enumerate(p.get('pictures') or []):
        if pic: open(f"{p['name']}-{k}.jpg", 'wb').write(base64.b64decode(pic.split(',', 1)[1]))
```

- Accuracy in a test with 18 portraits of four people: all 29 pairs of the same person had a similarity of 0.59–1.0, all 107 pairs of different people at most 0.27 (threshold 0.40); in a family photo exactly the right one of five faces was recognised after learning from one portrait.

### Photos: thorough scan
- The face detector inside the model is made for faces that fill a good part of the picture (selfies, webcams). Group photos are therefore scanned in addition in overlapping tiles (2×2, 3×3 and 4×4, a third overlap; small tiles are scaled up to at least 480 px). Faces cut off by a tile border are left to other tiles, and duplicates are merged by overlap. Up to 30 faces per photo.
- Can be switched off in **Settings** (then only the whole picture is searched).

### Camera
- Mirror toggle (front camera mirrored by default), **switch camera** (when there are several), **pause**, choice of 480p / 720p / 1080p.
- The badge shows frames per second, detections per second, the time per detection and where it runs (GPU/CPU).
- **Snapshot**: saves the picture with all drawn layers as PNG (camera and photos).

### General
- Dark mode by default, light mode via the menu; Settings, Help and About in the menu; fullscreen toggle in the header.
- **Settings**: faces at once in the camera (1–8, default 4), processing (Auto / GPU / CPU), camera resolution, own thread (Web Worker) on/off, smoothing, thorough photo scan, mirroring, masks in step. Saved in the browser.
- Back button (phones) closes an open window, then goes from the viewer back to the start screen.
- Installable as an app (PWA) and works offline after the first visit. When a new version arrives while the app is open, the start screen reloads at once and the viewer offers *Reload*.

## How it works

Face me is vanilla HTML/CSS/JS without a build step. Third-party code: **MediaPipe Tasks Vision** (Google, Apache License 2.0, version 1.4.0) with its **Face Landmarker** model, **three.js** (MIT License, r187) with its glTF loader for the masks, and for recognising people **ONNX Runtime Web** (Microsoft, MIT License, 1.31.1, WebAssembly build) with the **SFace** model (OpenCV Zoo, Apache License 2.0). All of it is included in the repository (`vendor/`, `models/`), so no request goes to another site — checked by logging every request of the page, its workers and the service worker during a full run (all to the site itself).

- **`engine.js`**: wraps the FaceLandmarker. It imports the WebAssembly loader (the ES-module variant `vision_wasm_module_internal.js`) itself and hands it to MediaPipe, so the same file works in a module worker and on the main thread. Uses the **GPU** (WebGL2; in the worker on an `OffscreenCanvas`) and falls back to the **CPU** (WebAssembly with SIMD, XNNPACK). There is one landmarker per running mode (video for the camera, image for photos), each made on first use, so switching never rebuilds a graph. Results are packed into flat `Float32Array`s (landmarks, blendshapes, 4×4 matrices) that are transferred without copying.
- **`detector.worker.js` / `detector.js`**: the detection runs in a **Web Worker** (its own thread), so the page stays smooth. Camera frames are sent as transferred `ImageBitmap`s (at most 1280 px). **Latest frame only**: while the worker is busy, new frames are not queued, only drawn. If the worker can't start, `detector.js` runs the engine on the main thread instead (with the same interface).
- **`scan.js`**: the thorough photo scan in tiles (see above).
- **`analysis.js`**: tracking (stable ids by position and size), head pose from the facial transformation matrix (camera space: x right, y up, z towards the viewer), expressions from the blendshapes, head gestures from turns around the head's own axes.
- **`overlay.js`**: draws mesh, contours, irises, points, axes and labels onto the canvas (the connection lists come from MediaPipe).
- **`view3d.js`**: the 3D view: own small orthographic projection on a 2D canvas, edges grouped in depth bands.
- **`app.js`**: the UI: start screen, camera (`getUserMedia`, `requestVideoFrameCallback`) and photos, render loop, face cards, settings and snapshot. The video is drawn at full frame rate; the overlay uses the newest result.
- **`masks.js`**: the mask renderer (three.js, loaded only once a mask is switched on). It draws into an own WebGL canvas in **picture space** (orthographic camera, 1 unit = 1 pixel), which is then put onto the stage through `renderHooks` (after the picture, before the overlay; mirrored like the picture). Per face:
  - the **face mesh** from the 478 landmarks (x, y in pixels, z in the same scale), with the triangles and texture coordinates of the canonical face model; the face mask texture goes on it (Lambert, lit part = `shading`, the rest unlit);
  - the **head transform**, fitted to exactly these points: rotation by Horn's quaternion method (largest eigenvector of a 4×4 matrix, Jacobi), scale and position by least squares — so objects sit on the visible face, also for faces found in photo tiles;
  - an **invisible head** (the face mesh and a skull ellipsoid behind the face surface, depth only) that hides the parts of objects behind the head;
  - two passes: first the face masks (with their own depth), then, after clearing the depth, the invisible head and the objects — so the head never hides a face mask and objects lie on top of it;
  - the **objects** (glTF scenes, cloned per face) in the head transform. Lighting: room environment (PMREM) plus a light from the upper front.
- **`maskcatalog.js`**: reads `masks/index.json` and the `mask.json` files, keeps own masks in IndexedDB (with their files as blobs) and imports dropped or chosen files.
- **`facemodel.js`**: the canonical face model (468 points in cm, texture coordinates, 898 triangles), generated from MediaPipe's `canonical_face_model.obj`.
- **In step**: while masks are on, `app.js` keeps the full camera frame it sends to the detector (`ImageBitmap`) and shows that frame when its result arrives.
- **Recognition** — `recognize.js` in its own worker (`recognize.worker.js`, facade `recognizer.js`), so the detection never waits for it:
  - **alignment**: the eye centres (mid points of the eye corners), the nose tip and the mouth corners from the landmarks are brought onto SFace's five reference points by a least-squares similarity transform and drawn into a 112 × 112 canvas (as OpenCV's `FaceRecognizerSF.alignCrop`);
  - **fingerprint**: SFace (a MobileFaceNet) turns that into 128 numbers, scaled to length 1, so the dot product of two is their cosine similarity;
  - **model**: the block-quantised variant (`int8bq`, 10.7 MB). Its export lists 174 unused graph inputs, which ONNX Runtime rejects; they were removed with the `onnx` Python package (nothing else changed). With `disable_quant_qdq` the int8 weights become float weights once at load: about 60 ms per face on the processor, instead of 370 ms with the plain int8 model;
  - **matching** (`people.js`): best similarity over all views of each person, threshold 0.40 (SFace's own is 0.363); in the camera smoothed over successive fingerprints per face. Fingerprints are taken a few times a second from a copy of the analysed frame; while learning, more often.
  - People are kept in IndexedDB (`store.js`, store `people`: name and up to 30 views).
- `renderHooks` (exported by `app.js`) stays open for further add-ons: each hook gets `(ctx, faces, info)`; every face carries its pixel landmarks (x, y, z), the normalised landmarks, the 3×3 rotation, the MediaPipe 4×4 transformation matrix (column-major, translation in cm), pose and blendshapes.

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
- `masks.js`: 3D mask renderer (three.js)
- `recognize.js`, `recognize.worker.js`, `recognizer.js`: face recognition with SFace (alignment, fingerprints), its worker and facade
- `people.js`: known people, matching, teaching, export and import
- `store.js`: the browser database (IndexedDB) for own masks and people
- `maskcatalog.js`: mask catalogue, own masks (IndexedDB), import
- `facemodel.js`: canonical face model (points, texture coordinates, triangles)
- `masks/`: the bundled masks (one folder each with `mask.json`, texture and/or `.glb`), `index.json`, `face-uv-template.png` and `README.md` (how to add masks)
- `vendor/mediapipe/`: MediaPipe Tasks Vision 1.4.0 (`vision_bundle.mjs`, `wasm/`, `LICENSE`)
- `vendor/onnxruntime/`: ONNX Runtime Web 1.31.1, WebAssembly build only (`ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs/.wasm`), `LICENSE`
- `models/face_recognition_sface_int8bq.onnx`: SFace (OpenCV Zoo, block-quantised, unused inputs removed), `models/LICENSE-sface.txt`
- `vendor/three/`: three.js r187 (`three.module.js`, `three.core.js`, addons: GLTFLoader with its utils, RoomEnvironment; imports rewritten to relative paths, as the CSP allows no import map), `LICENSE`
- `models/face_landmarker.task`: Face Landmarker model (float16)
- `sw.js`: service worker (app files and masks stale-while-revalidate, all masks of `masks/index.json` cached at install; engine, model and three.js cache-first in a cache of their own; the recognition files only when recognition is switched on)
- `manifest.json`: PWA manifest
- `meta.json`, `_headers`: entry for the Michels Apps hub (CORS for `apps.michels.world`)
- `netlify.toml`: security headers (CSP allows only this site, plus `'wasm-unsafe-eval'` for WebAssembly and `blob:` for reading own mask files)
- `favicon.ico`: at the repo root for crawlers
- `icons/`: `logo.svg`, `og-image.png` (link preview, 1200×630), `favicon-16x16.png`, `favicon-32x32.png`, `apple-touch-icon.png`, `android-chrome-192x192.png`, `android-chrome-512x512.png`
- `CHANGELOG.md`: version history

## Browser support

Current **Chrome / Edge** (best: GPU in the worker), **Safari 17+** and **Firefox**. Where WebGL2 isn't available in a worker, the detection uses the CPU. The camera needs a secure connection (https or localhost).

## Privacy

Photos and camera frames are processed only on your device and never leave it. No tracking, no cookies, no third-party requests. `localStorage` is used only for the theme and the settings; own masks and — if you use recognition — the names, face fingerprints and small aligned face pictures of the people you teach the app are kept in the browser's IndexedDB until you remove them. Face fingerprints are biometric data: only teach the app people who agree to it.

## License notes

MediaPipe Tasks Vision, the Face Landmarker model and the canonical face model (`facemodel.js`): © Google LLC, Apache License 2.0 (see `vendor/mediapipe/LICENSE`).
three.js: © three.js authors, MIT License (see `vendor/three/LICENSE`).
ONNX Runtime Web: © Microsoft Corporation, MIT License (see `vendor/onnxruntime/LICENSE`).
SFace model: OpenCV Zoo (Shenzhen Institute of Artificial Intelligence and Robotics for Society), Apache License 2.0 (see `models/LICENSE-sface.txt`).
