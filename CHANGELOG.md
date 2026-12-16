# Changelog

### 0.4.0 — 2026-12-16 — Face learner
- Menu → Face learner (also in People): enter a name, choose or drop several photos (up to 60) — the person is learned from all of them at once, with progress
- Photos with several faces ask *Who is …?*: tap the face in the photo or its picture below; once the person is known, the most similar face is marked
- A single face that looks very different from the person's other photos is shown for a check (*Is this …?*); photos without a face are skipped
- At the end: how many views were learned, the pictures of the learned faces, and which photos were skipped; stopping or closing keeps what was confirmed

### 0.3.2 — 2026-12-16 — Face pictures
- Every learned view now keeps the aligned face picture it came from (224 × 224 JPEG, its centre is exactly the model input); the People list shows a picture of each person
- Export: *Include face pictures* (optional) puts them into the file for other recognition tools; the dialog shows the size of the export with and without pictures; Import takes them over
- Learning in the camera no longer gets lost when the face leaves the picture or the camera is closed within the three seconds — what was collected is saved, or a message says that nothing was caught
- The browser is asked to keep the people when space runs short (persistent storage); a database that can't be read now shows an error instead of an empty list; an older open tab no longer blocks a database upgrade

### 0.3.1 — 2026-12-16 — Export people
- People → Export: a JSON file with names, fingerprints and a full description of model, alignment, normalisation, metric and threshold
- People → Import: adds the people of such a file (merged by name); files of another model are refused
- The fingerprints work with OpenCV's FaceRecognizerSF (checked with OpenCV 5.1: 0.94–0.96 for the same photo) — not with other recognition models; README has a Python example

### 0.3.0 — 2026-12-16 — Recognising people
- Optional face recognition with SFace (OpenCV Zoo, Apache 2.0) on ONNX Runtime Web (MIT), both included — loaded from this site only when switched on, nothing is sent anywhere (checked request by request)
- Notice and consent before it is used the first time: extra download, everything stays on the device, biometric data, only people who agree
- *Who is this?* on a face card teaches a name: several views from the camera (three seconds), one per photo; names appear on the faces in photos and live, with the similarity; unknown faces stay *Unknown*
- Menu → People: rename, delete one or everybody, switch recognition on or off
- Recognition runs in a thread of its own, so the detection keeps its speed; block-quantised model (10.7 MB) at float speed (about 60 ms per face)

### 0.2.2 — 2026-12-16 — Clean updates
- When a new version takes over while the app is open, the start screen reloads at once and the viewer offers *Reload* — before, old and new files could mix until the next start (e.g. new mask models with the old mask renderer)

### 0.2.1 — 2026-12-16 — Masks sit right
- Face masks had holes (forehead, eyes, cheeks): the invisible skull reached in front of the face. It now stays behind the face surface, and face masks are drawn in a pass of their own, so the head can never hide them (also no more flicker on phone graphics chips)
- Crown, top hat, bunny ears and Viking helmet sat too high: lowered onto the head and tilted back less

### 0.2.0 — 2026-12-16 — 3D masks
- Masks strip below the picture: tap to put a mask on every face, tap again to take it off, None for all off; the choice is remembered
- Face masks on the 3D face mesh that follow every expression: Tiger, Skull, Cyborg, Venetian, Clown (eyes and mouth stay open)
- Head objects that follow the head pose, combinable: Sunglasses, Crown, Top hat, Bunny ears, Viking helmet; the head hides what is behind it
- Masks are files in `masks/` (one folder each with `mask.json`, texture and/or `.glb`, listed in `masks/index.json`); `masks/README.md` describes the format, `masks/face-uv-template.png` the face layout
- Own masks: ＋ Own or drop a mask.json with its files, a picture (face mask) or a .glb (head object); kept in the browser, ✕ removes them
- Masks in step with the camera picture (Settings): the analysed frame is shown, so masks never lag behind
- Head transform fitted to the drawn face points (Horn's method), so objects also sit right on faces found in photo tiles
- Snapshots include the masks; masks work offline (cached at install)
- three.js r187 included (`vendor/three/`), loaded only when a mask is on

### 0.1.0 — 2026-12-16 — Face me
- Finds faces in photos (choose, drag and drop, paste) and in the live camera, several at once, each with its own number and colour
- 478 points per face in 3D; layers Mesh, Contours, Irises, Points, Axes and Labels
- Expressions from 52 blendshapes: smile, laugh, mouth open, surprised, brows up, frown, kiss, cheeks puffed, squint, sneer, lips pressed, eyes closed, wink (left/right eye)
- Head gestures: nod (yes) and shake (no) from turns around the head's own axes; tilt, turn, look up/down; head pose in degrees per face
- 3D view of the selected face as a wireframe that can be turned, optionally with the head pose taken out (Frontal)
- Thorough photo scan in tiles, which also finds small faces in group photos (up to 30)
- Detection on the GPU in a Web Worker, CPU and main-thread fallbacks; latest-frame-only, so the camera never lags behind
- Camera: mirror, switch camera, pause, 480p/720p/1080p; snapshot as PNG
- Settings, Help, About; dark and light mode; installable and offline (model and engine included, no third-party requests)
- `renderHooks` as the place for the 3D masks to come
