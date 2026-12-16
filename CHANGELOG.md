# Changelog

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
