# Masks

Every mask is a folder here with a `mask.json` and its files. The app reads `index.json` to find
the folders. A static web server can't list a folder, so this list is needed.

## Adding a mask

1. Make a new folder, e.g. `masks/pirate/`.
2. Put a `mask.json` and its files in it (see below).
3. Add the folder name to `index.json`:
   ```json
   { "masks": ["tiger", "skull", "…", "pirate"] }
   ```

That's all. The order in `index.json` is the order in the app. The service worker caches every listed
mask for offline use when the app is installed or updated.

To just try a mask, choose **＋ Own** in the app (or drop the files onto it). Pick the `mask.json`
together with its files, a single picture (face mask) or a single `.glb` (head object). Own masks are
kept in that browser only.

## mask.json

```json
{
  "name": "Pirate",
  "icon": "🏴‍☠️",
  "texture": "texture.png",
  "opacity": 1,
  "shading": 0.4,
  "model": "model.glb",
  "position": [0, 0, 0],
  "rotation": [0, 0, 0],
  "scale": 1
}
```

| Key | | |
|---|---|---|
| `name` | required | Name in the mask list |
| `icon` | optional | An emoji for the list (default 🎭 / 🎩) |
| `thumb` | optional | A small picture for the list instead of the emoji |
| `texture` | face mask | Picture in the face layout (see below), PNG with transparency |
| `opacity` | optional | 0–1, default 1 |
| `shading` | optional | 0 = flat paint, 1 = fully lit by the scene light (gives depth), default 0.35 |
| `model` | head object | glTF binary (`.glb`) in the face space (see below) |
| `position` | optional | Shift in cm `[x, y, z]`, to correct a model without re-exporting it |
| `rotation` | optional | Turn in degrees `[x, y, z]` |
| `scale` | optional | Size factor, default 1 |

A mask has a `texture`, a `model` or both. Only one face mask can be on at a time; head objects can be combined.

## Face masks: the texture

The texture is laid onto the 3D face mesh (468 points of the MediaPipe canonical face model), so it
stretches with every expression. **`face-uv-template.png`** shows the layout (1024 × 1024 recommended):
the face as seen from the front. The person's right eye is on the left, the forehead at the top.
Paint on a layer above the template and export only your layer as PNG with transparency.

- Keep everything that should show the real face **transparent**.
- Leave the **eyes and the inside of the mouth** transparent if the real eyes and mouth should show.
  The eye and lip lines in the template mark them.
- Soft edges near the face outline look more natural.

## Head objects: the model

A `.glb` (glTF 2.0 binary) in the **face space of the canonical face model**:

- unit **centimetres**;
- **x** to the right of the picture (the person's left), **y** up, **z** out of the face towards the viewer;
- origin roughly in the middle of the head, behind the nose. Some points for orientation:
  nose tip ≈ (0, −1.1, 7.5), forehead (hairline) ≈ (0, 8.3, 4.5), chin ≈ (0, −9.4, 4.3),
  outer eye corners ≈ (±4.4, 2.7, 3.2), the face is about 15.5 cm wide.

The head itself hides what is behind it: the face mesh and an ellipsoid for the skull
(centre (0, 1.2, −4.6), radii 7.3 × 10 × 7.6 cm, kept behind the face surface) are drawn invisibly first.
Brims, ears and glasses arms behind the head are therefore hidden automatically. Face masks are drawn in a
pass of their own before that, so the head never hides them; objects always lie on top of a face mask.

Materials: use glTF PBR materials (base colour, metalness, roughness). The scene has soft room
lighting and a light from the upper front. Animations are not played (yet).

## The bundled masks

Made by script for Face me (textures drawn in the UV layout, models built with three.js and exported
as glTF). Licensed like the app.
