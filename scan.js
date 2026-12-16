/* Face me — thorough photo scan.
   The face detector inside FaceLandmarker is made for faces that fill a good part of the
   picture (selfies, webcams). In group photos small faces are missed, so photos are also
   scanned in overlapping tiles and the faces found there are merged in. */
import { LANDMARKS } from './engine.js';

const N3 = LANDMARKS * 3;

function bbox(lm, o) {
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (let k = 0; k < N3; k += 3) {
    const x = lm[o + k], y = lm[o + k + 1];
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return { x0, y0, x1, y1 };
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
  const iy = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  const inter = ix * iy;
  const aa = (a.x1 - a.x0) * (a.y1 - a.y0), ab = (b.x1 - b.x0) * (b.y1 - b.y0);
  const ua = aa + ab - inter;
  return ua > 0 ? inter / ua : 0;
}

/** Same face? Overlap by IoU, or one box mostly inside the other. */
function same(a, b) {
  const ix = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
  const iy = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  const small = Math.min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0));
  return iou(a, b) > 0.25 || (small > 0 && (ix * iy) / small > 0.5);
}

function split(r) {
  const faces = [];
  for (let i = 0; i < r.count; i++) {
    faces.push({
      lm: r.landmarks.slice(i * N3, (i + 1) * N3),
      blend: r.blend.slice(i * 52, (i + 1) * 52),
      matrix: r.matrices.slice(i * 16, (i + 1) * 16),
    });
  }
  return faces;
}

function join(faces, w, h, names) {
  const n = faces.length;
  const landmarks = new Float32Array(n * N3), blend = new Float32Array(n * 52), matrices = new Float32Array(n * 16);
  faces.forEach((f, i) => { landmarks.set(f.lm, i * N3); blend.set(f.blend, i * 52); matrices.set(f.matrix, i * 16); });
  return { count: n, width: w, height: h, landmarks, blend, matrices, names };
}

/** Detects on the whole picture, then on overlapping tiles; returns one merged result. */
export async function scanTiled(engine, bmp, maxFaces = 20) {
  const W = bmp.width, H = bmp.height;
  const whole = await engine.detectImage(bmp);
  let names = whole.names;
  const faces = split(whole).map((f) => ({ ...f, box: bbox(f.lm, 0) }));
  const short = Math.min(W, H);

  // Tile grids from coarse to fine; tiles overlap by a third. Small tiles are scaled up so
  // that their short side is at least 480 px (the detector likes faces of 15–60 % of the frame).
  const grids = short >= 160 ? [2, 3, 4] : [2];
  const canvas = new OffscreenCanvas(16, 16);
  const ctx = canvas.getContext('2d', { willReadFrequently: false });
  ctx.imageSmoothingQuality = 'high';
  for (const g of grids) {
    const tw = Math.round(W / (g - (g - 1) / 3)), th = Math.round(H / (g - (g - 1) / 3));
    const sx = (W - tw) / (g - 1), sy = (H - th) / (g - 1);
    const up = Math.max(1, 480 / Math.min(tw, th));
    canvas.width = Math.round(tw * up); canvas.height = Math.round(th * up);
    for (let ty = 0; ty < g; ty++) {
      for (let tx = 0; tx < g; tx++) {
        if (faces.length >= maxFaces) break;
        const ox = Math.round(tx * sx), oy = Math.round(ty * sy);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(bmp, ox, oy, tw, th, 0, 0, canvas.width, canvas.height);
        const r = await engine.detectImage(canvas);
        names = names || r.names;
        for (const f of split(r)) {
          const b = bbox(f.lm, 0);
          // Faces cut by the tile border (and not by the picture border) are left to other tiles.
          const m = 0.01;
          if ((b.x0 < m && ox > 0) || (b.y0 < m && oy > 0) || (b.x1 > 1 - m && ox + tw < W) || (b.y1 > 1 - m && oy + th < H)) continue;
          for (let k = 0; k < N3; k += 3) {
            f.lm[k] = (ox + f.lm[k] * tw) / W;
            f.lm[k + 1] = (oy + f.lm[k + 1] * th) / H;
            f.lm[k + 2] = f.lm[k + 2] * tw / W;
          }
          const box = bbox(f.lm, 0);
          if (faces.some((e) => same(e.box, box))) continue;
          // The pose (rotation) is still right; the position part of the matrix belongs to the tile.
          f.box = box;
          faces.push(f);
          if (faces.length >= maxFaces) break;
        }
      }
    }
  }
  return join(faces, W, H, names);
}
