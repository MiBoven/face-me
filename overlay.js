/* Face me — drawing the face features onto the stage canvas. */
import { FaceLandmarker } from './vendor/mediapipe/vision_bundle.mjs';
import { LM } from './analysis.js';

const pairs = (list) => {
  const a = new Uint16Array(list.length * 2);
  list.forEach((c, i) => { a[i * 2] = c.start; a[i * 2 + 1] = c.end; });
  return a;
};

export const EDGES = {
  mesh: pairs(FaceLandmarker.FACE_LANDMARKS_TESSELATION),
  oval: pairs(FaceLandmarker.FACE_LANDMARKS_FACE_OVAL),
  lips: pairs(FaceLandmarker.FACE_LANDMARKS_LIPS),
  eyes: pairs([...FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, ...FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE]),
  brows: pairs([...FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, ...FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW]),
  irises: pairs([...FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS, ...FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS]),
};

function strokeEdges(ctx, p, edges) {
  ctx.beginPath();
  for (let i = 0; i < edges.length; i += 2) {
    const a = edges[i] * 3, b = edges[i + 1] * 3;
    ctx.moveTo(p[a], p[a + 1]);
    ctx.lineTo(p[b], p[b + 1]);
  }
  ctx.stroke();
}

function withAlpha(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

/**
 * Draws one face. face = { p (pixel landmarks), box, color, id, R (rotation, row-major), mirror,
 * chips: [{emoji,label}] }, layers = { mesh, contours, irises, points, axes, labels }, unit = line width scale.
 */
export function drawFace(ctx, face, layers, unit, selected) {
  const { p, color, box } = face;
  const lw = Math.max(1, unit * Math.min(1.6, Math.max(0.6, box.w / 260)));
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  if (layers.mesh) {
    ctx.strokeStyle = withAlpha(color, 0.45);
    ctx.lineWidth = lw * 0.6;
    strokeEdges(ctx, p, EDGES.mesh);
  }
  if (layers.contours) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lw * 1.8;
    strokeEdges(ctx, p, EDGES.oval);
    strokeEdges(ctx, p, EDGES.brows);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = lw * 1.4;
    strokeEdges(ctx, p, EDGES.eyes);
    ctx.strokeStyle = '#ff5d8f';
    strokeEdges(ctx, p, EDGES.lips);
  }
  if (layers.irises) {
    for (const c of [LM.rIris, LM.lIris]) {
      const x = p[c * 3], y = p[c * 3 + 1];
      const r = Math.hypot(p[(c + 1) * 3] - x, p[(c + 1) * 3 + 1] - y);
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.strokeStyle = '#3ecf8e';
      ctx.lineWidth = lw * 1.3;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, Math.max(1.2, r * 0.18), 0, Math.PI * 2);
      ctx.fillStyle = '#3ecf8e';
      ctx.fill();
    }
  }
  if (layers.points) {
    ctx.fillStyle = color;
    const s = Math.max(1.2, lw * 1.1);
    for (let k = 0; k < p.length; k += 3) ctx.fillRect(p[k] - s / 2, p[k + 1] - s / 2, s, s);
  }
  if (layers.axes && face.R) drawAxes(ctx, face, lw);
  if (layers.labels) drawLabel(ctx, face, unit, selected);
  ctx.restore();
}

/** Head axes from the rotation: red = x (sideways), green = y (up), blue = z (out of the face). */
function drawAxes(ctx, face, lw) {
  const { p, R, box, mirror } = face;
  const o = LM.noseTip * 3;
  const ox = p[o], oy = p[o + 1];
  const L = box.w * 0.45;
  const sx = mirror ? -1 : 1;
  const axes = [
    { c: '#ff5d5d', x: R[0], y: R[3], z: R[6] },
    { c: '#3ecf8e', x: R[1], y: R[4], z: R[7] },
    { c: '#4f8cff', x: R[2], y: R[5], z: R[8] },
  ].sort((a, b) => a.z - b.z); // the one pointing away is drawn first
  for (const a of axes) {
    // Camera space has y upwards, the canvas downwards.
    const ex = ox + sx * a.x * L, ey = oy - a.y * L;
    ctx.strokeStyle = a.c;
    ctx.lineWidth = lw * 2.4;
    ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.fillStyle = a.c;
    ctx.beginPath(); ctx.arc(ex, ey, lw * 2.6, 0, Math.PI * 2); ctx.fill();
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/** Number badge and the current chips above the head. */
function drawLabel(ctx, face, unit, selected) {
  const { p, color, id, chips } = face;
  const fx = p[LM.forehead * 3], fy = p[LM.forehead * 3 + 1];
  const fs = Math.round(13 * unit);
  ctx.font = `600 ${fs}px -apple-system, "Segoe UI", Roboto, sans-serif`;
  ctx.textBaseline = 'middle';
  // Small faces get one chip, bigger ones two — so neighbouring labels collide less.
  const room = face.box.w / unit > 150 ? 2 : 1;
  const parts = [String(id), ...chips.slice(0, room).map((c) => `${c.emoji} ${c.label}`)];
  const pad = 7 * unit, gap = 5 * unit, h = fs + 10 * unit;
  const widths = parts.map((t, i) => (i === 0 ? h : ctx.measureText(t).width + pad * 2));
  const total = widths.reduce((a, b) => a + b, 0) + gap * (parts.length - 1);
  const W = ctx.canvas.width, H = ctx.canvas.height;
  let x = Math.max(4 * unit, Math.min(W - total - 4 * unit, fx - total / 2));
  // Above the head; if there is no room up there (and the badges sit there), below the chin.
  let y = fy - face.box.h * 0.12 - h - 6 * unit;
  if (y < 44 * unit) y = Math.min(H - h - 4 * unit, p[LM.chin * 3 + 1] + 8 * unit);
  parts.forEach((t, i) => {
    roundRect(ctx, x, y, widths[i], h, h / 2);
    ctx.fillStyle = i === 0 ? color : 'rgba(19,19,19,.78)';
    ctx.fill();
    if (i === 0 && selected) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 2 * unit; ctx.stroke(); }
    ctx.fillStyle = i === 0 ? '#0a0a0a' : '#f0f0ee';
    ctx.textAlign = 'center';
    ctx.fillText(t, x + widths[i] / 2, y + h / 2 + unit * 0.5);
    x += widths[i] + gap;
  });
}
