/* Face me — analysis: face tracking (stable ids), head pose, expressions and head gestures.
   Works on the packed results of the engine (normalised landmarks, 52 blendshapes, 4×4 matrix). */

export const N = 478;

// Landmark indices (MediaPipe face mesh). "Right"/"left" are the person's own sides.
export const LM = {
  forehead: 10, chin: 152, noseTip: 1, noseBridge: 168,
  rEyeOuter: 33, rEyeInner: 133, rEyeTop: 159, rEyeBottom: 145,
  lEyeOuter: 263, lEyeInner: 362, lEyeTop: 386, lEyeBottom: 374,
  rIris: 468, lIris: 473,
};

/* ---------- Per-face geometry ---------- */

/** Pulls face i out of a packed result as pixel coordinates (z in the same scale as x). */
export function facePoints(r, i, mirror) {
  const W = r.width, H = r.height, o = i * N * 3;
  const p = new Float32Array(N * 3);
  for (let k = 0; k < N * 3; k += 3) {
    const x = r.landmarks[o + k];
    p[k] = (mirror ? 1 - x : x) * W;
    p[k + 1] = r.landmarks[o + k + 1] * H;
    p[k + 2] = r.landmarks[o + k + 2] * W;
  }
  return p;
}

export function bounds(p) {
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (let k = 0; k < p.length; k += 3) {
    if (p[k] < x0) x0 = p[k]; if (p[k] > x1) x1 = p[k];
    if (p[k + 1] < y0) y0 = p[k + 1]; if (p[k + 1] > y1) y1 = p[k + 1];
  }
  return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
}

const dist = (p, a, b) => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);

/** Eye openness (height / width) from the landmarks, per eye. */
function eyeOpen(p) {
  return {
    right: dist(p, LM.rEyeTop, LM.rEyeBottom) / (dist(p, LM.rEyeOuter, LM.rEyeInner) || 1),
    left: dist(p, LM.lEyeTop, LM.lEyeBottom) / (dist(p, LM.lEyeOuter, LM.lEyeInner) || 1),
  };
}

/** Rotation (3×3, row-major) out of MediaPipe's column-major 4×4 transformation matrix. */
export function rotation(m, o = 0) {
  return [
    m[o + 0], m[o + 4], m[o + 8],
    m[o + 1], m[o + 5], m[o + 9],
    m[o + 2], m[o + 6], m[o + 10],
  ];
}

/** Head pose in degrees, as seen on screen: yaw > 0 = face turned to the right of the picture,
    pitch > 0 = looking up, roll > 0 = head tilted to the right of the picture (clockwise). */
export function headPose(R, mirror) {
  // Camera space: x right, y up, z towards the viewer. Column 2 = where the face points.
  const fx = R[2], fy = R[5], fz = R[8];
  let yaw = Math.atan2(fx, fz) * 180 / Math.PI;
  const pitch = Math.atan2(fy, Math.hypot(fx, fz)) * 180 / Math.PI;
  // Column 0 = the face's x axis (towards the right of the picture when looking straight).
  let roll = -Math.atan2(R[3], R[0]) * 180 / Math.PI;
  if (mirror) { yaw = -yaw; roll = -roll; }
  return { yaw, pitch, roll };
}

/* ---------- Tracking ---------- */

export const COLORS = ['#4f8cff', '#ff7a59', '#3ecf8e', '#f5c242', '#c77dff', '#ff5d8f', '#36c5d9', '#a3e635'];

export class Tracker {
  constructor() { this.tracks = []; }
  reset() { this.tracks = []; }

  /** Matches the boxes of this frame to known faces; returns a track for each box. */
  update(boxes, now) {
    const free = new Set(this.tracks);
    const out = new Array(boxes.length).fill(null);
    const pairs = [];
    boxes.forEach((b, i) => {
      for (const t of this.tracks) {
        const d = Math.hypot(b.cx - t.box.cx, b.cy - t.box.cy) / Math.max(b.w, t.box.w, 1);
        const s = Math.abs(Math.log((b.w || 1) / (t.box.w || 1)));
        if (d < 0.8 && s < 0.6) pairs.push({ i, t, cost: d + s });
      }
    });
    pairs.sort((a, b) => a.cost - b.cost);
    for (const { i, t, cost } of pairs) {
      if (out[i] || !free.has(t)) continue;
      out[i] = t; free.delete(t);
      t.speed = cost;
    }
    boxes.forEach((b, i) => {
      if (!out[i]) {
        const used = new Set(this.tracks.map((t) => t.id));
        let id = 1; while (used.has(id)) id++;
        const t = new Track(id);
        this.tracks.push(t);
        out[i] = t;
      }
      out[i].box = b;
      out[i].seen = now;
    });
    // Faces that are gone for half a second lose their id.
    this.tracks = this.tracks.filter((t) => now - t.seen < 500);
    return out;
  }
}

class Track {
  constructor(id) {
    this.id = id;
    this.color = COLORS[(id - 1) % COLORS.length];
    this.box = null;
    this.seen = 0;
    this.speed = 0;
    this.smooth = null;          // smoothed landmarks (display)
    this.blend = null;           // smoothed blendshapes
    this.expr = new Set();       // active expressions (with hysteresis)
    this.history = [];           // {t, nod, shake}: turns around the head's own axes
    this.lastR = null; this.lastT = 0; this.nod = 0; this.shake = 0; this.tilt = 0;
    this.events = [];            // {name, until}
    this.cool = 0;
  }
}

/** Smooths landmarks for display: calm when still, follows at once when moving. */
export function smoothPoints(track, p, enabled) {
  if (!enabled || !track.smooth || track.smooth.length !== p.length) { track.smooth = p.slice(); return track.smooth; }
  const a = Math.min(1, 0.45 + track.speed * 4);
  const s = track.smooth;
  for (let k = 0; k < p.length; k++) s[k] += (p[k] - s[k]) * a;
  return s;
}

/* ---------- Expressions ---------- */

// on: switches on above, off: switches off below (hysteresis).
const EXPRESSIONS = [
  { key: 'smile', label: 'Smile', emoji: '😊', on: 0.5, off: 0.38, v: (b) => (b.mouthSmileLeft + b.mouthSmileRight) / 2 },
  { key: 'laugh', label: 'Laugh', emoji: '😄', on: 0.5, off: 0.4, v: (b) => Math.min((b.mouthSmileLeft + b.mouthSmileRight) / 2, b.jawOpen * 1.6) },
  { key: 'open', label: 'Mouth open', emoji: '😮', on: 0.35, off: 0.25, v: (b) => b.jawOpen },
  { key: 'surprise', label: 'Surprised', emoji: '😲', on: 0.45, off: 0.35, v: (b) => Math.min(b.browInnerUp, Math.max((b.eyeWideLeft + b.eyeWideRight) / 2 * 1.5, b.jawOpen * 1.4)) },
  { key: 'browsUp', label: 'Brows up', emoji: '🤨', on: 0.5, off: 0.38, v: (b) => Math.max(b.browInnerUp, (b.browOuterUpLeft + b.browOuterUpRight) / 2) },
  { key: 'frown', label: 'Frown', emoji: '😠', on: 0.58, off: 0.45, v: (b) => (b.browDownLeft + b.browDownRight) / 2 },
  { key: 'kiss', label: 'Kiss', emoji: '😘', on: 0.55, off: 0.42, v: (b) => b.mouthPucker },
  { key: 'puff', label: 'Cheeks puffed', emoji: '🐡', on: 0.35, off: 0.25, v: (b) => b.cheekPuff },
  { key: 'squint', label: 'Squint', emoji: '😑', on: 0.55, off: 0.42, v: (b) => (b.eyeSquintLeft + b.eyeSquintRight) / 2 },
  { key: 'sneer', label: 'Sneer', emoji: '😤', on: 0.45, off: 0.33, v: (b) => (b.noseSneerLeft + b.noseSneerRight) / 2 },
  { key: 'pressed', label: 'Lips pressed', emoji: '😬', on: 0.45, off: 0.33, v: (b) => (b.mouthPressLeft + b.mouthPressRight) / 2 },
];

function blendObject(arr, names) {
  const b = {};
  names.forEach((n, i) => { b[n] = arr[i] || 0; });
  return b;
}

/** Updates the expressions of a track; returns [{key,label,emoji,value}] that are active. */
export function expressions(track, blend, names, p, live) {
  if (!names) return [];
  // Light smoothing against flicker in live mode.
  if (live && track.blend && track.blend.length === blend.length) {
    for (let i = 0; i < blend.length; i++) track.blend[i] += (blend[i] - track.blend[i]) * 0.6;
  } else track.blend = Float32Array.from(blend);
  const b = blendObject(track.blend, names);
  const active = [];
  for (const e of EXPRESSIONS) {
    const v = e.v(b);
    const was = track.expr.has(e.key);
    const on = was ? v > e.off : v > e.on;
    if (on) track.expr.add(e.key); else track.expr.delete(e.key);
    if (on) active.push({ key: e.key, label: e.label, emoji: e.emoji, value: v });
  }
  // Laugh includes smile and an open mouth: show only the stronger one.
  if (track.expr.has('laugh')) for (const k of ['smile', 'open']) {
    const i = active.findIndex((a) => a.key === k); if (i >= 0) active.splice(i, 1);
  }
  if (track.expr.has('surprise')) { const i = active.findIndex((a) => a.key === 'browsUp'); if (i >= 0) active.splice(i, 1); }

  // Eyes: both closed = blink, one closed = wink. The side comes from the landmarks
  // (the eye that is less open), so it is the person's own left/right eye.
  const blinkR = b.eyeBlinkRight, blinkL = b.eyeBlinkLeft;
  const hi = Math.max(blinkR, blinkL), lo = Math.min(blinkR, blinkL);
  const wasEyes = track.expr.has('eyes');
  if (hi > (wasEyes ? 0.4 : 0.5)) {
    track.expr.add('eyes');
    if (lo > 0.45) active.push({ key: 'blink', label: 'Eyes closed', emoji: '😌', value: (hi + lo) / 2 });
    else if (hi - lo > 0.3) {
      const o = eyeOpen(p);
      const side = o.left < o.right ? 'left' : 'right';
      active.push({ key: 'wink', label: `Wink (${side} eye)`, emoji: '😉', value: hi });
    }
  } else track.expr.delete('eyes');
  return active;
}

/** The strongest blendshapes, for the bars. */
export function topBlend(blend, names, n = 6) {
  if (!names) return [];
  return [...blend.keys()].filter((i) => names[i] !== '_neutral')
    .sort((a, b) => blend[b] - blend[a]).slice(0, n).map((i) => ({ name: names[i], value: blend[i] }));
}

/* ---------- Head gestures ---------- */

const WINDOW = 1600;   // ms of history looked at for nods and shakes
const SWING = 6;       // degrees between turning points

/** Turning points of a series (alternating local min/max at least SWING apart). */
function swings(values) {
  let count = 0, dir = 0;
  let hi = values[0], lo = values[0];
  for (const v of values) {
    hi = Math.max(hi, v); lo = Math.min(lo, v);
    if (dir >= 0 && hi - v >= SWING) { count++; dir = -1; lo = v; }        // turned downwards
    else if (dir <= 0 && v - lo >= SWING) { count++; dir = 1; hi = v; }    // turned upwards
  }
  // The first movement out of rest is not a turning point.
  return Math.max(0, count - 1);
}

/** Turn between two rotations, around the head's own axes (degrees): x = nodding axis,
    y = shaking axis, z = tilting axis. dR = Rprevᵀ·R; for small turns its skew part is the axis × angle.
    This keeps nodding and shaking apart even while the head is tilted. */
function localTurn(Rp, R) {
  const m = (r, c) => Rp[r] * R[c] + Rp[3 + r] * R[3 + c] + Rp[6 + r] * R[6 + c]; // (Rpᵀ R)[r][c]
  const k = 90 / Math.PI; // ½ · 180/π
  return { x: (m(2, 1) - m(1, 2)) * k, y: (m(0, 2) - m(2, 0)) * k, z: (m(1, 0) - m(0, 1)) * k };
}

/** Feeds the pose into the track; returns the gestures to show (live) or the static ones (photo). */
export function gestures(track, pose, now, live, R) {
  const out = [];
  if (Math.abs(pose.roll) > 15) out.push({ key: 'tilt', label: `Tilt ${pose.roll > 0 ? '→' : '←'}`, emoji: '↻' });
  if (Math.abs(pose.yaw) > 25) out.push({ key: 'turn', label: `Turned ${pose.yaw > 0 ? '→' : '←'}`, emoji: '↔' });
  if (pose.pitch > 20) out.push({ key: 'up', label: 'Looking up', emoji: '↑' });
  else if (pose.pitch < -22) out.push({ key: 'down', label: 'Looking down', emoji: '↓' });
  if (!live || !R) return out;

  // Integrate the turns around the head's own axes; nods and shakes are swings in these.
  if (track.lastR && now - track.lastT < 400) {
    const d = localTurn(track.lastR, R);
    track.nod += d.x; track.shake += d.y; track.tilt += d.z;
  } else { track.nod = 0; track.shake = 0; track.tilt = 0; track.history = []; }
  track.lastR = R.slice(); track.lastT = now;
  track.history.push({ t: now, nod: track.nod, shake: track.shake, tilt: track.tilt });
  while (track.history.length && now - track.history[0].t > WINDOW) track.history.shift();
  const h = track.history;
  if (h.length >= 6 && now > track.cool) {
    const nod = h.map((s) => s.nod), shake = h.map((s) => s.shake);
    const range = (a) => Math.max(...a) - Math.min(...a);
    const rn = range(nod), rs = range(shake), rt = range(h.map((s) => s.tilt));
    let ev = null;
    // The swinging axis must clearly lead — also over tilting (rocking the head or the camera).
    if (swings(nod) >= 2 && rn > rs * 1.5 && rn > rt) ev = { key: 'nod', label: 'Nod — yes', emoji: '👍' };
    else if (swings(shake) >= 2 && rs > rn * 1.5 && rs > rt) ev = { key: 'shake', label: 'Shake — no', emoji: '👎' };
    if (ev) {
      track.events.push({ ...ev, until: now + 1800 });
      track.cool = now + 900;
      track.history = [];
    }
  }
  track.events = track.events.filter((e) => e.until > now);
  // Newest event first, then the static ones.
  return [...track.events.slice().reverse(), ...out];
}
