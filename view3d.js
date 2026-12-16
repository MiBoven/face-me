/* Face me — 3D view: the face mesh as a wireframe that can be turned with mouse or finger.
   Shows that the face is known in 3D; with "Frontal" the head pose is taken out (rotation⁻¹). */
import { EDGES } from './overlay.js';
import { N, LM } from './analysis.js';

export class View3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.view = { yaw: -0.5, pitch: 0.15 };
    this.frontal = true;
    this.data = null;
    this.dirty = false;
    this._drag(canvas);
    new ResizeObserver(() => this._size()).observe(canvas);
  }

  _size() {
    const r = this.canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.request();
  }

  _drag(el) {
    let last = null;
    el.addEventListener('pointerdown', (e) => { last = { x: e.clientX, y: e.clientY }; el.setPointerCapture(e.pointerId); });
    el.addEventListener('pointermove', (e) => {
      if (!last) return;
      this.view.yaw += (e.clientX - last.x) * 0.01;
      this.view.pitch = Math.max(-1.5, Math.min(1.5, this.view.pitch + (e.clientY - last.y) * 0.01));
      last = { x: e.clientX, y: e.clientY };
      this.request();
    });
    const up = () => { last = null; };
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    el.addEventListener('dblclick', () => this.reset());
  }

  reset() { this.view = { yaw: -0.5, pitch: 0.15 }; this.request(); }
  setFrontal(on) { this.frontal = on; this.request(); }

  /** landmarks: normalised (x, y, z) × 478 of one face; R: row-major rotation; color: face colour. */
  set(landmarks, width, height, R, color, mirror) {
    this.data = landmarks ? { landmarks, width, height, R, color, mirror } : null;
    this.request();
  }

  request() {
    if (this.dirty) return;
    this.dirty = true;
    requestAnimationFrame(() => { this.dirty = false; this.draw(); });
  }

  draw() {
    const { ctx, canvas } = this;
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const d = this.data;
    if (!d) return;
    const { landmarks: l, width: iw, height: ih, R } = d;

    // Into a 3D space around the face centre: x right, y up, z towards the viewer.
    let cx = 0, cy = 0, cz = 0;
    for (let k = 0; k < N * 3; k += 3) { cx += l[k]; cy += l[k + 1]; cz += l[k + 2]; }
    cx /= N; cy /= N; cz /= N;
    const P = new Float32Array(N * 3);
    for (let k = 0; k < N * 3; k += 3) {
      let x = (l[k] - cx) * iw, y = -(l[k + 1] - cy) * ih, z = -(l[k + 2] - cz) * iw;
      if (this.frontal && R) {
        // R maps the face's own frame to the camera; its transpose turns the head back to the front.
        const fx = R[0] * x + R[3] * y + R[6] * z;
        const fy = R[1] * x + R[4] * y + R[7] * z;
        const fz = R[2] * x + R[5] * y + R[8] * z;
        x = fx; y = fy; z = fz;
      }
      P[k] = d.mirror ? -x : x; P[k + 1] = y; P[k + 2] = z;
    }

    // Turn by the view angles and project (orthographic).
    const cyw = Math.cos(this.view.yaw), syw = Math.sin(this.view.yaw);
    const cp = Math.cos(this.view.pitch), sp = Math.sin(this.view.pitch);
    let ext = 1;
    for (let k = 0; k < N * 3; k += 3) ext = Math.max(ext, Math.hypot(P[k], P[k + 1], P[k + 2]));
    const s = Math.min(W, H) * 0.44 / ext;
    const S = new Float32Array(N * 3);
    for (let k = 0; k < N * 3; k += 3) {
      const x = P[k], y = P[k + 1], z = P[k + 2];
      const x1 = cyw * x + syw * z, z1 = -syw * x + cyw * z;
      const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;
      S[k] = W / 2 + x1 * s; S[k + 1] = H / 2 - y2 * s; S[k + 2] = z2 / ext; // depth −1…1
    }

    // Mesh in depth bands: far edges faint, near edges bright.
    const color = d.color;
    const bands = 5;
    const groups = Array.from({ length: bands }, () => []);
    const e = EDGES.mesh;
    for (let i = 0; i < e.length; i += 2) {
      const z = (S[e[i] * 3 + 2] + S[e[i + 1] * 3 + 2]) / 2;
      groups[Math.max(0, Math.min(bands - 1, Math.floor((z + 1) / 2 * bands)))].push(i);
    }
    ctx.lineCap = 'round';
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    groups.forEach((g, b) => {
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.12 + 0.7 * (b / (bands - 1)) ** 1.4;
      ctx.lineWidth = dpr * (0.6 + 0.6 * b / (bands - 1));
      ctx.beginPath();
      for (const i of g) {
        const a = e[i] * 3, c = e[i + 1] * 3;
        ctx.moveTo(S[a], S[a + 1]); ctx.lineTo(S[c], S[c + 1]);
      }
      ctx.stroke();
    });
    ctx.globalAlpha = 1;
    const line = (edges, c, w) => {
      ctx.strokeStyle = c; ctx.lineWidth = w * dpr;
      ctx.beginPath();
      for (let i = 0; i < edges.length; i += 2) {
        const a = edges[i] * 3, b = edges[i + 1] * 3;
        ctx.moveTo(S[a], S[a + 1]); ctx.lineTo(S[b], S[b + 1]);
      }
      ctx.stroke();
    };
    line(EDGES.eyes, '#ffffff', 1.4);
    line(EDGES.lips, '#ff5d8f', 1.6);
    line(EDGES.brows, color, 1.8);
    for (const c of [LM.rIris, LM.lIris]) {
      ctx.fillStyle = '#3ecf8e';
      ctx.beginPath(); ctx.arc(S[c * 3], S[c * 3 + 1], 2.4 * dpr, 0, Math.PI * 2); ctx.fill();
    }
  }
}
