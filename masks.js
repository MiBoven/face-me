/* Face me — 3D masks.
   Two kinds, both defined by files in masks/ (see masks/README.md) or added in the app:
   - face masks: a texture in the UV layout of the canonical face model, laid onto the 3D face mesh,
     so it follows every expression;
   - head objects: glTF models (.glb) in the canonical face space (cm), following the head pose.
   Everything is drawn with three.js into an own WebGL canvas that is then put onto the stage. */
import * as THREE from './vendor/three/three.module.js';
import { GLTFLoader } from './vendor/three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from './vendor/three/addons/environments/RoomEnvironment.js';
import { POSITIONS, UVS, TRIANGLES } from './facemodel.js';

const NP = 468;

/* ---------- Renderer ---------- */

/**
 * Head transform fitted to the face points as they are drawn: world = s·R·c + t for every canonical
 * point c (similarity fit, Horn's quaternion method). Fitting to the points themselves keeps the
 * objects exactly in place on the visible face.
 */
function fitHead(world) {
  let cx = 0, cy = 0, cz = 0, px = 0, py = 0, pz = 0;
  for (let i = 0; i < NP; i++) {
    cx += POSITIONS[i * 3]; cy += POSITIONS[i * 3 + 1]; cz += POSITIONS[i * 3 + 2];
    px += world[i * 3]; py += world[i * 3 + 1]; pz += world[i * 3 + 2];
  }
  cx /= NP; cy /= NP; cz /= NP; px /= NP; py /= NP; pz /= NP;
  // Cross-covariance of the centred point sets.
  let Sxx = 0, Sxy = 0, Sxz = 0, Syx = 0, Syy = 0, Syz = 0, Szx = 0, Szy = 0, Szz = 0;
  for (let i = 0; i < NP; i++) {
    const ax = POSITIONS[i * 3] - cx, ay = POSITIONS[i * 3 + 1] - cy, az = POSITIONS[i * 3 + 2] - cz;
    const bx = world[i * 3] - px, by = world[i * 3 + 1] - py, bz = world[i * 3 + 2] - pz;
    Sxx += ax * bx; Sxy += ax * by; Sxz += ax * bz;
    Syx += ay * bx; Syy += ay * by; Syz += ay * bz;
    Szx += az * bx; Szy += az * by; Szz += az * bz;
  }
  const N = [
    [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
    [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
    [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
    [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz],
  ];
  const [w, x, y, z] = topEigenvector(N);
  const R = [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ];
  // Scale from the picture plane only: the depth of the landmarks is the least reliable part.
  let num_ = 0, den = 0;
  for (let i = 0; i < NP; i++) {
    const ax = POSITIONS[i * 3] - cx, ay = POSITIONS[i * 3 + 1] - cy, az = POSITIONS[i * 3 + 2] - cz;
    const rx = R[0] * ax + R[1] * ay + R[2] * az, ry = R[3] * ax + R[4] * ay + R[5] * az;
    num_ += rx * (world[i * 3] - px) + ry * (world[i * 3 + 1] - py);
    den += rx * rx + ry * ry;
  }
  const s = den > 0 ? num_ / den : 1;
  const t = [
    px - s * (R[0] * cx + R[1] * cy + R[2] * cz),
    py - s * (R[3] * cx + R[4] * cy + R[5] * cz),
    pz - s * (R[6] * cx + R[7] * cy + R[8] * cz),
  ];
  return new THREE.Matrix4().set(
    s * R[0], s * R[1], s * R[2], t[0],
    s * R[3], s * R[4], s * R[5], t[1],
    s * R[6], s * R[7], s * R[8], t[2],
    0, 0, 0, 1,
  );
}

/** Eigenvector of the largest eigenvalue of a symmetric 4×4 matrix (Jacobi rotations). */
function topEigenvector(N) {
  const A = N.map((r) => r.slice());
  const V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (let sweep = 0; sweep < 24; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += A[p][q] * A[p][q];
    if (off < 1e-18) break;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) {
      if (Math.abs(A[p][q]) < 1e-30) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), sn = t * c;
      for (let k = 0; k < 4; k++) { const kp = A[k][p], kq = A[k][q]; A[k][p] = c * kp - sn * kq; A[k][q] = sn * kp + c * kq; }
      for (let k = 0; k < 4; k++) { const pk = A[p][k], qk = A[q][k]; A[p][k] = c * pk - sn * qk; A[q][k] = sn * pk + c * qk; }
      for (let k = 0; k < 4; k++) { const vp = V[k][p], vq = V[k][q]; V[k][p] = c * vp - sn * vq; V[k][q] = sn * vp + c * vq; }
    }
  }
  let best = 0;
  for (let k = 1; k < 4; k++) if (A[k][k] > A[best][best]) best = k;
  return [V[0][best], V[1][best], V[2][best], V[3][best]];
}

export class MaskRenderer {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, alpha: true, antialias: true, premultipliedAlpha: true });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();
    this.scene.environmentIntensity = 0.9;
    // Lights shine in both passes (layer 0: head and objects, layer 1: face masks).
    const ambient = new THREE.AmbientLight(0xffffff, 0.55);
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(-0.4, 0.8, 1);
    ambient.layers.enableAll(); sun.layers.enableAll();
    this.scene.add(ambient, sun);
    this.renderer.autoClear = false;
    this.camera = new THREE.OrthographicCamera(0, 1, 0, -1, -100000, 100000);

    this.loader = new GLTFLoader();
    this.texLoader = new THREE.TextureLoader();
    this.models = new Map();      // url → Promise<THREE.Object3D>
    this.textures = new Map();    // url → Promise<THREE.Texture>
    this.active = [];             // definitions
    this.faceDef = null; this.faceTex = null;
    this.objects = [];            // [{def, scene}]
    this.slots = new Map();       // track id → slot
    this.version = 0;
    this.onchange = null;         // called when something finished loading

    // Shared, static parts of the face mesh.
    this.index = new THREE.BufferAttribute(TRIANGLES, 1);
    this.uv = new THREE.BufferAttribute(UVS, 2);
    this.occluderMat = new THREE.MeshBasicMaterial({ colorWrite: false });
    this.skullGeo = new THREE.SphereGeometry(1, 24, 18);
  }

  get enabled() { return this.active.length > 0; }

  _texture(url) {
    if (!this.textures.has(url)) {
      this.textures.set(url, this.texLoader.loadAsync(url).then((t) => {
        t.colorSpace = THREE.SRGBColorSpace;
        t.anisotropy = 4;
        return t;
      }));
    }
    return this.textures.get(url);
  }

  _model(url) {
    if (!this.models.has(url)) this.models.set(url, this.loader.loadAsync(url).then((g) => g.scene));
    return this.models.get(url);
  }

  /** Sets the masks to show (definitions). Loads what is missing; onchange fires when it is ready. */
  async setMasks(defs) {
    const v = ++this.version;
    this.active = defs;
    const faceDef = defs.find((d) => d.face) || null;
    const objDefs = defs.filter((d) => d.object);
    const errors = [];
    const [tex, scenes] = await Promise.all([
      faceDef ? this._texture(faceDef.face.url).catch((e) => { errors.push(`${faceDef.name}: ${e.message || 'picture not readable'}`); return null; }) : null,
      Promise.all(objDefs.map((d) => this._model(d.object.url).catch((e) => { errors.push(`${d.name}: ${e.message || 'model not readable'}`); return null; }))),
    ]);
    if (v !== this.version) return errors;
    this.faceDef = tex ? faceDef : null;
    this.faceTex = tex;
    this.objects = objDefs.map((d, i) => ({ def: d, scene: scenes[i] })).filter((o) => o.scene);
    for (const slot of this.slots.values()) this._dropSlot(slot);
    this.slots.clear();
    this.onchange?.();
    return errors;
  }

  _faceMaterial() {
    const f = this.faceDef.face;
    // Lit part (shading) plus an unlit part, so the paint keeps its colours.
    return new THREE.MeshLambertMaterial({
      map: this.faceTex, emissiveMap: this.faceTex, emissive: 0xffffff,
      emissiveIntensity: 1 - f.shading, color: new THREE.Color(f.shading, f.shading, f.shading),
      // Own pass with its own depth (only against itself), see render().
      transparent: true, opacity: f.opacity, depthWrite: true, depthTest: true,
    });
  }

  _makeSlot() {
    const geo = new THREE.BufferGeometry();
    geo.setIndex(this.index);
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NP * 3), 3));
    geo.setAttribute('uv', this.uv);
    const slot = { geo, seen: 0 };
    // Invisible head: the face itself and a skull, only written into the depth buffer, so that the
    // parts of the objects behind the head are hidden.
    slot.occluder = new THREE.Mesh(geo, this.occluderMat);
    slot.occluder.renderOrder = -10;
    slot.occluder.frustumCulled = false;
    this.scene.add(slot.occluder);
    slot.head = new THREE.Group();
    slot.head.matrixAutoUpdate = false;
    const skull = new THREE.Mesh(this.skullGeo, this.occluderMat);
    // Kept behind the face surface everywhere, so it never covers the face itself.
    skull.position.set(0, 1.2, -4.6);
    skull.scale.set(7.3, 10, 7.6);
    skull.renderOrder = -10;
    slot.head.add(skull);
    this.scene.add(slot.head);
    if (this.faceDef) {
      slot.face = new THREE.Mesh(geo, this._faceMaterial());
      slot.face.frustumCulled = false;
      slot.face.layers.set(1);
      this.scene.add(slot.face);
    }
    for (const o of this.objects) {
      const holder = new THREE.Group();
      const d = o.def.object;
      holder.position.fromArray(d.position);
      holder.rotation.set(...d.rotation.map((a) => a * Math.PI / 180));
      holder.scale.setScalar(d.scale);
      holder.add(o.scene.clone(true));
      slot.head.add(holder);
    }
    return slot;
  }

  _dropSlot(slot) {
    this.scene.remove(slot.occluder, slot.head);
    if (slot.face) { this.scene.remove(slot.face); slot.face.material.dispose(); }
    slot.geo.dispose();
  }

  /**
   * Renders the masks for the faces of one frame and returns the canvas (same size as the picture,
   * not mirrored). faces[i] needs: id and p (pixel landmarks x, y, z × 478, mirrored if mirror).
   */
  render(faces, W, H, mirror) {
    if (this.canvas.width !== W || this.canvas.height !== H) this.renderer.setSize(W, H, false);
    const cam = this.camera;
    if (cam.right !== W || cam.bottom !== -H) { cam.left = 0; cam.right = W; cam.top = 0; cam.bottom = -H; cam.updateProjectionMatrix(); }
    const now = performance.now();
    for (const f of faces) {
      let slot = this.slots.get(f.id);
      if (!slot) { slot = this._makeSlot(); this.slots.set(f.id, slot); }
      slot.seen = now;
      const pos = slot.geo.attributes.position.array;
      const p = f.p;
      // Pixels (y down, z = closer when smaller) → world (y up, z towards the viewer), unmirrored.
      for (let i = 0; i < NP; i++) {
        pos[i * 3] = mirror ? W - p[i * 3] : p[i * 3];
        pos[i * 3 + 1] = -p[i * 3 + 1];
        pos[i * 3 + 2] = -p[i * 3 + 2];
      }
      slot.geo.attributes.position.needsUpdate = true;
      if (slot.face && this.faceDef.face.shading > 0) slot.geo.computeVertexNormals();
      slot.head.matrix.copy(fitHead(pos));
      slot.head.matrixWorldNeedsUpdate = true;
      slot.occluder.visible = slot.head.visible = true;
      if (slot.face) slot.face.visible = true;
    }
    for (const [id, slot] of this.slots) {
      if (slot.seen === now) continue;
      if (now - slot.seen > 3000) { this._dropSlot(slot); this.slots.delete(id); continue; }
      slot.occluder.visible = slot.head.visible = false;
      if (slot.face) slot.face.visible = false;
    }
    // Pass 1: face masks, painted onto the face. Pass 2 (fresh depth): the invisible head and the
    // objects — so the head can never hide a face mask, while glasses still lie on top of it.
    const r = this.renderer;
    r.clear();
    cam.layers.set(1);
    r.render(this.scene, cam);
    r.clearDepth();
    cam.layers.set(0);
    r.render(this.scene, cam);
    return this.canvas;
  }
}
