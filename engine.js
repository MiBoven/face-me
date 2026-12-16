/* Face me — detection engine (MediaPipe FaceLandmarker).
   Runs inside the detector worker, or on the main thread as a fallback.
   Results are packed into flat typed arrays so they can be transferred cheaply. */
import { FaceLandmarker } from './vendor/mediapipe/vision_bundle.mjs';

const BASE = new URL('./', import.meta.url);
const WASM_LOADER = new URL('vendor/mediapipe/wasm/vision_wasm_module_internal.js', BASE).href;
const WASM_BINARY = new URL('vendor/mediapipe/wasm/vision_wasm_module_internal.wasm', BASE).href;
const MODEL = new URL('models/face_landmarker.task', BASE).href;

export const LANDMARKS = 478;

let factory = null;
let modelBuffer = null;

async function fileset() {
  // The loader is an ES module: import it ourselves (works in module workers and on the
  // main thread alike) and hand the factory over, instead of letting MediaPipe inject a script.
  if (!factory) factory = (await import(WASM_LOADER)).default;
  globalThis.ModuleFactory = factory;
  return { wasmLoaderPath: '', wasmBinaryPath: WASM_BINARY };
}

async function model() {
  if (!modelBuffer) {
    const res = await fetch(MODEL);
    if (!res.ok) throw new Error(`Model could not be loaded (${res.status})`);
    modelBuffer = new Uint8Array(await res.arrayBuffer());
  }
  return modelBuffer;
}

function hasWebGL2() {
  try {
    const c = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(1, 1) : document.createElement('canvas');
    return !!c.getContext('webgl2');
  } catch (e) { return false; }
}

async function makeLandmarker(fs, buf, d, runningMode, numFaces) {
  if (globalThis.ModuleFactory !== factory) globalThis.ModuleFactory = factory;
  // In a worker there is no document: give MediaPipe an OffscreenCanvas for its WebGL context.
  const canvas = d === 'GPU' && typeof document === 'undefined' ? new OffscreenCanvas(1, 1) : undefined;
  return FaceLandmarker.createFromOptions(fs, {
    baseOptions: { modelAssetBuffer: buf, delegate: d },
    ...(canvas ? { canvas } : {}),
    runningMode,
    numFaces,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
}

/** Photos may hold many faces; each detection pass looks for up to this many. */
const IMAGE_FACES = 12;

/** Creates the engine. delegate: 'auto' | 'GPU' | 'CPU'. One landmarker per running mode,
    each made on first use, so switching between photo and camera never rebuilds a graph. */
export async function createEngine({ delegate = 'auto', numFaces = 4 } = {}) {
  const fs = await fileset();
  const buf = await model();
  const order = delegate === 'CPU' ? ['CPU'] : delegate === 'GPU' ? ['GPU'] : (hasWebGL2() ? ['GPU', 'CPU'] : ['CPU']);
  let used = null;
  const lms = { VIDEO: null, IMAGE: null };
  let faces = numFaces;

  async function get(mode) {
    if (lms[mode]) return lms[mode];
    const n = mode === 'IMAGE' ? IMAGE_FACES : faces;
    let lastErr = null;
    for (const d of used ? [used] : order) {
      try {
        lms[mode] = await makeLandmarker(fs, buf, d, mode, n);
        used = d;
        return lms[mode];
      } catch (e) { lastErr = e; }
    }
    throw lastErr || new Error('Face landmarker could not be created');
  }

  await get('VIDEO');

  let lastTs = 0;
  let names = null;

  function pack(r, w, h) {
    const n = r.faceLandmarks.length;
    const landmarks = new Float32Array(n * LANDMARKS * 3);
    const blend = new Float32Array(n * 52);
    const matrices = new Float32Array(n * 16);
    for (let i = 0; i < n; i++) {
      const pts = r.faceLandmarks[i];
      const o = i * LANDMARKS * 3;
      for (let k = 0; k < pts.length && k < LANDMARKS; k++) {
        landmarks[o + k * 3] = pts[k].x;
        landmarks[o + k * 3 + 1] = pts[k].y;
        landmarks[o + k * 3 + 2] = pts[k].z;
      }
      const cats = r.faceBlendshapes?.[i]?.categories || [];
      if (!names && cats.length) names = cats.map((c) => c.categoryName);
      for (const c of cats) if (c.index < 52) blend[i * 52 + c.index] = c.score;
      const m = r.facialTransformationMatrixes?.[i]?.data;
      if (m) matrices.set(m.slice(0, 16), i * 16);
    }
    return { count: n, width: w, height: h, landmarks, blend, matrices, names };
  }

  return {
    get delegate() { return used; },
    setNumFaces(n) {
      faces = n;
      lms.VIDEO?.setOptions({ numFaces: n });
    },
    /** Single photo or tile; src is an ImageBitmap / canvas. */
    async detectImage(src) {
      const lm = await get('IMAGE');
      return pack(lm.detect(src), src.width, src.height);
    },
    /** Video frame with a timestamp in ms (must grow). */
    detectVideo(src, ts) {
      if (ts <= lastTs) ts = lastTs + 1;
      lastTs = ts;
      return pack(lms.VIDEO.detectForVideo(src, ts), src.width, src.height);
    },
    close() {
      for (const k of Object.keys(lms)) { try { lms[k]?.close(); } catch (e) { /* closed */ } lms[k] = null; }
    },
  };
}
