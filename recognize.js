/* Face me — face recognition with SFace (OpenCV Zoo, Apache 2.0) on ONNX Runtime Web (MIT).
   Runs in its own worker (recognize.worker.js), next to the detection, or on the main thread as a fallback. Everything is loaded from this
   site; nothing is sent anywhere. Each face becomes a "fingerprint" of 128 numbers (an embedding):
   the same person gives similar fingerprints across photos, different people give different ones. */
import * as ort from './vendor/onnxruntime/ort.wasm.min.mjs';

const BASE = new URL('./', import.meta.url);
// The block-quantised SFace model (weights stored as int8, ≈10.7 MB), with the unused graph inputs
// of the original export removed so that ONNX Runtime can run it.
const MODEL = new URL('models/face_recognition_sface_int8bq.onnx', BASE).href;

// Load the runtime only from this site, in this thread (no extra worker, no threads).
ort.env.wasm.wasmPaths = new URL('vendor/onnxruntime/', BASE).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.logLevel = 'error';

export const DIM = 128;
const SIZE = 112;
// Where SFace expects the eyes, the nose tip and the mouth corners in its 112 × 112 picture
// (left/right as seen in the picture) — the same points OpenCV's FaceRecognizerSF uses.
const DST = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
const N3 = 478 * 3;
// Face pictures (only when asked for, e.g. while learning a face): 224 × 224 JPEG with the same
// alignment, the face in the middle — its centre 112 × 112 is exactly the model's input.
export const PIC = 224;
const PIC_SHIFT = (PIC - SIZE) / 2;

/** The five points from the MediaPipe landmarks of face i (pixels, as seen in the picture). */
function fivePoints(lm, i, W, H) {
  const o = i * N3;
  const P = (k) => [lm[o + k * 3] * W, lm[o + k * 3 + 1] * H];
  const mid = (a, b) => { const p = P(a), q = P(b); return [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]; };
  return [mid(33, 133), mid(263, 362), P(1), P(61), P(291)];
}

/** Similarity transform (scale, rotation, shift) that brings src onto DST, by least squares. */
function similarity(src) {
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let k = 0; k < 5; k++) { sx += src[k][0]; sy += src[k][1]; dx += DST[k][0]; dy += DST[k][1]; }
  sx /= 5; sy /= 5; dx /= 5; dy /= 5;
  let num1 = 0, num2 = 0, den = 0;
  for (let k = 0; k < 5; k++) {
    const px = src[k][0] - sx, py = src[k][1] - sy, qx = DST[k][0] - dx, qy = DST[k][1] - dy;
    num1 += px * qx + py * qy; num2 += px * qy - py * qx; den += px * px + py * py;
  }
  const a = num1 / den, b = num2 / den;
  return { a, b, tx: dx - (a * sx - b * sy), ty: dy - (b * sx + a * sy) };
}

export async function createRecognizer() {
  // disable_quant_qdq: the int8 weights are turned into float weights once at load, instead of
  // running quantised maths — about six times faster here.
  const session = await ort.InferenceSession.create(MODEL, {
    executionProviders: ['wasm'], graphOptimizationLevel: 'extended', logSeverityLevel: 3,
    extra: { session: { disable_quant_qdq: '1' } },
  });
  const input = session.inputNames.includes('data') ? 'data' : session.inputNames[0];
  const output = session.outputNames[0];
  const canvas = new OffscreenCanvas(SIZE, SIZE);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  const data = new Float32Array(3 * SIZE * SIZE);
  let pic = null;

  /** The aligned face as a 224 × 224 JPEG data URL. */
  async function picture(src, t, W, H) {
    pic ||= new OffscreenCanvas(PIC, PIC);
    const c = pic.getContext('2d');
    c.imageSmoothingQuality = 'high';
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = '#000'; c.fillRect(0, 0, PIC, PIC);
    c.setTransform(t.a, t.b, -t.b, t.a, t.tx + PIC_SHIFT, t.ty + PIC_SHIFT);
    c.drawImage(src, 0, 0, W, H);
    const bytes = new Uint8Array(await (await pic.convertToBlob({ type: 'image/jpeg', quality: 0.88 })).arrayBuffer());
    let bin = '';
    for (let k = 0; k < bytes.length; k += 0x8000) bin += String.fromCharCode(...bytes.subarray(k, k + 0x8000));
    return 'data:image/jpeg;base64,' + btoa(bin);
  }

  return {
    /**
     * Fingerprints of some faces of a picture. src: ImageBitmap/canvas the landmarks belong to;
     * lm: normalised landmarks of all faces; which: face indices. Returns Float32Array(which.length × 128),
     * each fingerprint scaled to length 1 (so the dot product of two is their cosine similarity).
     * With pictures, also returns the aligned face pictures (data URLs): { data, pictures }.
     */
    async embed(src, lm, which, W = src.width, H = src.height, pictures = false) {
      const out = new Float32Array(which.length * DIM);
      const pics = pictures ? [] : null;
      for (let n = 0; n < which.length; n++) {
        const t = similarity(fivePoints(lm, which[n], W, H));
        if (pics) pics.push(await picture(src, t, W, H));
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.fillStyle = '#000'; ctx.fillRect(0, 0, SIZE, SIZE);
        // (x, y) → (a·x − b·y + tx, b·x + a·y + ty), and the picture is drawn at its own size.
        ctx.setTransform(t.a, t.b, -t.b, t.a, t.tx, t.ty);
        ctx.drawImage(src, 0, 0, W, H);
        const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
        // RGB planes, values 0–255 (as OpenCV's blobFromImage with swapRB).
        for (let i = 0, p = 0; i < SIZE * SIZE; i++, p += 4) {
          data[i] = px[p]; data[SIZE * SIZE + i] = px[p + 1]; data[2 * SIZE * SIZE + i] = px[p + 2];
        }
        const res = await session.run({ [input]: new ort.Tensor('float32', data, [1, 3, SIZE, SIZE]) });
        const f = res[output].data;
        let len = 0;
        for (let k = 0; k < DIM; k++) len += f[k] * f[k];
        len = Math.sqrt(len) || 1;
        for (let k = 0; k < DIM; k++) out[n * DIM + k] = f[k] / len;
      }
      return { data: out, pictures: pics };
    },
  };
}
