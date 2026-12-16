/* Face me — known people: names with face fingerprints (SFace embeddings) and, for each view, the
   aligned face picture it was made from; kept in this browser only. */
import { all, put, remove, clear } from './store.js';

/** Cosine similarity from which a face counts as that person. SFace's own threshold is 0.363;
    a little stricter here, as a wrong name is worse than "unknown". */
export const THRESHOLD = 0.4;
const MAX_SAMPLES = 30;
const STORE = 'people';

let people = [];

const dot = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };

export async function loadPeople() {
  people = (await all(STORE, true)).sort((a, b) => a.name.localeCompare(b.name));
  for (const p of people) {
    p.pictures ||= [];
    while (p.pictures.length < p.samples.length) p.pictures.push(null);
  }
  return people;
}

/** Asks the browser to keep the people even when space runs short (it may still say no). */
let persistAsked = false;
function keepStorage() {
  if (persistAsked || !navigator.storage?.persist) return;
  persistAsked = true;
  navigator.storage.persisted().then((yes) => yes || navigator.storage.persist()).catch(() => {});
}

/** A face picture of the person (the first view that has one), or null. */
export function avatar(p) { return p.pictures?.find(Boolean) || null; }

export function listPeople() { return people; }

/** Similarity of a fingerprint to every known person (best of their samples), best first. */
export function scores(e) {
  return people.map((p) => ({ person: p, score: Math.max(...p.samples.map((s) => dot(s, e))) }))
    .sort((a, b) => b.score - a.score);
}

/** Adds fingerprints (and their face pictures, if any) to a person (made if the name is new).
    Near-identical views are skipped. */
export async function teach(name, embeddings, pictures = []) {
  name = name.trim().slice(0, 40);
  if (!name) throw new Error('Please enter a name.');
  let p = people.find((x) => x.name.toLowerCase() === name.toLowerCase());
  if (!p) {
    p = { id: `p${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, name, samples: [], pictures: [], created: Date.now() };
    people.push(p);
  }
  let added = 0;
  embeddings.forEach((e, k) => {
    const same = p.samples.findIndex((s) => dot(s, e) > 0.97);
    if (same >= 0) { if (!p.pictures[same] && pictures[k]) p.pictures[same] = pictures[k]; return; }
    p.samples.push(Float32Array.from(e));
    p.pictures.push(pictures[k] || null);
    added++;
  });
  // Keep the newest views when there are too many.
  if (p.samples.length > MAX_SAMPLES) {
    p.samples = p.samples.slice(-MAX_SAMPLES);
    p.pictures = p.pictures.slice(-MAX_SAMPLES);
  }
  await put(STORE, p);
  keepStorage();
  people.sort((a, b) => a.name.localeCompare(b.name));
  return { person: p, added };
}

export async function renamePerson(id, name) {
  const p = people.find((x) => x.id === id);
  name = name.trim().slice(0, 40);
  if (!p || !name) return;
  p.name = name;
  await put(STORE, p);
  people.sort((a, b) => a.name.localeCompare(b.name));
}

export async function forgetPerson(id) {
  people = people.filter((x) => x.id !== id);
  await remove(STORE, id);
}

export async function forgetAll() {
  people = [];
  await clear(STORE);
}

/* ---------- Export and import ---------- */

/** Everything another program needs to use the fingerprints: they are only comparable with
    fingerprints of the same model, made with the same alignment. */
export const MODEL_INFO = {
  name: 'SFace',
  file: 'face_recognition_sface_2021dec_int8bq.onnx (OpenCV Zoo, Apache License 2.0)',
  source: 'https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface',
  dimensions: 128,
  normalisation: 'L2 — every fingerprint has length 1',
  metric: 'cosine similarity = dot product of two fingerprints (1 = identical)',
  threshold: THRESHOLD,
  alignment: 'similarity transform (least squares) of 5 points — centre of the eye in the picture\'s left, centre of the eye on the right, nose tip, left mouth corner, right mouth corner — onto (38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041) in a 112 × 112 picture; the same as OpenCV FaceRecognizerSF.alignCrop',
  input: 'RGB, values 0–255, shape 1 × 3 × 112 × 112 (as OpenCV blobFromImage with swapRB)',
  compatible: 'OpenCV FaceRecognizerSF with the SFace model (feature() + match() with FR_COSINE); not with other face recognition models',
};

export const PICTURE_INFO = {
  type: 'JPEG as data URL, one per fingerprint (null where a view has none, e.g. views learned before version 0.3.2)',
  size: '224 × 224',
  alignment: 'the same alignment as the fingerprints, shifted by 56 px: the centre 112 × 112 is exactly the model input (also the usual ArcFace/InsightFace 112 × 112 alignment); the margin lets other tools find the face themselves',
};

/** All people as a plain object for a JSON file; with pictures, also the face pictures. */
export function exportData({ pictures = false } = {}) {
  return {
    format: 'face-me-people',
    version: 1,
    exported: new Date().toISOString(),
    app: 'Face me (https://face-me.michels.world)',
    model: MODEL_INFO,
    ...(pictures ? { pictures: PICTURE_INFO } : {}),
    people: people.map((p) => ({
      name: p.name,
      created: new Date(p.created || Date.now()).toISOString(),
      fingerprints: p.samples.map((s) => Array.from(s, (v) => Math.round(v * 1e6) / 1e6)),
      ...(pictures ? { pictures: p.samples.map((_, k) => p.pictures?.[k] || null) } : {}),
    })),
  };
}

/** The export as JSON text. */
export const exportText = (opts) => JSON.stringify(exportData(opts), null, 1);

/** Sizes (bytes) of the export without and with pictures, and how many views have a picture. */
export function exportSizes() {
  const views = people.reduce((n, p) => n + p.samples.length, 0);
  const withPic = people.reduce((n, p) => n + p.samples.filter((_, k) => p.pictures?.[k]).length, 0);
  const plain = exportText().length;
  // The pictures are plain ASCII (base64), so their characters are bytes.
  const pics = people.reduce((n, p) => n + p.samples.reduce((m, _, k) => m + (p.pictures?.[k]?.length || 4) + 2, 0), 0);
  return { views, withPic, plain, pictures: plain + pics + 400 };
}

/** Adds the people of an exported file (same names are merged). Returns { people, views }. */
export async function importData(data) {
  if (!data || data.format !== 'face-me-people' || !Array.isArray(data.people)) throw new Error('This is not a Face me people file.');
  if (data.model?.name !== MODEL_INFO.name || data.model?.dimensions !== MODEL_INFO.dimensions) {
    throw new Error(`The file was made with another recognition model (${data.model?.name || 'unknown'}) — its fingerprints can't be compared.`);
  }
  let count = 0, views = 0;
  for (const p of data.people) {
    const list = (p.fingerprints || []).filter((f) => Array.isArray(f) && f.length === MODEL_INFO.dimensions && f.every((v) => typeof v === 'number' && isFinite(v)))
      .map((f) => { const a = Float32Array.from(f); let l = 0; for (const v of a) l += v * v; l = Math.sqrt(l) || 1; return a.map((v) => v / l); });
    if (!p.name || !list.length) continue;
    // Face pictures, if the file has them (one per fingerprint, in the same order).
    const ok = (f) => Array.isArray(f) && f.length === MODEL_INFO.dimensions && f.every((v) => typeof v === 'number' && isFinite(v));
    const pics = (p.fingerprints || []).map((f, k) => {
      const pic = p.pictures?.[k];
      return ok(f) ? (typeof pic === 'string' && /^data:image\/(jpeg|png|webp);base64,/.test(pic) && pic.length < 400000 ? pic : null) : undefined;
    }).filter((x) => x !== undefined);
    const { added } = await teach(String(p.name), list, pics);
    count++; views += added;
  }
  return { people: count, views };
}
