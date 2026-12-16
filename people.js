/* Face me — known people: names with face fingerprints (SFace embeddings), kept in this browser only. */
import { all, put, remove, clear } from './store.js';

/** Cosine similarity from which a face counts as that person. SFace's own threshold is 0.363;
    a little stricter here, as a wrong name is worse than "unknown". */
export const THRESHOLD = 0.4;
const MAX_SAMPLES = 30;
const STORE = 'people';

let people = [];

const dot = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };

export async function loadPeople() {
  people = (await all(STORE)).sort((a, b) => a.name.localeCompare(b.name));
  return people;
}

export function listPeople() { return people; }

/** Similarity of a fingerprint to every known person (best of their samples), best first. */
export function scores(e) {
  return people.map((p) => ({ person: p, score: Math.max(...p.samples.map((s) => dot(s, e))) }))
    .sort((a, b) => b.score - a.score);
}

/** Adds fingerprints to a person (made if the name is new). Near-identical views are skipped. */
export async function teach(name, embeddings) {
  name = name.trim().slice(0, 40);
  if (!name) throw new Error('Please enter a name.');
  let p = people.find((x) => x.name.toLowerCase() === name.toLowerCase());
  if (!p) {
    p = { id: `p${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, name, samples: [], created: Date.now() };
    people.push(p);
  }
  let added = 0;
  for (const e of embeddings) {
    if (p.samples.some((s) => dot(s, e) > 0.97)) continue;
    p.samples.push(Float32Array.from(e));
    added++;
  }
  // Keep the newest views when there are too many.
  if (p.samples.length > MAX_SAMPLES) p.samples = p.samples.slice(-MAX_SAMPLES);
  await put(STORE, p);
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
