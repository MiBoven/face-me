/* Face me — mask catalogue: the masks of the masks/ folder and the user's own (kept in the browser).
   Kept apart from the renderer, so three.js is only loaded once a mask is switched on. */

const DB = 'faceme';
const STORE = 'masks';

function db() {
  return new Promise((resolve, reject) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE, { keyPath: 'id' });
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}
async function dbAll() {
  try {
    const d = await db();
    return await new Promise((res, rej) => {
      const q = d.transaction(STORE).objectStore(STORE).getAll();
      q.onsuccess = () => res(q.result || []); q.onerror = () => rej(q.error);
    });
  } catch (e) { return []; }
}
async function dbPut(rec) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(STORE, 'readwrite'); t.objectStore(STORE).put(rec);
    t.oncomplete = () => res(); t.onerror = () => rej(t.error);
  });
}
async function dbDelete(id) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(STORE, 'readwrite'); t.objectStore(STORE).delete(id);
    t.oncomplete = () => res(); t.onerror = () => rej(t.error);
  });
}

const num = (v, d) => (typeof v === 'number' && isFinite(v) ? v : d);
const vec = (v, d) => (Array.isArray(v) && v.length === 3 ? v.map((x, i) => num(x, d[i])) : d);

/** Turns a mask.json object into a definition; resolve(name) gives the URL of one of its files. */
function normalise(id, j, resolve, own) {
  const def = {
    id, own: !!own,
    name: String(j.name || id).slice(0, 40),
    icon: String(j.icon || (j.model ? '🎩' : '🎭')).slice(0, 8),
    thumb: j.thumb ? resolve(j.thumb) : null,
    face: null, object: null,
  };
  if (j.texture) {
    def.face = {
      url: resolve(j.texture),
      opacity: Math.max(0, Math.min(1, num(j.opacity, 1))),
      shading: Math.max(0, Math.min(1, num(j.shading, 0.35))),
    };
  }
  if (j.model) {
    def.object = {
      url: resolve(j.model),
      position: vec(j.position, [0, 0, 0]),
      rotation: vec(j.rotation, [0, 0, 0]),
      scale: num(j.scale, 1),
    };
  }
  return def.face || def.object ? def : null;
}

/** All masks: those of the masks/ folder (listed in masks/index.json), then the user's own. */
export async function loadCatalog() {
  const list = [];
  try {
    const idx = await (await fetch('masks/index.json', { cache: 'no-cache' })).json();
    const found = await Promise.all((idx.masks || []).map(async (folder) => {
      try {
        const base = new URL(`masks/${folder}/`, location.href);
        const j = await (await fetch(new URL('mask.json', base))).json();
        return normalise(`app:${folder}`, j, (n) => new URL(n, base).href);
      } catch (e) { console.warn(`[Face me] mask "${folder}" could not be read:`, e); return null; }
    }));
    list.push(...found.filter(Boolean));
  } catch (e) { console.warn('[Face me] masks/index.json could not be read:', e); }
  for (const rec of await dbAll()) {
    const urls = {};
    for (const [n, b] of Object.entries(rec.files || {})) urls[n] = URL.createObjectURL(b);
    const def = normalise(rec.id, rec.def, (n) => urls[n] || '', true);
    if (def) list.push(def);
  }
  return list;
}

const ext = (n) => (n.split('.').pop() || '').toLowerCase();
const IMG = ['png', 'jpg', 'jpeg', 'webp', 'avif', 'gif'];

/** Adds the user's own mask files (stored in the browser). Returns the new ids.
    Either a mask.json with the files it names, or single pictures (face masks) / .glb models (head objects). */
export async function importMaskFiles(files) {
  files = [...files];
  const byName = Object.fromEntries(files.map((f) => [f.name, f]));
  const recs = [];
  const json = files.find((f) => ext(f.name) === 'json');
  if (json) {
    const j = JSON.parse(await json.text());
    const need = [j.texture, j.model, j.thumb].filter(Boolean);
    const missing = need.filter((n) => !byName[n]);
    if (missing.length) throw new Error(`Please choose these files together with ${json.name}: ${missing.join(', ')}`);
    recs.push({ def: j, files: Object.fromEntries(need.map((n) => [n, byName[n]])) });
  } else {
    for (const f of files) {
      const name = f.name.replace(/\.[^.]+$/, '');
      if (IMG.includes(ext(f.name))) recs.push({ def: { name, icon: '🎭', texture: f.name }, files: { [f.name]: f } });
      else if (ext(f.name) === 'glb') recs.push({ def: { name, icon: '🧩', model: f.name }, files: { [f.name]: f } });
    }
  }
  if (!recs.length) throw new Error('No mask files: choose a mask.json with its files, pictures (face masks) or .glb models.');
  const ids = [];
  for (const r of recs) {
    const id = `own:${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
    await dbPut({ id, def: r.def, files: r.files });
    ids.push(id);
  }
  return ids;
}

export function removeOwnMask(id) { return dbDelete(id); }
