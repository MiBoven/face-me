/* Face me — the browser database (IndexedDB): own masks and known people. */

const DB = 'faceme';
const VERSION = 2;
let opening = null;

function db() {
  opening ||= new Promise((resolve, reject) => {
    const r = indexedDB.open(DB, VERSION);
    r.onupgradeneeded = () => {
      const d = r.result;
      if (!d.objectStoreNames.contains('masks')) d.createObjectStore('masks', { keyPath: 'id' });
      if (!d.objectStoreNames.contains('people')) d.createObjectStore('people', { keyPath: 'id' });
    };
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => { opening = null; reject(r.error); };
  });
  return opening;
}

export async function all(store) {
  try {
    const d = await db();
    return await new Promise((res, rej) => {
      const q = d.transaction(store).objectStore(store).getAll();
      q.onsuccess = () => res(q.result || []); q.onerror = () => rej(q.error);
    });
  } catch (e) { return []; }
}

export async function put(store, rec) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(store, 'readwrite'); t.objectStore(store).put(rec);
    t.oncomplete = () => res(); t.onerror = () => rej(t.error);
  });
}

export async function remove(store, id) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(store, 'readwrite'); t.objectStore(store).delete(id);
    t.oncomplete = () => res(); t.onerror = () => rej(t.error);
  });
}

export async function clear(store) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(store, 'readwrite'); t.objectStore(store).clear();
    t.oncomplete = () => res(); t.onerror = () => rej(t.error);
  });
}
