/* Face me — recogniser facade: SFace in its own worker (thread), or on the main thread if the
   worker can't start. One request at a time; callers skip frames while it is busy. */

export class Recognizer {
  constructor() { this.worker = null; this.local = null; this.busy = false; this.ready = false; this.seq = 0; this.pending = new Map(); }

  async init(allowWorker = true) {
    if (this.ready) return;
    if (allowWorker && typeof Worker !== 'undefined') {
      try {
        const w = new Worker(new URL('./recognize.worker.js', import.meta.url), { type: 'module' });
        w.onmessage = (e) => this._message(e.data);
        w.onerror = (e) => { for (const p of this.pending.values()) p.reject(new Error(e.message || 'Recognition worker error')); this.pending.clear(); };
        this.worker = w;
        await this._call({ type: 'init' });
        this.ready = true;
        return;
      } catch (e) {
        console.warn('[Face me] Recognition worker could not start, using the main thread:', e);
        this.worker?.terminate(); this.worker = null;
      }
    }
    const { createRecognizer } = await import('./recognize.js');
    this.local = await createRecognizer();
    this.ready = true;
  }

  _call(msg, transfer = []) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id }, transfer);
    });
  }

  _message(m) {
    const p = this.pending.get(m.id);
    if (!p) return;
    this.pending.delete(m.id);
    if (m.type === 'error') p.reject(new Error(m.message)); else p.resolve(m);
  }

  /** Fingerprints (count × 128) of the faces whose normalised landmarks (count × 478 × 3) are given;
      bitmap is the picture they belong to (ownership passes here). With pictures, also the aligned
      face pictures. Returns { data, pictures }. */
  async embed(bitmap, landmarks, count, width, height, pictures = false) {
    this.busy = true;
    try {
      if (this.worker) {
        const r = await this._call({ type: 'embed', bitmap, landmarks, count, width, height, pictures }, [bitmap, landmarks.buffer]);
        return { data: r.data, pictures: r.pictures };
      }
      const out = await this.local.embed(bitmap, landmarks, [...Array(count).keys()], width, height, pictures);
      bitmap.close?.();
      return out;
    } finally { this.busy = false; }
  }

  dispose() { this.worker?.terminate(); this.worker = null; this.local = null; this.ready = false; }
}
