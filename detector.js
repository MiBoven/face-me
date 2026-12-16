/* Face me — detector facade. Runs the engine in a worker (own thread, GPU via OffscreenCanvas);
   if the worker can't start it, the engine runs on the main thread instead. */

export class Detector {
  constructor() {
    this.worker = null;
    this.local = null;      // engine on the main thread (fallback)
    this.where = null;      // 'worker' | 'main'
    this.delegate = null;   // 'GPU' | 'CPU'
    this.busy = false;
    this.seq = 0;
    this.pending = new Map();
    this.onerror = null;
  }

  async init({ delegate = 'auto', numFaces = 4, allowWorker = true } = {}) {
    this.dispose();
    if (allowWorker && typeof Worker !== 'undefined') {
      try {
        await this._initWorker(delegate, numFaces);
        return;
      } catch (e) {
        console.warn('[Face me] Worker could not start the detector, using the main thread:', e);
        this.worker?.terminate();
        this.worker = null;
      }
    }
    const { createEngine } = await import('./engine.js');
    const { scanTiled } = await import('./scan.js');
    this.local = await createEngine({ delegate, numFaces });
    this.scanTiled = scanTiled;
    this.where = 'main';
    this.delegate = this.local.delegate;
  }

  _initWorker(delegate, numFaces) {
    return new Promise((resolve, reject) => {
      const w = new Worker(new URL('./detector.worker.js', import.meta.url), { type: 'module' });
      this.worker = w;
      const timer = setTimeout(() => reject(new Error('Worker start timed out')), 60000);
      w.onerror = (e) => { clearTimeout(timer); reject(new Error(e.message || 'Worker error')); };
      w.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') {
          clearTimeout(timer);
          this.where = 'worker';
          this.delegate = m.delegate;
          w.onmessage = (ev) => this._message(ev.data);
          w.onerror = (ev) => { this.onerror?.(new Error(ev.message || 'Worker error')); };
          resolve();
        } else if (m.type === 'error') {
          clearTimeout(timer);
          reject(new Error(m.message));
        }
      };
      w.postMessage({ type: 'init', delegate, numFaces });
    });
  }

  _message(m) {
    const p = this.pending.get(m.id);
    if (!p) return;
    this.pending.delete(m.id);
    if (m.type === 'result') p.resolve({ ...m.result, ms: m.ms });
    else p.reject(new Error(m.message));
  }

  setNumFaces(n) {
    if (this.worker) this.worker.postMessage({ type: 'faces', n });
    else this.local?.setNumFaces(n);
  }

  /** bitmap: ImageBitmap (ownership passes to the detector). mode: 'video' | 'image'. */
  async detect(bitmap, { mode = 'video', ts = performance.now(), scan = false, maxFaces = 20 } = {}) {
    this.busy = true;
    try {
      if (this.worker) {
        const id = ++this.seq;
        return await new Promise((resolve, reject) => {
          this.pending.set(id, { resolve, reject });
          this.worker.postMessage({ type: 'detect', id, bitmap, mode, ts, scan, maxFaces }, [bitmap]);
        });
      }
      const t0 = performance.now();
      let r;
      if (mode === 'video') r = this.local.detectVideo(bitmap, ts);
      else if (scan) r = await this.scanTiled(this.local, bitmap, maxFaces);
      else r = await this.local.detectImage(bitmap);
      bitmap.close?.();
      return { ...r, ms: performance.now() - t0 };
    } finally {
      this.busy = false;
    }
  }

  dispose() {
    for (const p of this.pending.values()) p.reject(new Error('Detector restarted'));
    this.pending.clear();
    this.worker?.terminate();
    this.worker = null;
    this.local?.close();
    this.local = null;
    this.busy = false;
  }
}
