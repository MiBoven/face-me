/* Face me — recognition worker: SFace fingerprints in a thread of their own, so the face
   detection (in detector.worker.js) never waits for them. */
import { createRecognizer } from './recognize.js';

let rec = null;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      rec ||= await createRecognizer();
      self.postMessage({ type: 'ready', id: m.id });
    } else if (m.type === 'embed') {
      const t0 = performance.now();
      const r = await rec.embed(m.bitmap, m.landmarks, [...Array(m.count).keys()], m.width, m.height, m.pictures);
      m.bitmap.close?.();
      self.postMessage({ type: 'result', id: m.id, data: r.data, pictures: r.pictures, ms: performance.now() - t0 }, [r.data.buffer]);
    }
  } catch (err) {
    m.bitmap?.close?.();
    self.postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) });
  }
};
