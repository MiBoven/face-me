/* Face me — detection worker. Keeps MediaPipe (WASM + WebGL) off the main thread. */
import { createEngine } from './engine.js';
import { scanTiled } from './scan.js';

let engine = null;

function transfer(r) { return [r.landmarks.buffer, r.blend.buffer, r.matrices.buffer]; }

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      if (engine) engine.close();
      engine = null;
      engine = await createEngine({ delegate: msg.delegate, numFaces: msg.numFaces });
      self.postMessage({ type: 'ready', delegate: engine.delegate });
    } else if (msg.type === 'faces') {
      engine?.setNumFaces(msg.n);
    } else if (msg.type === 'detect') {
      const bmp = msg.bitmap;
      if (!engine) { bmp.close?.(); self.postMessage({ type: 'result', id: msg.id, result: null }); return; }
      const t0 = performance.now();
      let r;
      if (msg.mode === 'video') r = engine.detectVideo(bmp, msg.ts);
      else if (msg.scan) r = await scanTiled(engine, bmp, msg.maxFaces);
      else r = await engine.detectImage(bmp);
      const ms = performance.now() - t0;
      bmp.close?.();
      self.postMessage({ type: 'result', id: msg.id, result: r, ms }, transfer(r));
    }
  } catch (err) {
    msg.bitmap?.close?.();
    self.postMessage({ type: 'error', id: msg.id, phase: msg.type, message: String(err && err.message || err) });
  }
};
