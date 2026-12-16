/* Face me service worker — offline support.
   App files and masks: stale-while-revalidate. Face model, MediaPipe and three.js (≈20 MB):
   cache-first in a cache of their own that survives app updates. The face recognition files
   (SFace, ONNX Runtime, ≈25 MB) are not fetched ahead: only when recognition is switched on,
   then they are kept in the same cache. */
const CACHE = 'faceme-v0.4.0';
const ENGINE_CACHE = 'faceme-engine-mp1.4.0';
const ASSETS = [
  '/',
  '/index.html',
  '/style.css',
  '/app.js',
  '/detector.js',
  '/detector.worker.js',
  '/engine.js',
  '/scan.js',
  '/analysis.js',
  '/overlay.js',
  '/view3d.js',
  '/maskcatalog.js',
  '/masks.js',
  '/facemodel.js',
  '/store.js',
  '/people.js',
  '/recognize.js',
  '/recognize.worker.js',
  '/recognizer.js',
  '/masks/index.json',
  '/masks/face-uv-template.png',
  '/manifest.json',
  '/favicon.ico',
  '/icons/logo.svg',
  '/icons/favicon-16x16.png',
  '/icons/favicon-32x32.png',
  '/icons/apple-touch-icon.png',
  '/icons/android-chrome-192x192.png',
  '/icons/android-chrome-512x512.png',
];
const ENGINE = [
  '/vendor/mediapipe/vision_bundle.mjs',
  '/vendor/mediapipe/wasm/vision_wasm_module_internal.js',
  '/vendor/mediapipe/wasm/vision_wasm_module_internal.wasm',
  '/models/face_landmarker.task',
  '/vendor/three/three.module.js',
  '/vendor/three/three.core.js',
  '/vendor/three/addons/loaders/GLTFLoader.js',
  '/vendor/three/addons/utils/BufferGeometryUtils.js',
  '/vendor/three/addons/utils/SkeletonUtils.js',
  '/vendor/three/addons/environments/RoomEnvironment.js',
];

/** The masks of the masks/ folder: every mask.json and the files it names. */
async function maskFiles() {
  const urls = [];
  try {
    const idx = await (await fetch('/masks/index.json', { cache: 'no-cache' })).json();
    for (const folder of idx.masks || []) {
      const base = `/masks/${folder}/`;
      urls.push(base + 'mask.json');
      try {
        const j = await (await fetch(base + 'mask.json', { cache: 'no-cache' })).json();
        for (const n of [j.texture, j.model, j.thumb]) if (n) urls.push(new URL(n, self.location.origin + base).pathname);
      } catch (e) { /* a broken mask must not stop the install */ }
    }
  } catch (e) { /* no masks */ }
  return urls;
}
const isEngine = (path) => path.startsWith('/vendor/') || path.startsWith('/models/');

self.addEventListener('install', (event) => {
  event.waitUntil(Promise.all([
    caches.open(CACHE).then(async (c) => {
      await c.addAll(ASSETS);
      for (const url of await maskFiles()) { try { await c.add(url); } catch (e) { /* skip */ } }
    }),
    // The engine files are only fetched if they are not cached yet.
    caches.open(ENGINE_CACHE).then(async (c) => {
      for (const url of ENGINE) if (!(await c.match(url))) await c.add(url);
    }),
  ]).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('faceme-') && k !== CACHE && k !== ENGINE_CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (isEngine(url.pathname)) {
    event.respondWith(caches.open(ENGINE_CACHE).then(async (cache) => {
      const cached = await cache.match(url.pathname);
      if (cached) return cached;
      const res = await fetch(req);
      if (res && res.ok) cache.put(url.pathname, res.clone());
      return res;
    }));
    return;
  }
  event.respondWith(
    caches.open(CACHE).then(async (cache) => {
      const cached = await cache.match(req, { ignoreSearch: true });
      const network = fetch(req)
        .then((res) => { if (res && res.ok && res.type === 'basic') cache.put(req, res.clone()); return res; })
        .catch(() => cached);
      return cached || network;
    })
  );
});
