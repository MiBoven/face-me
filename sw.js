/* Face me service worker — offline support.
   App files: stale-while-revalidate. Face model and MediaPipe (≈18 MB): cache-first in a cache
   of their own that survives app updates and is only replaced when the engine version changes. */
const CACHE = 'faceme-v0.1.0';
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
];
const isEngine = (path) => path.startsWith('/vendor/') || path.startsWith('/models/');

self.addEventListener('install', (event) => {
  event.waitUntil(Promise.all([
    caches.open(CACHE).then((c) => c.addAll(ASSETS)),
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
