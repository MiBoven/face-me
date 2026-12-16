/* Face me — the app: start screen, camera and photo, render loop, face cards, settings. */
import { Detector } from './detector.js';
import { Tracker, facePoints, bounds, rotation, headPose, expressions, gestures, topBlend, smoothPoints, N } from './analysis.js';
import { drawFace } from './overlay.js';
import { View3D } from './view3d.js';

export const VERSION = '0.1.0';

/**
 * Hooks drawn on top of every frame, after the picture and before the overlay — the place
 * where 3D masks will plug in later. Each hook gets (ctx, faces, info):
 *   faces[i] = { id, color, p (pixel landmarks x,y,z × 478), raw (normalised landmarks),
 *                box, R (3×3 rotation, row-major), matrix (MediaPipe 4×4, column-major), pose, blend }
 *   info = { width, height, mirror, live }
 */
export const renderHooks = [];

const $ = (id) => document.getElementById(id);
const STORE = 'faceme-settings';
const DEFAULTS = {
  faces: 4, delegate: 'auto', res: 720, worker: true, smooth: true, scan: true, mirror: true,
  layers: { mesh: true, contours: true, irises: true, points: false, axes: true, labels: true },
};
const PHOTO_MAX_FACES = 30;
const PHOTO_MAX_SIDE = 4096;

const settings = (() => {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || '{}');
    return { ...DEFAULTS, ...s, layers: { ...DEFAULTS.layers, ...(s.layers || {}) } };
  } catch (e) { return structuredClone(DEFAULTS); }
})();
const saveSettings = () => { try { localStorage.setItem(STORE, JSON.stringify(settings)); } catch (e) { /* private mode */ } };

/* ---------- State ---------- */
let mode = null;              // null (start screen) | 'live' | 'photo'
let detector = null, detectorKey = '', detectorStarting = null;
const tracker = new Tracker();
let current = { faces: [], ms: 0 };
let selectedId = null;

// live
let stream = null, facing = 'user', paused = false, inflight = false, liveToken = 0;
let fpsFrames = 0, fpsT0 = 0, fps = 0, detFrames = 0, detFps = 0;
// photo
let photo = null;             // ImageBitmap

const canvas = $('stageCanvas');
const ctx = canvas.getContext('2d');
const video = $('video');
const view3d = new View3D($('view3d'));

/* ---------- Theme, menu, modals, toast ---------- */
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  $('themeLabel').textContent = t === 'dark' ? 'Light mode' : 'Dark mode';
  document.querySelector('meta[name="theme-color"]').content = t === 'dark' ? '#131313' : '#f4f4f2';
}
applyTheme(localStorage.getItem('faceme-theme') || 'dark');
$('themeItem').onclick = () => {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('faceme-theme', t); } catch (e) { /* private mode */ }
  applyTheme(t);
  closeMenu();
};

const menu = $('menu');
function closeMenu() { menu.hidden = true; }
$('menuBtn').onclick = (e) => { e.stopPropagation(); menu.hidden = !menu.hidden; };
document.addEventListener('click', (e) => { if (!menu.hidden && !menu.contains(e.target)) closeMenu(); });

function openModal(id) { closeMenu(); $(id).hidden = false; }
function closeModal(el) { el.hidden = true; }
function openModals() { return [...document.querySelectorAll('.modal-bg')].filter((m) => !m.hidden); }
document.querySelectorAll('.modal-bg').forEach((bg) => {
  bg.addEventListener('click', (e) => { if (e.target === bg || e.target.closest('[data-close]')) closeModal(bg); });
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { const m = openModals(); if (m.length) closeModal(m[m.length - 1]); else closeMenu(); }
});
$('settingsItem').onclick = () => { syncSettingsUI(); openModal('settingsModal'); };
$('helpItem').onclick = () => openModal('helpModal');
$('aboutItem').onclick = () => { $('aboutVersion').textContent = VERSION; $('aboutEngine').textContent = engineText(); openModal('aboutModal'); };

let toastTimer = 0;
function toast(msg, ms = 3200) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}

$('fullscreenBtn').onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen?.();
  else document.documentElement.requestFullscreen?.().catch(() => toast('Fullscreen is not available here.'));
};

/* ---------- Support check ---------- */
const noCamera = !navigator.mediaDevices?.getUserMedia;
(function checkSupport() {
  const msgs = [];
  if (typeof WebAssembly === 'undefined') msgs.push('This browser can\'t run WebAssembly, which the face detection needs. Please use a current Chrome, Edge, Safari or Firefox.');
  if (noCamera) msgs.push(window.isSecureContext ? 'No camera access in this browser — photos still work.' : 'The camera needs a secure (https) connection — photos still work.');
  if (msgs.length) { $('noSupport').textContent = msgs.join(' '); $('noSupport').hidden = false; }
  if (noCamera) $('cameraBtn').disabled = true;
})();

/* ---------- Detector ---------- */
function engineText() {
  if (!detector?.delegate) return 'The face model is loaded when you start the camera or open a photo.';
  return `Running on the ${detector.delegate === 'GPU' ? 'graphics chip (GPU)' : 'processor (CPU, WebAssembly)'} ${detector.where === 'worker' ? 'in its own thread (Web Worker)' : 'on the main thread'}.`;
}

async function ensureDetector() {
  const key = `${settings.delegate}|${settings.worker}`;
  if (detector && detectorKey === key) return detector;
  if (detectorStarting) return detectorStarting;
  detectorStarting = (async () => {
    stageMsg(detector ? 'Restarting the face detection…' : 'Loading the face model…');
    detector?.dispose();
    const d = new Detector();
    try {
      await d.init({ delegate: settings.delegate, numFaces: settings.faces, allowWorker: settings.worker });
    } catch (e) {
      // GPU failed even after the automatic fallback: try the processor before giving up.
      if (settings.delegate !== 'CPU') await d.init({ delegate: 'CPU', numFaces: settings.faces, allowWorker: settings.worker });
      else throw e;
    }
    d.onerror = (e) => {
      console.error(e);
      if (detector !== d) return;
      toast('The face detection stopped — restarting it.');
      detectorKey = '';
      ensureDetector().then(() => { inflight = false; if (mode === 'photo') detectPhoto(); }).catch(() => {});
    };
    detector = d;
    detectorKey = key;
    stageMsg(null);
    return d;
  })();
  try { return await detectorStarting; }
  catch (e) {
    console.error(e);
    stageMsg(null);
    toast(`The face detection could not start: ${e.message || e}`, 6000);
    throw e;
  } finally { detectorStarting = null; }
}

function stageMsg(text) {
  $('stageMsg').hidden = !text;
  if (text) $('stageMsgText').textContent = text;
}

/* ---------- Navigation ---------- */
function showViewer(m) {
  mode = m;
  document.body.classList.add('viewing');
  document.body.classList.toggle('live', m === 'live');
  $('startScreen').hidden = true;
  $('viewer').hidden = false;
  if (!history.state?.viewer) history.pushState({ viewer: true }, '');
}

function showStart() {
  stopCamera();
  mode = null;
  photo?.close?.(); photo = null;
  current = { faces: [], ms: 0 };
  tracker.reset();
  document.body.classList.remove('viewing', 'live');
  $('viewer').hidden = true;
  $('startScreen').hidden = false;
  view3d.set(null);
}

window.addEventListener('popstate', () => {
  const m = openModals();
  if (m.length) { m.forEach(closeModal); if (mode) history.pushState({ viewer: true }, ''); return; }
  if (mode) showStart();
});
function goHome() { if (!mode) return; if (history.state?.viewer) history.back(); else showStart(); }
$('brand').onclick = goHome;
$('brand').onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); goHome(); } };

/* ---------- Camera ---------- */
function isMirrored() { return mode === 'live' && facing === 'user' && settings.mirror; }

async function startCamera() {
  if (noCamera) return;
  showViewer('live');
  paused = false; updatePauseBtn();
  tracker.reset();
  current = { faces: [], ms: 0 };
  renderPanel(true);
  const token = ++liveToken;
  try {
    stageMsg('Starting the camera…');
    stopStream();
    const h = settings.res;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: facing, height: { ideal: h }, width: { ideal: Math.round(h * 16 / 9) }, frameRate: { ideal: 30 } },
    });
    if (token !== liveToken || mode !== 'live') { stopStream(); return; }
    video.srcObject = stream;
    await video.play();
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    $('switchCamBtn').hidden = cams.length < 2;
    await ensureDetector();
    if (token !== liveToken || mode !== 'live') return;
    stageMsg(null);
    fpsT0 = performance.now(); fpsFrames = 0; detFrames = 0;
    nextFrame();
  } catch (e) {
    console.error(e);
    stageMsg(null);
    if (token !== liveToken) return;
    const name = e?.name;
    const msg = name === 'NotAllowedError' ? 'Camera access was denied. Allow it in the browser\'s site settings and try again.'
      : name === 'NotFoundError' || name === 'OverconstrainedError' ? 'No camera was found.'
      : name === 'NotReadableError' ? 'The camera is busy in another app.'
      : `The camera could not start (${e?.message || e}).`;
    toast(msg, 6000);
    goHome();
  }
}

function stopStream() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}
function stopCamera() { liveToken++; stopStream(); inflight = false; }

function nextFrame() {
  if (mode !== 'live' || !stream) return;
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(liveFrame);
  else requestAnimationFrame(liveFrame);
}

function liveFrame() {
  if (mode !== 'live' || !stream || paused) return;
  const w = video.videoWidth, h = video.videoHeight;
  if (w && h) {
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    drawStage();
    fpsFrames++;
    const now = performance.now();
    if (now - fpsT0 >= 1000) {
      fps = fpsFrames * 1000 / (now - fpsT0); detFps = detFrames * 1000 / (now - fpsT0);
      fpsFrames = 0; detFrames = 0; fpsT0 = now;
      updateBadges();
    }
    if (!inflight && detector && !document.hidden && detectorKey) detectLive(w, h);
  }
  nextFrame();
}

async function detectLive(w, h) {
  inflight = true;
  const token = liveToken;
  try {
    // Never more than 1280 px on the long side: the model works on far smaller pictures anyway.
    const s = Math.min(1, 1280 / Math.max(w, h));
    const bmp = await createImageBitmap(video, s < 1 ? { resizeWidth: Math.round(w * s), resizeHeight: Math.round(h * s) } : undefined);
    const ts = performance.now();
    const r = await detector.detect(bmp, { mode: 'video', ts });
    if (token !== liveToken || mode !== 'live') return;
    detFrames++;
    process(r, true, ts);
  } catch (e) {
    if (token === liveToken && !/restarted/.test(e.message)) console.warn('[Face me] detection failed:', e);
  } finally {
    if (token === liveToken) inflight = false;
  }
}

$('cameraBtn').onclick = () => startCamera();
$('switchCamBtn').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; startCamera(); };
$('mirrorBtn').onclick = () => {
  settings.mirror = !settings.mirror; saveSettings();
  tracker.reset();
  toast(settings.mirror ? 'Mirrored' : 'Not mirrored', 1200);
  updateMirrorBtn();
};
function updateMirrorBtn() { $('mirrorBtn').classList.toggle('on', settings.mirror); }
updateMirrorBtn();
$('pauseBtn').onclick = () => {
  paused = !paused;
  updatePauseBtn();
  if (paused) video.pause();
  else { video.play().catch(() => {}); nextFrame(); }
};
function updatePauseBtn() {
  $('pauseIco').innerHTML = paused ? '<path d="M8 5l11 7-11 7z"/>' : '<path d="M9 5v14M15 5v14"/>';
  $('pauseBtn').title = paused ? 'Continue' : 'Pause';
  $('pauseBtn').classList.toggle('on', paused);
}
document.addEventListener('visibilitychange', () => {
  // Browsers stop the camera in the background on phones; pick it up again when back.
  if (!document.hidden && mode === 'live' && !paused && stream && stream.getVideoTracks().every((t) => t.readyState === 'ended')) startCamera();
});

/* ---------- Photo ---------- */
async function loadPhoto(file) {
  if (!file || !/^image\//.test(file.type || 'image/')) { toast('That doesn\'t look like a picture.'); return; }
  stopCamera();
  showViewer('photo');
  tracker.reset();
  current = { faces: [], ms: 0 };
  renderPanel(true);
  let bmp;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch (e) {
    toast(/heic|heif/i.test(file.type + file.name) ? 'HEIC photos can\'t be opened in this browser — try JPG.' : 'This picture could not be opened.', 5000);
    goHome();
    return;
  }
  const long = Math.max(bmp.width, bmp.height);
  if (long > PHOTO_MAX_SIDE) {
    const s = PHOTO_MAX_SIDE / long;
    const big = bmp;
    bmp = await createImageBitmap(big, { resizeWidth: Math.round(big.width * s), resizeHeight: Math.round(big.height * s), resizeQuality: 'high' });
    big.close();
  }
  photo?.close?.();
  photo = bmp;
  canvas.width = bmp.width; canvas.height = bmp.height;
  drawStage();
  await detectPhoto();
}

async function detectPhoto() {
  if (mode !== 'photo' || !photo) return;
  const mine = photo;
  try {
    await ensureDetector();
    stageMsg(settings.scan ? 'Looking for faces (thorough scan)…' : 'Looking for faces…');
    const copy = await createImageBitmap(mine);
    const r = await detector.detect(copy, { mode: 'image', scan: settings.scan, maxFaces: PHOTO_MAX_FACES });
    if (photo !== mine) return;
    tracker.reset();
    process(r, false, performance.now());
  } catch (e) {
    if (!/restarted/.test(e.message || '')) { console.error(e); toast(`Detection failed: ${e.message || e}`, 5000); }
  } finally {
    if (photo === mine) stageMsg(null);
  }
}

const fileInput = $('fileInput');
$('drop').onclick = () => fileInput.click();
$('drop').onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } };
$('photoBtn').onclick = () => fileInput.click();
fileInput.onchange = () => { const f = fileInput.files[0]; fileInput.value = ''; if (f) loadPhoto(f); };

let dragDepth = 0;
document.addEventListener('dragenter', (e) => { if (e.dataTransfer?.types?.includes('Files')) { dragDepth++; document.body.classList.add('drag'); } });
document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove('drag'); } });
document.addEventListener('dragover', (e) => { if (e.dataTransfer?.types?.includes('Files')) e.preventDefault(); });
document.addEventListener('drop', (e) => {
  dragDepth = 0; document.body.classList.remove('drag');
  const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith('image/'));
  if (f) { e.preventDefault(); loadPhoto(f); }
});
document.addEventListener('paste', (e) => {
  if (openModals().length) return;
  const item = [...(e.clipboardData?.items || [])].find((i) => i.kind === 'file' && i.type.startsWith('image/'));
  if (item) { e.preventDefault(); loadPhoto(item.getAsFile()); }
});

/* ---------- Analysis of a result ---------- */
function process(r, live, now) {
  const mirror = live && isMirrored();
  const items = [];
  for (let i = 0; i < r.count; i++) {
    const p = facePoints(r, i, mirror);
    items.push({ i, p, box: bounds(p) });
  }
  // Photos: number the faces from left to right.
  if (!live) items.sort((a, b) => a.box.cx - b.box.cx);
  const tracks = tracker.update(items.map((x) => x.box), now);
  const faces = items.map((it, k) => {
    const t = tracks[k];
    const matrix = r.matrices.subarray(it.i * 16, it.i * 16 + 16);
    const R = rotation(matrix);
    const pose = headPose(R, mirror);
    const blend = r.blend.subarray(it.i * 52, it.i * 52 + 52);
    const expr = expressions(t, blend, r.names, it.p, live);
    const gest = gestures(t, pose, now, live, R);
    const events = gest.filter((g) => g.until), statics = gest.filter((g) => !g.until);
    return {
      id: t.id, color: t.color, track: t, box: it.box, R, matrix, pose, mirror,
      p: smoothPoints(t, it.p, live && settings.smooth),
      raw: r.landmarks.subarray(it.i * N * 3, (it.i + 1) * N * 3),
      blend: t.blend || blend, names: r.names, expr, events, statics,
      chips: [...events, ...expr.slice().sort((a, b) => b.value - a.value), ...statics],
    };
  }).sort((a, b) => a.id - b.id);
  current = { faces, ms: r.ms || 0, width: r.width, height: r.height, live };
  if (!faces.some((f) => f.id === selectedId)) selectedId = faces[0]?.id ?? null;
  if (!live) drawStage();
  renderPanel(!live);
  updateBadges();
}

/* ---------- Drawing ---------- */
function drawStage() {
  const W = canvas.width, H = canvas.height;
  const mirror = isMirrored();
  ctx.save();
  if (mode === 'live') {
    if (mirror) { ctx.translate(W, 0); ctx.scale(-1, 1); }
    ctx.drawImage(video, 0, 0, W, H);
  } else if (photo) {
    ctx.drawImage(photo, 0, 0, W, H);
  } else {
    ctx.fillStyle = '#0d0d0d'; ctx.fillRect(0, 0, W, H);
  }
  ctx.restore();
  const info = { width: W, height: H, mirror, live: mode === 'live' };
  for (const hook of renderHooks) {
    try { hook(ctx, current.faces, info); } catch (e) { console.error('[Face me] render hook:', e); }
  }
  const shown = canvas.getBoundingClientRect().width || W;
  const unit = Math.max(1, W / shown);
  for (const f of current.faces) drawFace(ctx, f, settings.layers, unit, f.id === selectedId && current.faces.length > 1);
}

function updateBadges() {
  const n = current.faces.length;
  $('faceBadge').textContent = n === 0 ? 'No face' : n === 1 ? '1 face' : `${n} faces`;
  const where = detector ? `${detector.delegate || ''}${detector.where === 'main' ? ' · main thread' : ''}` : '';
  if (mode === 'live') $('perfBadge').textContent = detector ? `${Math.round(fps)} fps · ${Math.round(detFps)} det/s · ${Math.round(current.ms)} ms · ${where}` : '';
  else $('perfBadge').textContent = detector && current.ms ? `${Math.round(current.ms)} ms · ${where}` : '';
}

/* ---------- Face cards ---------- */
const cards = new Map();
let panelT = 0;
const words = (s) => s.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase();
const deg = (v) => `${Math.round(Math.abs(v))}°`;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function renderPanel(force) {
  const now = performance.now();
  if (!force && now - panelT < 110) { update3D(); return; }
  panelT = now;
  const list = $('faceList');
  const ids = new Set(current.faces.map((f) => f.id));
  for (const [id, el] of cards) if (!ids.has(id)) { el.remove(); cards.delete(id); }
  current.faces.forEach((f, idx) => {
    let el = cards.get(f.id);
    if (!el) {
      el = document.createElement('div');
      el.className = 'face';
      el.innerHTML = `<div class="face-top"><span class="face-id"></span><span class="face-title"></span><span class="face-pose"></span></div>
        <div class="face-chips"></div>
        <div class="pose-gauges"><div class="gauge">Turn<b data-g="yaw"></b></div><div class="gauge">Up / down<b data-g="pitch"></b></div><div class="gauge">Tilt<b data-g="roll"></b></div></div>
        <div class="bars"></div>
        <details><summary>All 52 values</summary><div class="bars all"></div></details>`;
      el.onclick = (e) => { if (e.target.closest('summary, details')) return; select(f.id); };
      el.querySelector('details').addEventListener('toggle', () => renderPanel(true));
      cards.set(f.id, el);
    }
    if (list.children[idx] !== el) list.insertBefore(el, list.children[idx] || null);
    el.style.setProperty('--c', f.color);
    el.classList.toggle('selected', f.id === selectedId && current.faces.length > 1);
    el.querySelector('.face-id').textContent = f.id;
    el.querySelector('.face-title').textContent = `Face ${f.id}`;
    el.querySelector('.face-pose').textContent = `${Math.round(f.box.w)}×${Math.round(f.box.h)} px`;
    const { yaw, pitch, roll } = f.pose;
    el.querySelector('[data-g="yaw"]').textContent = `${deg(yaw)} ${Math.abs(yaw) < 3 ? '' : yaw > 0 ? '→' : '←'}`;
    el.querySelector('[data-g="pitch"]').textContent = `${deg(pitch)} ${Math.abs(pitch) < 3 ? '' : pitch > 0 ? '↑' : '↓'}`;
    el.querySelector('[data-g="roll"]').textContent = `${deg(roll)} ${Math.abs(roll) < 3 ? '' : roll > 0 ? '↻' : '↺'}`;
    const chips = [
      ...f.events.map((c) => `<span class="fchip event">${c.emoji} ${esc(c.label)}</span>`),
      ...f.expr.map((c) => `<span class="fchip">${c.emoji} ${esc(c.label)}</span>`),
      ...f.statics.map((c) => `<span class="fchip gesture">${c.emoji} ${esc(c.label)}</span>`),
    ];
    el.querySelector('.face-chips').innerHTML = chips.join('') || '<span class="fchip neutral">😐 Neutral</span>';
    const bar = (b) => `<div class="bar"><span>${esc(words(b.name))}</span><div class="bar-track"><div class="bar-fill" style="width:${(b.value * 100).toFixed(0)}%"></div></div><span class="bar-val">${b.value.toFixed(2)}</span></div>`;
    el.querySelector('.bars').innerHTML = topBlend(f.blend, f.names, 5).map(bar).join('');
    const det = el.querySelector('details');
    if (det.open && f.names) {
      det.querySelector('.bars.all').innerHTML = f.names.map((n, i) => ({ name: n, value: f.blend[i] })).filter((b) => b.name !== '_neutral').map(bar).join('');
    }
  });
  const n = current.faces.length;
  $('faceEmpty').hidden = n > 0;
  $('facesSummary').textContent = n ? `${n} found` : '';
  update3D();
}

function update3D() {
  const f = current.faces.find((x) => x.id === selectedId);
  $('view3dWho').textContent = f ? `Face ${f.id}` : '';
  if (f) view3d.set(f.raw, current.width, current.height, f.R, f.color, f.mirror);
  else view3d.set(null);
}

function select(id) {
  selectedId = id;
  renderPanel(true);
  if (mode === 'photo') drawStage();
}

canvas.addEventListener('click', (e) => {
  const r = canvas.getBoundingClientRect();
  const x = (e.clientX - r.left) * canvas.width / r.width, y = (e.clientY - r.top) * canvas.height / r.height;
  const hit = current.faces.filter((f) => x >= f.box.x0 && x <= f.box.x1 && y >= f.box.y0 && y <= f.box.y1)
    .sort((a, b) => a.box.w - b.box.w)[0];
  if (hit) select(hit.id);
});

$('frontalToggle').onchange = (e) => view3d.setFrontal(e.target.checked);

/* ---------- Layers ---------- */
document.querySelectorAll('#layerChips .chip').forEach((b) => {
  const k = b.dataset.layer;
  b.classList.toggle('active', !!settings.layers[k]);
  b.setAttribute('aria-pressed', String(!!settings.layers[k]));
  b.onclick = () => {
    settings.layers[k] = !settings.layers[k];
    b.classList.toggle('active', settings.layers[k]);
    b.setAttribute('aria-pressed', String(settings.layers[k]));
    saveSettings();
    if (mode === 'photo') drawStage();
  };
});

/* ---------- Snapshot ---------- */
$('snapBtn').onclick = () => {
  if (!canvas.width) return;
  if (mode === 'live') drawStage();
  canvas.toBlob((blob) => {
    if (!blob) { toast('The snapshot could not be made.'); return; }
    const d = new Date(), z = (n) => String(n).padStart(2, '0');
    const name = `face-me-${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}.png`;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    toast(`Saved ${name}`);
  }, 'image/png');
};

/* ---------- Settings ---------- */
function segment(id, value, onPick) {
  const seg = $(id);
  seg.querySelectorAll('button').forEach((b) => {
    b.classList.toggle('active', b.dataset.v === String(value));
    b.onclick = () => { onPick(b.dataset.v); syncSettingsUI(); };
  });
}

function syncSettingsUI() {
  segment('setFaces', settings.faces, (v) => { settings.faces = +v; saveSettings(); detector?.setNumFaces(settings.faces); });
  segment('setDelegate', settings.delegate, (v) => { if (settings.delegate !== v) { settings.delegate = v; saveSettings(); restartDetection(); } });
  segment('setRes', settings.res, (v) => { if (settings.res !== +v) { settings.res = +v; saveSettings(); if (mode === 'live') startCamera(); } });
  const sw = (id, key, after) => {
    const el = $(id);
    el.checked = !!settings[key];
    el.onchange = () => { settings[key] = el.checked; saveSettings(); after?.(); };
  };
  sw('setWorker', 'worker', restartDetection);
  sw('setSmooth', 'smooth');
  sw('setScan', 'scan', () => { if (mode === 'photo') detectPhoto(); });
  sw('setMirror', 'mirror', () => { tracker.reset(); updateMirrorBtn(); });
  $('delegateInfo').textContent = engineText();
}

async function restartDetection() {
  if (!detector) return;
  if (mode === 'live') inflight = true;  // hold the loop while the detector restarts
  try {
    await ensureDetector();
    $('delegateInfo').textContent = engineText();
    if (detector.delegate !== settings.delegate && settings.delegate !== 'auto') toast(`${settings.delegate} is not available here — using ${detector.delegate}.`, 4500);
  } catch (e) { /* toast shown */ }
  inflight = false;
  if (mode === 'photo') detectPhoto();
}

/* ---------- Offline ---------- */
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {
  window.addEventListener('load', () => navigator.serviceWorker.register('/sw.js').catch(() => {}));
}

// For debugging and for later add-ons (masks): window.faceMe
window.faceMe = { version: VERSION, renderHooks, get faces() { return current.faces; }, get detector() { return detector; } };
