/* Face me — the app: start screen, camera and photo, render loop, face cards, settings. */
import { Detector } from './detector.js';
import { Tracker, facePoints, bounds, rotation, headPose, expressions, gestures, topBlend, smoothPoints, N } from './analysis.js';
import { drawFace } from './overlay.js';
import { View3D } from './view3d.js';
import { loadCatalog, importMaskFiles, removeOwnMask } from './maskcatalog.js';
import * as People from './people.js';
import { Recognizer } from './recognizer.js';

export const VERSION = '0.4.0';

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
  faces: 4, delegate: 'auto', res: 720, worker: true, smooth: true, scan: true, mirror: true, sync: true, masks: [], recog: false, recogConsent: false,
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
function closeModal(el) {
  el.hidden = true;
  if (el.id === 'learnerModal') learnerClosed();
}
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
  initMasks();
  if (settings.recog) startRecognition();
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
function stopCamera() { liveToken++; stopStream(); inflight = false; syncFrame?.close(); syncFrame = null; }

/* In step: while masks are on, the picture shown is the very frame that was analysed, so masks
   never lag behind a moving face (on slow devices the picture then runs at the detection rate). */
let syncFrame = null;
function inStep() { return mode === 'live' && settings.sync && !!maskRenderer?.enabled; }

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
    // In step the frames are drawn when their result arrives (see detectLive).
    if (!inStep() || !syncFrame) { drawStage(); fpsFrames++; }
    const now = performance.now();
    if (now - fpsT0 >= 1000) {
      fps = fpsFrames * 1000 / (now - fpsT0); detFps = detFrames * 1000 / (now - fpsT0);
      fpsFrames = 0; detFrames = 0; fpsT0 = now;
      updateBadges();
    }
    if (!inflight && !learnerRunning && detector && !document.hidden && detectorKey) detectLive(w, h);
  }
  nextFrame();
}

async function detectLive(w, h) {
  inflight = true;
  const token = liveToken;
  try {
    // Never more than 1280 px on the long side: the model works on far smaller pictures anyway.
    const s = Math.min(1, 1280 / Math.max(w, h));
    const size = s < 1 ? { resizeWidth: Math.round(w * s), resizeHeight: Math.round(h * s) } : undefined;
    // In step: keep the full frame for showing it, and analyse a copy of exactly that frame.
    const full = inStep() ? await createImageBitmap(video) : null;
    const bmp = await createImageBitmap(full || video, size);
    const ts = performance.now();
    // Fingerprints for the recognition, in their own thread: a few times a second (more often while
    // learning a face), from a copy of exactly this frame.
    const every = tracker.tracks.some((t) => t.learning) ? 250 : 600;
    const due = settings.recog && recognizer?.ready && !recognizer.busy && ts - lastEmbed >= every;
    const ebmp = due ? await createImageBitmap(full || video, size) : null;
    if (due) lastEmbed = ts;
    const r = await detector.detect(bmp, { mode: 'video', ts });
    if (token !== liveToken || mode !== 'live') { full?.close(); ebmp?.close(); return; }
    detFrames++;
    if (full && inStep()) {
      syncFrame?.close();
      syncFrame = full;
      process(r, true, ts);
      drawStage();
      fpsFrames++;
    } else {
      full?.close();
      if (syncFrame) { syncFrame.close(); syncFrame = null; }
      process(r, true, ts);
    }
    if (ebmp) embedFaces(ebmp, current.faces, true);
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
    if (settings.recog) embedPhoto();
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
  const all = [...(e.dataTransfer?.files || [])];
  if (!$('learnerModal').hidden) { e.preventDefault(); addLearnerFiles(all); return; }
  if (all.some((x) => /\.(glb|json)$/i.test(x.name))) { e.preventDefault(); addOwnMasks(all); return; }
  const f = all.find((x) => x.type.startsWith('image/'));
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
    const who = settings.recog ? t.who : null;
    return {
      id: t.id, color: t.color, track: t, box: it.box, R, matrix, pose, mirror,
      p: smoothPoints(t, it.p, live && settings.smooth),
      raw: r.landmarks.subarray(it.i * N * 3, (it.i + 1) * N * 3),
      blend: t.blend || blend, names: r.names, expr, events, statics,
      who,
      chips: [...(who ? [{ emoji: '👤', label: who.name }] : []), ...events, ...expr.slice().sort((a, b) => b.value - a.value), ...statics],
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
    ctx.drawImage(inStep() && syncFrame ? syncFrame : video, 0, 0, W, H);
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
        <div class="face-who"></div>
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
    el.querySelector('.face-who').innerHTML = whoHtml(f);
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
function syncLayerChips() {
  document.querySelectorAll('#layerChips .chip').forEach((b) => {
    const on = !!settings.layers[b.dataset.layer];
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
}
syncLayerChips();
document.querySelectorAll('#layerChips .chip').forEach((b) => {
  const k = b.dataset.layer;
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
  sw('setSync', 'sync');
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

/* ---------- Recognising people ---------- */
let lastEmbed = 0;
let recogStarting = null;
let recognizer = null;     // SFace in its own worker, made when recognition is switched on

/** Fingerprints for the given faces of a frame (bitmap = that frame), computed in the recognition
    thread; the names follow when they arrive. The aligned face pictures come along for photos and
    while a face is being learned (they are kept with the views that are learned). */
async function embedFaces(bitmap, faces, live) {
  if (!faces.length || !recognizer?.ready || recognizer.busy) { bitmap.close(); return; }
  const lm = new Float32Array(faces.length * N * 3);
  faces.forEach((f, k) => lm.set(f.raw, k * N * 3));
  const tracks = faces.map((f) => f.track);
  const W = bitmap.width, H = bitmap.height;
  const pictures = !live || tracks.some((t) => t.learning);
  try {
    const { data: e, pictures: pics } = await recognizer.embed(bitmap, lm, faces.length, W, H, pictures);
    const now = performance.now();
    tracks.forEach((t, k) => recognise(t, e.slice(k * 128, k * 128 + 128), live, now, pics?.[k] || null));
    if (!live) reidentify(); else renderPanel(false);
  } catch (err) { console.warn('[Face me] recognition failed:', err); }
}

async function embedPhoto() {
  if (mode !== 'photo' || !photo || !recognizer?.ready || !current.faces.length) return;
  embedFaces(await createImageBitmap(photo), current.faces, false);
}
let teachFor = null;   // track being named in the teach dialog

/** Compares a fresh fingerprint with the known people and updates the track's name. */
function recognise(t, e, live, now, picture = null) {
  t.embedding = e;
  t.picture = picture;
  // Learning: collect views of this face (camera) until enough or the time is up.
  if (t.learning) {
    t.learning.samples.push(e);
    t.learning.pictures.push(picture);
    if (t.learning.samples.length >= 8 || now > t.learning.until) finishLearning(t);
  }
  const list = People.scores(e);
  const ema = t.idScores || (t.idScores = new Map());
  for (const { person, score } of list) {
    const old = ema.get(person.id);
    ema.set(person.id, live && old != null ? old * 0.5 + score * 0.5 : score);
  }
  let best = null;
  for (const { person } of list) {
    const sc = ema.get(person.id);
    if (!best || sc > best.score) best = { id: person.id, name: person.name, score: sc };
  }
  t.who = best && best.score >= People.THRESHOLD ? best : null;
  t.checked = true;
}

/** Recomputes the names of the faces shown (after teaching, renaming or deleting). */
function reidentify() {
  for (const f of current.faces) {
    const t = f.track;
    t.idScores = null;
    if (t.embedding) recognise(t, t.embedding, false, performance.now(), t.picture);
    else t.who = null;
    f.who = settings.recog ? t.who : null;
    f.chips = [...(f.who ? [{ emoji: '👤', label: f.who.name }] : []), ...f.chips.filter((c) => c.emoji !== '👤')];
  }
  if (mode === 'photo') drawStage();
  renderPanel(true);
}

function whoHtml(f) {
  if (!settings.recog) return '<button type="button" class="who-btn" data-act="who" data-id="' + f.id + '">Who is this?</button>';
  const t = f.track;
  if (t.learning) return `<span class="who-learning">Learning ${esc(t.learning.name)}… turn your head a little</span>`;
  let s = '';
  if (f.who) s = `<span>👤 <span class="who-name">${esc(f.who.name)}</span></span><span class="who-score">similarity ${f.who.score.toFixed(2)}</span>`;
  else if (t.checked) s = '<span class="who-unknown">Unknown</span>';
  else s = '<span class="who-unknown">…</span>';
  return s + `<button type="button" class="who-btn" data-act="who" data-id="${f.id}">${f.who ? 'Not right? / add view' : 'Who is this?'}</button>`;
}

async function startRecognition() {
  if (recognizer?.ready) return;
  recogStarting ||= (async () => {
    toast('Loading face recognition…', 2500);
    try {
      recognizer ||= new Recognizer();
      await Promise.all([recognizer.init(settings.worker), People.loadPeople()]);
      renderPanel(true);
      if (mode === 'photo') embedPhoto();
    } catch (e) {
      console.error(e);
      toast(`Face recognition could not start: ${e.message || e}`, 6000);
      settings.recog = false; saveSettings(); syncRecogUI();
    }
  })();
  try { await recogStarting; } finally { recogStarting = null; }
}

/** Switches recognition on (after the notice, the first time) or off. then: what to do once it
    is on (also after the notice was accepted). */
let afterConsent = null;
function setRecognition(on, then = null) {
  afterConsent = then;
  if (on && !settings.recogConsent) {
    $('recogHost').textContent = location.host || 'this site';
    openModal('recogConsentModal');
    syncRecogUI();
    return;
  }
  settings.recog = on;
  saveSettings();
  syncRecogUI();
  if (on) startRecognition();
  else reidentify();
  if (on) { const f = afterConsent; afterConsent = null; f?.(); }
}
$('recogConsentOk').onclick = () => {
  settings.recogConsent = true;
  closeModal($('recogConsentModal'));
  setRecognition(true, afterConsent);
};

function syncRecogUI() {
  $('recogToggle').checked = settings.recog;
  $('peopleRecog').checked = settings.recog;
}
$('recogToggle').onchange = (e) => setRecognition(e.target.checked);
$('peopleRecog').onchange = (e) => setRecognition(e.target.checked);
syncRecogUI();

// "Who is this?" on a face card
$('faceList').addEventListener('click', (e) => {
  const b = e.target.closest('[data-act="who"]');
  if (!b) return;
  e.stopPropagation();
  if (!settings.recog) { setRecognition(true); return; }
  const f = current.faces.find((x) => x.id === +b.dataset.id);
  if (!f) return;
  if (!recognizer?.ready) { toast('Face recognition is still loading…'); return; }
  teachFor = f.track;
  $('teachSub').textContent = mode === 'live'
    ? `Face ${f.id}: the app takes a few views over three seconds — turn your head a little.`
    : `Face ${f.id} in this photo.`;
  $('teachName').value = f.who?.name || '';
  $('peopleNames').innerHTML = People.listPeople().map((p) => `<option value="${esc(p.name)}">`).join('');
  openModal('teachModal');
  setTimeout(() => $('teachName').focus(), 50);
});

async function teachNow() {
  const name = $('teachName').value.trim();
  if (!name) { $('teachName').focus(); return; }
  const t = teachFor;
  closeModal($('teachModal'));
  if (!t) return;
  if (mode === 'live') {
    t.learning = { name, samples: [], pictures: [], until: performance.now() + 3200 };
    // Save what was collected even if the face leaves the picture or the camera is closed.
    setTimeout(() => { if (t.learning) finishLearning(t); }, 3700);
    renderPanel(true);
    return;
  }
  if (!t.embedding) { toast('No fingerprint for this face yet — try again in a moment.'); return; }
  try {
    const { added } = await People.teach(name, [t.embedding], [t.picture]);
    toast(added ? `${name} learned from this photo` : `${name} already knows this view`);
    reidentify();
  } catch (e) { toast(e.message || String(e), 5000); }
}
$('teachOk').onclick = teachNow;
$('teachName').onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); teachNow(); } };

async function finishLearning(t) {
  const { name, samples, pictures } = t.learning;
  t.learning = null;
  if (!samples.length) {
    toast(`No view of the face was caught — ${name} was not saved. Look into the camera and try again.`, 5000);
    renderPanel(true);
    return;
  }
  try {
    const { added, person } = await People.teach(name, samples, pictures);
    toast(`${person.name}: ${added} new view${added === 1 ? '' : 's'} learned (${person.samples.length} in all)`);
    reidentify();
  } catch (e) { toast(e.message || String(e), 5000); }
}

// People dialog
async function renderPeople() {
  try { await People.loadPeople(); } catch (e) {
    console.error(e);
    toast(`The saved people could not be read: ${e.message || e}`, 6000);
  }
  const list = People.listPeople();
  $('peopleEmpty').hidden = list.length > 0;
  $('peopleClear').hidden = list.length === 0;
  $('peopleExport').disabled = list.length === 0;
  $('peopleExportOpts').hidden = list.length === 0;
  updateExportSize();
  $('peopleList').innerHTML = list.map((p) => {
    const pic = People.avatar(p);
    return `<div class="person" data-id="${p.id}">
      ${pic ? `<span class="person-pic" style="background-image:url('${pic}')"></span>` : '<span class="person-pic none">👤</span>'}
      <span class="person-name">${esc(p.name)}</span>
      <span class="person-meta">${p.samples.length} view${p.samples.length === 1 ? '' : 's'}</span>
      <button class="icon small" data-act="rename" title="Rename" aria-label="Rename ${esc(p.name)}"><svg viewBox="0 0 24 24"><path d="M4 20h4L19 9l-4-4L4 16z"/></svg></button>
      <button class="icon small" data-act="forget" title="Delete" aria-label="Delete ${esc(p.name)}"><svg viewBox="0 0 24 24"><path d="M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12"/></svg></button>
    </div>`;
  }).join('');
}

const sizeText = (b) => b < 1024 ? `${b} bytes` : b < 1048576 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${(b / 1048576).toFixed(1)} MB`;

/** Shows how big the export will be, with or without the face pictures. */
function updateExportSize() {
  if (!People.listPeople().length) return;
  const z = People.exportSizes();
  const on = $('peopleExportPics').checked;
  $('peopleExportPicsInfo').textContent = !z.withPic
    ? 'No face pictures yet — they are kept for views learned from now on.'
    : z.withPic === z.views
      ? `${z.views === 1 ? 'A picture for the one view' : `A picture for each of the ${z.views} views`} (224 × 224 px).`
      : `Pictures for ${z.withPic} of ${z.views} views (224 × 224 px) — views learned before this version have none.`;
  $('peopleExportSize').textContent = on
    ? `Export: about ${sizeText(z.pictures)} with pictures (${sizeText(z.plain)} without).`
    : `Export: about ${sizeText(z.plain)} (${sizeText(z.pictures)} with pictures).`;
}
$('peopleExportPics').onchange = updateExportSize;
$('peopleItem').onclick = async () => { syncRecogUI(); await renderPeople(); openModal('peopleModal'); };
$('peopleList').addEventListener('click', async (e) => {
  const b = e.target.closest('[data-act]');
  if (!b) return;
  const id = b.closest('.person').dataset.id;
  const p = People.listPeople().find((x) => x.id === id);
  if (!p) return;
  if (b.dataset.act === 'rename') {
    const name = prompt('New name', p.name);
    if (name && name.trim()) await People.renamePerson(id, name);
  } else if (!confirm(`Delete ${p.name} and all fingerprints?`)) return;
  else await People.forgetPerson(id);
  await renderPeople();
  reidentify();
});
$('peopleExport').onclick = () => {
  const pictures = $('peopleExportPics').checked;
  const text = People.exportText({ pictures });
  const people = People.listPeople().length;
  const { views, withPic } = People.exportSizes();
  const blob = new Blob([text], { type: 'application/json' });
  const d = new Date(), z = (n) => String(n).padStart(2, '0');
  const name = `face-me-people-${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}.json`;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  toast(`Saved ${name}: ${people} ${people === 1 ? 'person' : 'people'}, ${views} views${pictures ? `, ${withPic} pictures` : ''}, ${sizeText(blob.size)}`);
};
$('peopleImport').onclick = () => $('peopleFile').click();
$('peopleFile').onchange = async (e) => {
  const f = e.target.files[0]; e.target.value = '';
  if (!f) return;
  try {
    const r = await People.importData(JSON.parse(await f.text()));
    toast(`Imported ${r.people} ${r.people === 1 ? 'person' : 'people'} (${r.views} new views)`);
    await renderPeople();
    reidentify();
  } catch (err) { toast(err instanceof SyntaxError ? 'This file is not valid JSON.' : (err.message || String(err)), 6000); }
};
$('peopleClear').onclick = async () => {
  if (!confirm('Delete everybody and all fingerprints from this browser?')) return;
  await People.forgetAll();
  await renderPeople();
  reidentify();
};

/* ---------- Face learner: a person from several photos ---------- */
const LN_MAX_FILES = 60;
const LN_DOUBT = 0.3;          // a single face below this similarity to the person is shown for a check
let lnFiles = [];
let lnUrls = [];
let lnAnswer = null;           // resolves the open "Who is …?" question
let lnStop = false;
let learnerRunning = false;

const dotp = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };
const lnStep = (id) => ['lnStart', 'lnRun', 'lnDone'].forEach((x) => { $(x).hidden = x !== id; });

function openLearner(name = '') {
  // The learner needs the recognition (and its notice, the first time).
  if (!settings.recog) { setRecognition(true, () => openLearner(name)); return; }
  if (learnerRunning) { openModal('learnerModal'); return; }
  lnReset(name);
  openModal('learnerModal');
  startRecognition();
  setTimeout(() => (name ? $('lnDrop') : $('lnName')).focus(), 50);
}

function lnReset(name = '') {
  lnUrls.forEach((u) => URL.revokeObjectURL(u));
  lnFiles = []; lnUrls = [];
  $('lnName').value = name;
  $('peopleNames').innerHTML = People.listPeople().map((p) => `<option value="${esc(p.name)}">`).join('');
  $('lnThumbs').innerHTML = '';
  lnUpdate();
  lnStep('lnStart');
}

function lnUpdate() {
  $('lnCount').textContent = lnFiles.length
    ? `${lnFiles.length} photo${lnFiles.length === 1 ? '' : 's'} chosen — add more or tap Learn`
    : '5–20 photos with different light and angles work best';
  $('lnGo').disabled = !lnFiles.length || !$('lnName').value.trim();
}

function addLearnerFiles(files) {
  const imgs = [...files].filter((f) => /^image\//.test(f.type) || /\.(jpe?g|png|webp|avif|gif|bmp)$/i.test(f.name));
  if (!imgs.length) { toast('Please choose photos.'); return; }
  let added = 0;
  for (const f of imgs) {
    if (lnFiles.length >= LN_MAX_FILES) { toast(`At most ${LN_MAX_FILES} photos at once.`); break; }
    if (lnFiles.some((x) => x.name === f.name && x.size === f.size)) continue;
    lnFiles.push(f);
    const u = URL.createObjectURL(f); lnUrls.push(u);
    $('lnThumbs').insertAdjacentHTML('beforeend', `<img src="${u}" alt="">`);
    added++;
  }
  lnUpdate();
  if (!$('lnName').value.trim()) $('lnName').focus();
}

$('learnerItem').onclick = () => { closeMenu(); openLearner(); };
$('peopleLearner').onclick = () => { closeModal($('peopleModal')); openLearner(); };
$('lnDrop').onclick = () => $('lnFiles').click();
$('lnDrop').onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('lnFiles').click(); } };
$('lnFiles').onchange = (e) => { addLearnerFiles(e.target.files); e.target.value = ''; };
$('lnName').oninput = lnUpdate;
$('lnName').onkeydown = (e) => { if (e.key === 'Enter' && !$('lnGo').disabled) { e.preventDefault(); runLearner(); } };
$('lnGo').onclick = () => runLearner();
$('lnMore').onclick = () => lnReset($('lnName').value.trim());
$('lnSkip').onclick = () => lnAnswer?.(null);
$('lnStop').onclick = () => lnAnswer?.('stop');

/** The dialog was closed: a running learner stops (what was confirmed so far is kept). */
function learnerClosed() {
  if (!learnerRunning) return;
  lnStop = true;
  lnAnswer?.('stop');
}

/** A photo as a bitmap, upright and at most 2048 px on the long side. */
async function lnBitmap(file) {
  let bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const long = Math.max(bmp.width, bmp.height);
  if (long > 2048) {
    const s = 2048 / long, big = bmp;
    bmp = await createImageBitmap(big, { resizeWidth: Math.round(big.width * s), resizeHeight: Math.round(big.height * s), resizeQuality: 'high' });
    big.close();
  }
  return bmp;
}

async function runLearner() {
  const name = $('lnName').value.trim();
  if (!name || !lnFiles.length || learnerRunning) return;
  const files = lnFiles.slice();
  learnerRunning = true; lnStop = false;
  lnStep('lnRun'); $('lnAsk').hidden = true;
  $('lnBar').style.width = '0';
  const got = { emb: [], pics: [] };
  const stats = { none: 0, skipped: 0, bad: 0, asked: 0 };
  let saved = null, error = null;
  try {
    $('lnStatus').textContent = 'Loading the face models…';
    await ensureDetector();
    await startRecognition();
    if (!recognizer?.ready) throw new Error('The face recognition could not start.');
    // What the person looks like so far: earlier views, then every face confirmed here.
    const known = People.listPeople().find((p) => p.name.toLowerCase() === name.toLowerCase());
    const refs = known ? known.samples.slice() : [];
    for (let n = 0; n < files.length && !lnStop; n++) {
      $('lnBar').style.width = `${(n / files.length) * 100}%`;
      $('lnStatus').textContent = `Photo ${n + 1} of ${files.length}: looking for faces…`;
      $('lnAsk').hidden = true;
      let bmp;
      try { bmp = await lnBitmap(files[n]); } catch (e) { stats.bad++; continue; }
      try {
        const r = await detector.detect(await createImageBitmap(bmp), { mode: 'image', scan: settings.scan, maxFaces: PHOTO_MAX_FACES });
        if (lnStop) break;
        if (!r.count) { stats.none++; continue; }
        // Faces from left to right, each with its fingerprint and picture.
        const faces = [...Array(r.count).keys()].map((i) => ({ i, box: bounds(facePoints(r, i, false)) })).sort((a, b) => a.box.cx - b.box.cx);
        const lm = new Float32Array(faces.length * N * 3);
        faces.forEach((f, k) => lm.set(r.landmarks.subarray(f.i * N * 3, (f.i + 1) * N * 3), k * N * 3));
        $('lnStatus').textContent = `Photo ${n + 1} of ${files.length}: reading ${faces.length === 1 ? 'the face' : `${faces.length} faces`}…`;
        const { data, pictures } = await recognizer.embed(await createImageBitmap(bmp), lm, faces.length, bmp.width, bmp.height, true);
        faces.forEach((f, k) => {
          f.e = data.slice(k * 128, (k + 1) * 128);
          f.pic = pictures?.[k] || null;
          f.score = refs.length ? Math.max(...refs.map((s) => dotp(s, f.e))) : null;
        });
        let pick;
        if (faces.length === 1 && (faces[0].score == null || faces[0].score >= LN_DOUBT)) pick = faces[0];
        else { stats.asked++; pick = await lnAsk(name, bmp, faces, n, files.length); }
        if (pick === 'stop') { lnStop = true; break; }
        if (!pick) { stats.skipped++; continue; }
        got.emb.push(pick.e); got.pics.push(pick.pic); refs.push(pick.e);
      } finally { bmp.close(); }
    }
    if (got.emb.length) saved = await People.teach(name, got.emb, got.pics);
  } catch (e) {
    console.error(e); error = e.message || String(e);
  } finally {
    learnerRunning = false; lnAnswer = null;
  }
  $('lnBar').style.width = '100%';
  const used = got.emb.length;
  const notes = [];
  if (stats.none) notes.push(`${stats.none} without a face`);
  if (stats.skipped) notes.push(`${stats.skipped} skipped`);
  if (stats.bad) notes.push(`${stats.bad} could not be opened`);
  const result = error ? `Stopped: ${error}` + (saved ? ` — ${saved.added} views of ${saved.person.name} were saved before.` : '')
    : saved
      ? `${saved.person.name}: ${saved.added} new view${saved.added === 1 ? '' : 's'} learned from ${used} photo${used === 1 ? '' : 's'} (${saved.person.samples.length} in all)` +
        (saved.added < used ? ` — ${used - saved.added === 1 ? 'one was' : `${used - saved.added} were`} nearly the same as a view already known` : '') + '.'
      : `Nothing learned — no face of ${name} was found or chosen.`;
  $('lnResult').textContent = result + (notes.length ? ` Photos: ${notes.join(', ')}.` : '');
  $('lnLearned').innerHTML = got.pics.filter(Boolean).map((p) => `<span class="ln-pic" style="background-image:url('${p}')"></span>`).join('');
  if ($('learnerModal').hidden) toast(result, 5000);
  else lnStep('lnDone');
  if (saved) { reidentify(); if (!$('peopleModal').hidden) renderPeople(); }
}

/** Shows the photo with its faces numbered and waits for the answer: a face, null (skip) or 'stop'. */
function lnAsk(name, bmp, faces, n, total) {
  const single = faces.length === 1;
  const likely = faces.reduce((b, f) => (f.score != null && f.score >= LN_DOUBT && (!b || f.score > b.score) ? f : b), null);
  $('lnQuestion').textContent = single ? `Is this ${name}?` : `Who is ${name}?`;
  $('lnStatus').textContent = `Photo ${n + 1} of ${total}`;
  $('lnHint').textContent = single
    ? `This face looks different from the other photos of ${name} (similarity ${faces[0].score.toFixed(2)}). Tap it if it is ${name}.`
    : `${faces.length} faces in this photo — tap ${name}${likely ? ` (the marked one looks most like ${name})` : ''}.`;
  $('lnSkip').textContent = single ? `No, not ${name}` : 'Not in this photo';
  // The photo with numbered boxes.
  const cv = $('lnCanvas'), s = Math.min(1, 1100 / Math.max(bmp.width, bmp.height));
  cv.width = Math.round(bmp.width * s); cv.height = Math.round(bmp.height * s);
  const c = cv.getContext('2d');
  c.drawImage(bmp, 0, 0, cv.width, cv.height);
  const lw = Math.max(2, cv.width / 300);
  faces.forEach((f, k) => {
    const b = f.box, pad = b.w * 0.12;
    const x = (b.x0 - pad) * s, y = (b.y0 - pad) * s, w = (b.w + 2 * pad) * s, h = (b.h + 2 * pad) * s;
    const col = f === likely ? '#4f8cff' : '#ffffff';
    c.lineWidth = f === likely ? lw * 1.8 : lw; c.strokeStyle = col;
    c.strokeRect(x, y, w, h);
    // Number on the top left corner of the box (inside the picture).
    const r = Math.max(10, Math.min(22, w * 0.16));
    const cx = Math.max(r, x), cy = Math.max(r, y);
    c.beginPath(); c.arc(cx, cy, r, 0, Math.PI * 2); c.fillStyle = col; c.fill();
    c.fillStyle = f === likely ? '#fff' : '#111'; c.font = `bold ${Math.round(r * 1.1)}px system-ui, sans-serif`;
    c.textAlign = 'center'; c.textBaseline = 'middle';
    c.fillText(String(k + 1), cx, cy);
  });
  // A button per face, with its picture.
  $('lnFaces').innerHTML = faces.map((f, k) => `<button type="button" class="ln-face${f === likely ? ' likely' : ''}" data-k="${k}">
      <span class="ln-pic"${f.pic ? ` style="background-image:url('${f.pic}')"` : ''}></span>
      <span>${single ? `Yes, ${esc(name)}` : `Face ${k + 1}`}</span>${f.score != null ? `<small>${f === likely ? 'likely · ' : ''}${f.score.toFixed(2)}</small>` : ''}
    </button>`).join('');
  $('lnAsk').hidden = false;
  return new Promise((resolve) => {
    lnAnswer = (v) => { lnAnswer = null; cv.onclick = null; resolve(v); };
    $('lnFaces').querySelectorAll('.ln-face').forEach((b) => { b.onclick = () => lnAnswer?.(faces[+b.dataset.k]); });
    cv.onclick = (e) => {
      const rc = cv.getBoundingClientRect();
      const px = (e.clientX - rc.left) * (cv.width / rc.width) / s, py = (e.clientY - rc.top) * (cv.height / rc.height) / s;
      // The face under the finger (with a margin), else the nearest one.
      let best = null, bd = Infinity;
      for (const f of faces) {
        const b = f.box, m = b.w * 0.25;
        const inside = px > b.x0 - m && px < b.x1 + m && py > b.y0 - m && py < b.y1 + m;
        const d = Math.hypot(px - b.cx, py - b.cy) / (inside ? 10 : 1);
        if (d < bd) { bd = d; best = f; }
      }
      if (best && bd < best.box.w * 1.5) lnAnswer?.(best);
    };
  });
}

/* ---------- Masks ---------- */
let catalog = null, catalogLoading = null;
let maskRenderer = null, maskRendererLoading = null;

function maskHook(c, faces, info) {
  if (!maskRenderer?.enabled || !faces.length) return;
  const out = maskRenderer.render(faces, info.width, info.height, info.mirror);
  c.save();
  if (info.mirror) { c.translate(info.width, 0); c.scale(-1, 1); }
  c.drawImage(out, 0, 0, info.width, info.height);
  c.restore();
}
renderHooks.push(maskHook);

async function initMasks() {
  if (!catalog && !catalogLoading) {
    catalogLoading = loadCatalog().then((list) => { catalog = list; }).catch((e) => { console.error(e); catalog = []; });
    await catalogLoading;
    catalogLoading = null;
    // Forget masks that don't exist (any more).
    settings.masks = settings.masks.filter((id) => catalog.some((d) => d.id === id));
    renderMaskStrip();
    if (settings.masks.length) applyMasks();
  }
}

function renderMaskStrip() {
  const strip = $('maskStrip');
  strip.innerHTML = '';
  const tile = (icon, name, kind, active, onclick, extra) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'mask-tile' + (active ? ' active' : '');
    b.setAttribute('aria-pressed', String(active));
    if (kind) { const k = document.createElement('span'); k.className = 'mt-kind'; k.textContent = kind; b.append(k); }
    let ic;
    if (icon instanceof URL || /^(blob:|https?:|\/)/.test(icon)) { ic = document.createElement('img'); ic.src = String(icon); ic.alt = ''; }
    else { ic = document.createElement('span'); ic.textContent = icon; }
    ic.classList.add('mt-icon');
    const nm = document.createElement('span'); nm.className = 'mt-name'; nm.textContent = name;
    b.append(ic, nm);
    b.title = name;
    b.onclick = onclick;
    extra?.(b);
    strip.append(b);
    return b;
  };
  tile('⊘', 'None', '', settings.masks.length === 0, () => setMasks([]));
  for (const d of catalog || []) {
    const on = settings.masks.includes(d.id);
    tile(d.thumb || d.icon, d.name, d.face ? 'face' : 'head', on, () => toggleMask(d), (b) => {
      if (!d.own) return;
      const del = document.createElement('span');
      del.className = 'mt-del'; del.textContent = '✕'; del.title = `Remove ${d.name}`; del.setAttribute('role', 'button');
      del.onclick = async (e) => {
        e.stopPropagation();
        if (!confirm(`Remove your mask "${d.name}" from this browser?`)) return;
        await removeOwnMask(d.id);
        catalog = catalog.filter((x) => x !== d);
        setMasks(settings.masks.filter((id) => id !== d.id));
      };
      b.append(del);
    });
  }
  tile('＋', 'Own', '', false, () => $('maskFileInput').click());
  const n = settings.masks.length;
  $('maskSummary').textContent = n ? (catalog || []).filter((d) => settings.masks.includes(d.id)).map((d) => d.name).join(' + ') : '';
}

function toggleMask(d) {
  let ids = settings.masks.slice();
  if (ids.includes(d.id)) ids = ids.filter((x) => x !== d.id);
  else {
    // Only one face mask at a time; head objects add up.
    if (d.face) ids = ids.filter((x) => !catalog.find((c) => c.id === x)?.face);
    ids.push(d.id);
  }
  setMasks(ids);
}

function setMasks(ids) {
  const wasOff = settings.masks.length === 0;
  settings.masks = ids;
  saveSettings();
  renderMaskStrip();
  // The first mask: the feature lines would cover it, so they go (the chips bring them back).
  if (wasOff && ids.length && ['mesh', 'contours', 'points', 'irises'].some((k) => settings.layers[k])) {
    for (const k of ['mesh', 'contours', 'points', 'irises', 'axes']) settings.layers[k] = false;
    saveSettings(); syncLayerChips();
    toast('Feature lines are hidden while masks are on — the chips bring them back.', 3500);
  }
  applyMasks();
}

async function applyMasks() {
  const defs = settings.masks.map((id) => catalog?.find((d) => d.id === id)).filter(Boolean);
  if (!defs.length && !maskRenderer) { if (mode === 'photo') drawStage(); return; }
  try {
    if (!maskRenderer) {
      maskRendererLoading ||= import('./masks.js').then(({ MaskRenderer }) => {
        maskRenderer = new MaskRenderer();
        maskRenderer.onchange = () => { if (mode === 'photo') drawStage(); };
      });
      $('maskStrip').classList.add('loading');
      await maskRendererLoading;
      $('maskStrip').classList.remove('loading');
    }
    const errors = await maskRenderer.setMasks(defs);
    if (errors?.length) toast(`Mask not loaded — ${errors.join('; ')}`, 6000);
  } catch (e) {
    console.error(e);
    toast(`Masks could not start: ${e.message || e}`, 6000);
  }
  if (mode === 'photo') drawStage();
}

async function addOwnMasks(files) {
  try {
    const ids = await importMaskFiles(files);
    catalog = await loadCatalog();
    const added = catalog.filter((d) => ids.includes(d.id));
    toast(added.length === 1 ? `Added "${added[0].name}"` : `Added ${added.length} masks`);
    // Put the first new one on right away.
    if (added[0]) toggleMask(added[0]); else renderMaskStrip();
  } catch (e) {
    toast(e.message || String(e), 6000);
  }
}
$('maskFileInput').onchange = (e) => { const f = [...e.target.files]; e.target.value = ''; if (f.length) addOwnMasks(f); };

/* ---------- Offline ---------- */
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {
  window.addEventListener('load', () => navigator.serviceWorker.register('/sw.js').catch(() => {}));
  // A new version took over while this page runs: the page still holds old code, while files
  // loaded from now on are new. Reload at once on the start screen, otherwise offer it.
  const hadController = !!navigator.serviceWorker.controller;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (!hadController) return;            // first install, nothing old here
    if (!mode) { location.reload(); return; }
    $('updateBar').hidden = false;
  });
  $('updateReload').onclick = () => location.reload();
  $('updateLater').onclick = () => { $('updateBar').hidden = true; };
}

// For debugging and for later add-ons (masks): window.faceMe
window.faceMe = { version: VERSION, renderHooks, get faces() { return current.faces; }, get detector() { return detector; } };
