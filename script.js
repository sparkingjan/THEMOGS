// ============================================================
// THEMOGS — Face Analysis & Looksmaxxing Engine
// MediaPipe Face Landmarker Tasks AI Integration (478 3D Landmarks)
// Lenis smooth scroll · Intersection Observer reveals
// ============================================================

// ---- Lenis smooth scroll ----
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const lenis = !reducedMotion && typeof Lenis !== 'undefined' ? new Lenis({
  duration: 1.2,
  easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
  smoothWheel: true,
}) : null;

function raf(time) {
  if (lenis) lenis.raf(time);
  requestAnimationFrame(raf);
}
if (lenis) requestAnimationFrame(raf);

// ---- Scroll reveal (Intersection Observer) ----
const revealObserver = typeof IntersectionObserver === 'undefined' ? { observe: el => el.classList.add('visible') } : new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('visible');
    }
  });
}, { threshold: 0.05, rootMargin: '0px 0px 50px 0px' });

document.addEventListener('DOMContentLoaded', () => {
  document.documentElement.classList.add('js-reveal');
  document.querySelectorAll('.reveal').forEach(el => {
    const rect = el.getBoundingClientRect();
    if (rect.top < window.innerHeight + 100) {
      el.classList.add('visible');
    }
    revealObserver.observe(el);
  });
});

// ---- Local MediaPipe 478-point detector ----
let detectorWorker = null;
let detectorRequest = null;
let detectorSequence = 0;

function stopDetector(message = 'Analysis cancelled.') {
  if (detectorRequest) {
    clearTimeout(detectorRequest.timer);
    detectorRequest.reject(new Error(message));
    detectorRequest = null;
  }
  detectorWorker?.terminate();
  detectorWorker = null;
}

function ensureDetectorWorker() {
  if (detectorWorker) return detectorWorker;
  if (typeof Worker === 'undefined' || typeof createImageBitmap === 'undefined') {
    throw new Error('This browser does not support local face analysis. Try a current Chrome, Edge, Firefox, or Safari browser.');
  }
  const worker = new Worker('face-worker.js');
  worker.onmessage = ({ data }) => {
    const pending = detectorRequest;
    if (!pending || data.id !== pending.id) return;
    if (data.stage) {
      showStatus(data.stage === 'loading' ? 'Loading MediaPipe Face Landmarker… First use can take a moment.' : 'Detecting 478 facial landmarks…');
      return;
    }
    clearTimeout(pending.timer);
    detectorRequest = null;
    if (data.error) {
      console.warn('Face detector:', data.detail);
      worker.terminate();
      detectorWorker = null;
      pending.reject(new Error(data.error));
    } else pending.resolve(data.faces);
  };
  worker.onerror = event => {
    event.preventDefault();
    stopDetector('The face-analysis worker could not start. Reload the page or try an updated browser.');
  };
  detectorWorker = worker;
  return worker;
}

async function detectFace(image) {
  if (typeof createImageBitmap === 'undefined' || typeof Worker === 'undefined') {
    throw new Error('This browser does not support local face analysis. Try a current Chrome, Edge, Firefox, or Safari browser.');
  }
  const token = generation;
  const bitmap = await createImageBitmap(image);
  if (token !== generation) { bitmap.close(); throw new Error('Analysis cancelled.'); }
  let worker;
  try { worker = ensureDetectorWorker(); }
  catch (error) { bitmap.close(); throw error; }
  const width = bitmap.width, height = bitmap.height;
  const faces = await new Promise((resolve, reject) => {
    const id = ++detectorSequence;
    const timer = setTimeout(() => stopDetector('Face analysis took too long. Please retry or use a smaller photo.'), 45000);
    detectorRequest = { id, resolve, reject, timer };
    try { worker.postMessage({ id, image: bitmap }, [bitmap]); }
    catch (error) { bitmap.close(); stopDetector('The photo could not be sent to the local detector. Please retry.'); }
  });
  return interpretFaceLandmarks(faces, width, height);
}

function interpretFaceLandmarks(faces, width, height) {
  if (!Array.isArray(faces) || faces.length === 0) throw new Error('No face detected. Use one unobstructed, front-facing face with even lighting. Crop closer so your face fills most of the photo.');
  if (faces.length !== 1) throw new Error('More than one face detected. Crop the photo to include only your face.');
  const mesh = faces[0];
  if (mesh.length !== 478 || !mesh.every(p => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z))) {
    throw new Error('The model returned incomplete landmarks. Please retake the photo.');
  }
  const detection = mapMediaPipeTo68(mesh, width, height);
  detection.mesh = mesh;
  detection.model = 'MediaPipe Face Landmarker · 478 landmarks';
  return detection;
}

function validDetection(detection) {
  const points = detection?.landmarks?.positions;
  return points?.length === 68 && points.every(p => Number.isFinite(p.x) && Number.isFinite(p.y)) && dist(points[0], points[16]) > 1;
}

// ---- State ----
let currentImage = null;
let cameraStream = null;
let analysisResults = null;
let activeDetection = null;
let sideImage = null;
let sideProfileRatings = null;
let generation = 0;
let cameraGeneration = 0;
let analyzing = false;

// ---- Upload handling ----

const uploadZone = document.getElementById('upload-zone');
const fileInput = document.getElementById('file-input');
const previewContainer = document.getElementById('preview-container');
const previewImg = document.getElementById('preview-img');
const cameraContainer = document.getElementById('camera-container');
const emptyState = document.getElementById('empty-state');
const sideProfileCard = document.getElementById('side-profile-card');
const sideFileInput = document.getElementById('side-file-input');
const sidePreviewImg = document.getElementById('side-preview-img');

// Global trigger helper for file picker
function triggerFileInput(e) {
  if (e) {
    e.stopPropagation();
    e.preventDefault();
  }
  const input = document.getElementById('file-input');
  if (input) {
    input.value = '';
    input.click();
  }
}

// Drag & drop
uploadZone?.addEventListener('dragover', (e) => {
  e.preventDefault();
  uploadZone.classList.add('drag-over');
});
uploadZone?.addEventListener('dragleave', () => {
  uploadZone.classList.remove('drag-over');
});
uploadZone?.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

// Direct uploadZone click trigger fallback
uploadZone?.addEventListener('click', (e) => {
  if (e.target.closest('button') || e.target.closest('.upload-btn') || e.target.id === 'file-input') return;
  triggerFileInput(e);
});

// File input change listener
fileInput?.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

function showStatus(message, error = false) {
  const status = document.getElementById('analysis-status');
  if (!status) return;
  status.textContent = message;
  status.classList.toggle('is-error', error);
}
async function readPhoto(file) {
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) throw new Error('Choose a JPG, PNG, or WebP image.');
  if (file.size > 15 * 1024 * 1024) throw new Error('This photo is too large. Choose a file under 15 MB.');
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    if (Math.min(img.naturalWidth, img.naturalHeight) < 128) throw new Error('Choose a larger photo, at least 128 pixels on each side.');
    const scale = Math.min(1, 1600 / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.92);
  } catch (error) {
    if (error.name === 'EncodingError') throw new Error('This image could not be opened. Try another JPG, PNG, or WebP.');
    throw error;
  } finally { URL.revokeObjectURL(url); }
}
async function handleFile(file) {
  resetUpload();
  const token = generation;
  showStatus('Opening your photo…');
  try {
    const source = await readPhoto(file);
    if (token !== generation) return;
    previewImg.src = source;
    await previewImg.decode();
    if (token !== generation) return;
    uploadZone.style.display = 'none';
    previewContainer.classList.add('active');
    emptyState.style.display = 'none';
    currentImage = previewImg;
    sideProfileCard.classList.add('active');
    showStatus('Photo ready. Add an optional side view or analyze the front view.');
  } catch (error) { if (token === generation) showStatus(error.message, true); }
}

function triggerSideFileInput(e) {
  if (e) { e.stopPropagation(); e.preventDefault(); }
  sideFileInput.value = '';
  sideFileInput.click();
}

sideFileInput?.addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file || !currentImage) return;
  const token = ++generation;
  sideImage = null;
  try {
    const source = await readPhoto(file);
    if (token !== generation) return;
    sidePreviewImg.src = source;
    await sidePreviewImg.decode();
    if (token !== generation) return;
    sideImage = sidePreviewImg;
    sideProfileCard.classList.add('has-image');
    analyzePhoto();
  } catch (error) { if (token === generation) showStatus(error.message, true); }
});


function skipSideProfile(e) {
  if (e) { e.stopPropagation(); e.preventDefault(); }
  sideImage = null;
  sideProfileRatings = null;
  sideProfileCard.classList.remove('has-image');
  analyzePhoto(true);
}

// Camera
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) { showStatus('Webcam requires HTTPS or localhost. You can upload a photo instead.', true); return; }
  stopCamera();
  const token = ++cameraGeneration;
  showStatus('Waiting for camera permission…');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }
    });
    if (token !== cameraGeneration) { stream.getTracks().forEach(t => t.stop()); return; }
    cameraStream = stream;
    const video = document.getElementById('camera-video');
    video.srcObject = stream;
    await video.play();
    if (token !== cameraGeneration) return;
    showStatus('Center your face and wait for a clear preview before taking a photo.');
    uploadZone.style.display = 'none';
    cameraContainer.classList.add('active');
    emptyState.style.display = 'none';
  } catch (e) {
    if (token === cameraGeneration) { stopCamera(); showStatus('Camera unavailable. Check camera permissions or upload a photo.', true); }
  }
}

function capturePhoto() {
  const video = document.getElementById('camera-video');
  if (video.readyState < 2 || !video.videoWidth) { showStatus('The camera is not ready yet. Wait for the live preview.', true); return; }
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  stopCamera();
  const token = generation;
  canvas.toBlob(blob => { if (blob && token === generation) handleFile(new File([blob], 'camera.jpg', { type: 'image/jpeg' })); }, 'image/jpeg', 0.92);
}

function stopCamera() {
  cameraGeneration++;
  const video = document.getElementById('camera-video');
  if (video) video.srcObject = null;
  if (cameraStream) {
    cameraStream.getTracks().forEach(t => t.stop());
    cameraStream = null;
  }
  cameraContainer.classList.remove('active');
  if (!previewContainer.classList.contains('active')) {
    uploadZone.style.display = '';
    emptyState.style.display = '';
  }
}

function resetUpload() {
  generation++;
  stopDetector();
  analyzing = false;
  stopCamera();
  analysisResults = null;
  activeDetection = null;
  document.getElementById('loading-overlay').classList.remove('active');
  document.getElementById('analysis').removeAttribute('aria-busy');
  showStatus('Choose a clear, front-facing photo to begin.');
  previewContainer.classList.remove('active');
  uploadZone.style.display = '';
  emptyState.style.display = '';
  document.getElementById('results-container').classList.remove('active');
  currentImage = null;
  sideImage = null;
  sideProfileRatings = null;
  sideProfileCard.classList.remove('active', 'has-image');
  sidePreviewImg.removeAttribute('src');
  resetPreviewZoom();
  fileInput.value = '';
  sideFileInput.value = '';
  previewImg.removeAttribute('src');
  const canvas = document.getElementById('analysis-canvas');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

// ---- Analysis Execution ----

async function analyzePhoto(allowWithoutSideProfile = false) {
  if (analyzing || !currentImage || (!sideImage && !allowWithoutSideProfile)) return;
  const token = generation;
  const image = currentImage;
  const profileImage = sideImage;
  const loading = document.getElementById('loading-overlay');
  analyzing = true;
  loading.classList.add('active');
  document.getElementById('analysis').setAttribute('aria-busy', 'true');
  document.getElementById('results-container').classList.remove('active');
  showStatus('Loading landmark models and analyzing your photo…');
  try {
    const detection = await detectFace(image);
    if (token !== generation) return;
    if (!validDetection(detection)) throw new Error('No clear face detected, or the model could not load. Use one front-facing face in good light and check your connection.');
    const scores = calculateScores(detection);
    scores.detection = detection;
    // A frontal landmark model cannot validate true side-profile projection.
    // Keep this optional photo as a reference; never fabricate profile ratings.
    scores.sideProfile = null;
    scores.sideProfileProvided = !!profileImage;
    analysisResults = scores;
    drawLandmarks(detection);
    zoomPreviewToFace(detection);
    renderResults(scores);
    showStatus('Analysis complete with MediaPipe: 478 landmarks detected. Scores describe photo geometry, not objective attractiveness.');
  } catch (error) { if (token === generation) showStatus(error.message || 'Analysis failed. Please try another photo.', true); }
  finally {
    if (token === generation) {
      analyzing = false;
      loading.classList.remove('active');
      document.getElementById('analysis').removeAttribute('aria-busy');
    }
  }
}
window.addEventListener('pagehide', () => { stopDetector(); if (cameraStream) cameraStream.getTracks().forEach(t => t.stop()); });


// ---- Map MediaPipe 468 3D Landmarks to 68 Structural Points ----

function mapMediaPipeTo68(mp, imgW, imgH) {
  // Convert 0..1 normalized MediaPipe coordinates into natural pixel space
  const p = mp.map(pt => ({ x: pt.x * imgW, y: pt.y * imgH }));

  // Anatomical index mapping from 468 MediaPipe Mesh to 68 Standard Landmark Points
  const jawIdx = [234, 93, 132, 58, 172, 136, 150, 149, 152, 378, 379, 365, 397, 288, 361, 323, 454];
  const leftBrowIdx = [70, 63, 105, 66, 107];
  const rightBrowIdx = [336, 296, 334, 293, 300];
  const noseBridgeIdx = [168, 6, 197, 195];
  const noseBaseIdx = [98, 97, 2, 326, 327];
  const leftEyeIdx = [33, 160, 158, 133, 153, 144];
  const rightEyeIdx = [362, 385, 387, 263, 373, 380];
  const mouthOuterIdx = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91];
  const mouthInnerIdx = [78, 81, 13, 311, 308, 402, 14, 178];

  const positions = new Array(68);

  jawIdx.forEach((idx, i) => positions[i] = p[idx] || { x: 0, y: 0 });
  leftBrowIdx.forEach((idx, i) => positions[17 + i] = p[idx] || { x: 0, y: 0 });
  rightBrowIdx.forEach((idx, i) => positions[22 + i] = p[idx] || { x: 0, y: 0 });
  noseBridgeIdx.forEach((idx, i) => positions[27 + i] = p[idx] || { x: 0, y: 0 });
  noseBaseIdx.forEach((idx, i) => positions[31 + i] = p[idx] || { x: 0, y: 0 });
  leftEyeIdx.forEach((idx, i) => positions[36 + i] = p[idx] || { x: 0, y: 0 });
  rightEyeIdx.forEach((idx, i) => positions[42 + i] = p[idx] || { x: 0, y: 0 });
  mouthOuterIdx.forEach((idx, i) => positions[48 + i] = p[idx] || { x: 0, y: 0 });
  mouthInnerIdx.forEach((idx, i) => positions[60 + i] = p[idx] || { x: 0, y: 0 });

  return {
    landmarks: {
      positions,
      getJawOutline: () => positions.slice(0, 17),
      getLeftEyeBrow: () => positions.slice(17, 22),
      getRightEyeBrow: () => positions.slice(22, 27),
      getNose: () => positions.slice(27, 36),
      getLeftEye: () => positions.slice(36, 42),
      getRightEye: () => positions.slice(42, 48),
      getMouth: () => positions.slice(48, 68),
    }
  };
}

// Draw only landmarks returned by a face detector.

function drawLandmarks(detection, highlightKey = null) {
  activeDetection = detection;
  const canvas = document.getElementById('analysis-canvas');
  const img = document.getElementById('preview-img');

  const naturalW = img.naturalWidth || img.width || 600;
  const naturalH = img.naturalHeight || img.height || 600;

  // Set internal canvas resolution to match image natural resolution
  canvas.width = naturalW;
  canvas.height = naturalH;

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, naturalW, naturalH);

  const points = detection.landmarks.positions;

  const scaledLandmarks = {
    positions: points,
    getJawOutline: () => points.slice(0, 17),
    getLeftEyeBrow: () => points.slice(17, 22),
    getRightEyeBrow: () => points.slice(22, 27),
    getNose: () => points.slice(27, 36),
    getLeftEye: () => points.slice(36, 42),
    getRightEye: () => points.slice(42, 48),
    getMouth: () => points.slice(48, 68),
  };

  // Line width scaled dynamically based on natural resolution
  const strokeW = Math.max(1.8, naturalW / 350);
  ctx.strokeStyle = 'rgba(243,243,239,0.85)';
  ctx.lineWidth = strokeW;

  drawPath(ctx, scaledLandmarks.getJawOutline());
  drawPath(ctx, scaledLandmarks.getNose());
  drawPath(ctx, scaledLandmarks.getLeftEye(), true);
  drawPath(ctx, scaledLandmarks.getRightEye(), true);
  drawPath(ctx, scaledLandmarks.getMouth(), true);
  drawPath(ctx, scaledLandmarks.getLeftEyeBrow());
  drawPath(ctx, scaledLandmarks.getRightEyeBrow());

  // Draw landmark dots
  ctx.fillStyle = '#ffffff';
  const dotRadius = Math.max(2.5, naturalW / 250);
  points.forEach(pt => {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, dotRadius, 0, Math.PI * 2);
    ctx.fill();
  });

  // Draw center symmetry line
  ctx.strokeStyle = 'rgba(243,243,239,0.4)';
  ctx.lineWidth = Math.max(1.2, naturalW / 500);
  ctx.setLineDash([8, 6]);
  const centerX = (points[0].x + points[16].x) / 2;
  ctx.beginPath();
  ctx.moveTo(centerX, Math.min(...points.map(p => p.y)) - naturalH * 0.05);
  ctx.lineTo(centerX, Math.max(...points.map(p => p.y)) + naturalH * 0.05);
  ctx.stroke();
  ctx.setLineDash([]);

  if (highlightKey) drawHighlight(ctx, points, highlightKey, naturalW, naturalH);
}

function zoomPreviewToFace(detection) {
  const img = document.getElementById('preview-img');
  const canvas = document.getElementById('analysis-canvas');
  if (!img || !canvas || !detection?.landmarks?.positions?.length) return;
  const points = detection.landmarks.positions;
  const naturalW = img.naturalWidth || img.width || 600;
  const naturalH = img.naturalHeight || img.height || 600;
  const faceIds = [...Array.from({ length: 17 }, (_, i) => i), ...Array.from({ length: 10 }, (_, i) => i + 17), 8];
  const xs = faceIds.map(id => points[id].x);
  const ys = faceIds.map(id => points[id].y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const faceWidth = (maxX - minX) / naturalW;
  const faceHeight = (maxY - minY) / naturalH;
  if (!faceWidth || !faceHeight) return;
  const scale = Math.min(1.9, Math.max(1, Math.min(.82 / faceWidth, .82 / faceHeight)));
  const centerX = ((minX + maxX) / 2) / naturalW;
  const centerY = ((minY + maxY) / 2) / naturalH;
  const transform = `translate(${(0.5 - centerX) * 100}%, ${(0.5 - centerY) * 100}%) scale(${scale})`;
  img.style.transform = transform;
  canvas.style.transform = transform;
}

function resetPreviewZoom() {
  const img = document.getElementById('preview-img');
  const canvas = document.getElementById('analysis-canvas');
  if (img) img.style.transform = '';
  if (canvas) canvas.style.transform = '';
}

function drawHighlight(ctx, points, key, naturalW, naturalH) {
  const groups = {
    facialFrame: [0, 16, 1, 15], facialThirds: [19, 27, 33, 8],
    eyeSpacing: [36, 39, 42, 45], browEyeGap: [19, 24, 36, 45],
    eyeOpenness: [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47],
    jawWidth: [4, 12], jawline: Array.from({ length: 17 }, (_, i) => i),
    noseLength: [27, 33], noseWidth: [31, 35],
    mouthWidth: [48, 54], mouthOpening: [60, 61, 62, 63, 64, 65, 66, 67],
    chinHeight: [57, 8], philtrum: [33, 51],
    canthalTilt: [36, 39, 42, 45],
  };
  const ids = groups[key] || groups.facialFrame;
  ctx.save();
  ctx.strokeStyle = '#7ce3d4';
  ctx.fillStyle = 'rgba(124,227,212,.95)';
  ctx.lineWidth = Math.max(3, naturalW / 180);
  ctx.setLineDash([]);
  if (key === 'facialThirds') {
    [19, 27, 33, 8].forEach(id => {
      ctx.beginPath(); ctx.moveTo(points[0].x, points[id].y); ctx.lineTo(points[16].x, points[id].y); ctx.stroke();
    });
  } else if (key === 'jawline') {
    drawPath(ctx, ids.map(id => points[id]));
  } else if (key === 'eyeOpenness' || key === 'mouthOpening') {
    const loops = key === 'eyeOpenness' ? [points.slice(36, 42), points.slice(42, 48)] : [points.slice(60, 68)];
    loops.forEach(loop => drawPath(ctx, loop, true));
  } else {
    for (let i = 0; i < ids.length - 1; i += 2) {
      const a = points[ids[i]], b = points[ids[Math.min(i + 1, ids.length - 1)]];
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
  }
  ids.forEach(id => { const p = points[id]; ctx.beginPath(); ctx.arc(p.x, p.y, Math.max(4, naturalW / 160), 0, Math.PI * 2); ctx.fill(); });
  ctx.restore();
}

function setMetricHighlight(key) {
  if (activeDetection) {
    drawLandmarks(activeDetection, key);
    renderHoverCard(key);
  }
}

function clearMetricHighlight() {
  if (activeDetection) drawLandmarks(activeDetection);
}

const HOVER_EXPLANATIONS = {
  facialFrame: ['Face width : height', '1 = widest face points · 2 = face height frame'],
  facialThirds: ['Visible vertical segments', '1 = brow to bridge · 2 = bridge to nose base · 3 = nose base to chin'],
  eyeSpacing: ['Eye separation', '1 and 2 = eye centers · line = distance between them'],
  jawWidth: ['Jaw width', '1 and 2 = widest lower-jaw landmarks'],
  jawline: ['Jaw : cheek width', '1 = jaw outline · compares jaw width with cheek width'],
  browEyeGap: ['Brow-to-eye gap', '1 = brow landmarks · 2 = eye landmarks'],
  eyeOpenness: ['Eye openness', '1 and 2 = visible eye openings'],
  noseLength: ['Nose length', '1 = bridge · 2 = nose tip'],
  noseWidth: ['Nose width', '1 and 2 = nose base width'],
  mouthWidth: ['Mouth width', '1 and 2 = mouth corners'],
  mouthOpening: ['Mouth opening', '1 = inner lip contour'],
  chinHeight: ['Chin height', '1 = lower lip · 2 = chin'],
};

function renderHoverCard(key) {
  const card = document.getElementById('profile-hover-card');
  const img = document.getElementById('hover-card-img');
  const canvas = document.getElementById('hover-card-canvas');
  const title = document.getElementById('hover-card-title');
  const copy = document.getElementById('hover-card-copy');
  const legend = document.getElementById('hover-card-legend');
  if (!card || !img || !canvas || !activeDetection) return;

  const preview = document.getElementById('preview-img');
  img.src = preview.src;
  const naturalW = preview.naturalWidth || preview.width || 600;
  const naturalH = preview.naturalHeight || preview.height || 600;
  canvas.width = naturalW;
  canvas.height = naturalH;
  canvas.style.aspectRatio = `${naturalW} / ${naturalH}`;
  const stage = canvas.parentElement;
  stage.style.aspectRatio = `${naturalW} / ${naturalH}`;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, naturalW, naturalH);
  drawHighlight(ctx, activeDetection.landmarks.positions, key, naturalW, naturalH);
  drawNumberedCallouts(ctx, activeDetection.landmarks.positions, key, naturalW, naturalH);

  const explanation = HOVER_EXPLANATIONS[key] || ['Selected measurement', 'Teal lines show the landmarks used for this check.'];
  title.textContent = explanation[0];
  copy.textContent = 'The AI landmark points used for this rating are highlighted on your photo.';
  legend.textContent = explanation[1];
  card.classList.add('active');
}

function drawNumberedCallouts(ctx, points, key, naturalW, naturalH) {
  const anchors = {
    facialFrame: [0, 8], facialThirds: [19, 27, 33], eyeSpacing: [37, 44],
    jawWidth: [4, 12], jawline: [4, 12], browEyeGap: [20, 37], eyeOpenness: [36, 42],
    noseLength: [27, 33], noseWidth: [31, 35], mouthWidth: [48, 54],
    mouthOpening: [61], chinHeight: [57, 8],
  }[key] || [27];
  ctx.save();
  ctx.font = `bold ${Math.max(12, naturalW / 35)}px Arial`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  anchors.forEach((id, index) => {
    const point = points[id];
    if (!point) return;
    const offset = index % 2 ? naturalW / 24 : -naturalW / 24;
    const x = Math.max(14, Math.min(naturalW - 14, point.x + offset));
    const y = Math.max(14, Math.min(naturalH - 14, point.y - naturalH / 30));
    ctx.strokeStyle = '#7ce3d4';
    ctx.lineWidth = Math.max(1, naturalW / 500);
    ctx.beginPath(); ctx.moveTo(point.x, point.y); ctx.lineTo(x, y); ctx.stroke();
    ctx.fillStyle = '#7ce3d4';
    ctx.beginPath(); ctx.arc(x, y, Math.max(9, naturalW / 45), 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#10201e';
    ctx.fillText(String(index + 1), x, y + 1);
  });
  ctx.restore();
}

function drawPath(ctx, points, closed = false) {
  if (!points || points.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(points[i].x, points[i].y);
  }
  if (closed) ctx.closePath();
  ctx.stroke();
}

// ---- Scoring Algorithms ----

function dist(a, b) {
  return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
}

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function rotatePoint(point, center, angle) {
  const dx = point.x - center.x;
  const dy = point.y - center.y;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return { x: center.x + dx * cos - dy * sin, y: center.y + dx * sin + dy * cos };
}

function calculateScores(detection) {
  const raw = detection.landmarks.positions;
  const angle = Math.atan2(midpoint(raw[42], raw[45]).y - midpoint(raw[36], raw[39]).y, midpoint(raw[42], raw[45]).x - midpoint(raw[36], raw[39]).x);
  const lm = raw.map(p => rotatePoint(p, midpoint(raw[27], raw[8]), -angle));

  const scores = {};

  // 1. Visible vertical segments
  const topFace = lm[27].y - lm[19].y;   // brow ridge to nose bridge top
  const midFace = lm[33].y - lm[27].y;   // nose bridge to nose tip
  const lowFace = lm[8].y - lm[33].y;    // nose tip to chin
  const totalFace = lm[8].y - lm[19].y || 1;
  const idealThird = totalFace / 3;
  const thirdDeviation = (
    Math.abs(topFace - idealThird) +
    Math.abs(midFace - idealThird) +
    Math.abs(lowFace - idealThird)
  ) / totalFace;
  scores.facialThirds = Math.max(3.5, Math.min(9.8, 9.5 - thirdDeviation * 14));

  // 2. Eye spacing
  const leftEyeCenter = midpoint(lm[36], lm[39]);
  const rightEyeCenter = midpoint(lm[42], lm[45]);
  const eyeDistance = dist(leftEyeCenter, rightEyeCenter);
  const faceWidth = dist(lm[0], lm[16]) || 1;
  const eyeRatio = eyeDistance / faceWidth;
  const eyeDeviation = Math.abs(eyeRatio - 0.45) / 0.45;
  scores.eyeSpacing = Math.max(4.0, Math.min(9.8, 9.5 - eyeDeviation * 20));

  // 3. Nose width ratio
  const noseWidth = dist(lm[31], lm[35]);
  const noseWidthRatio = noseWidth / (eyeDistance || 1);
  const noseDeviation = Math.abs(noseWidthRatio - 0.70) / 0.70;
  scores.noseRatio = Math.max(3.8, Math.min(9.7, 9.4 - noseDeviation * 18));

  // 4. Lip ratio
  const upperLipHeight = dist(lm[51], lm[62]);
  const lowerLipHeight = dist(lm[66], lm[57]);
  const lipRatio = upperLipHeight / (lowerLipHeight || 1);
  const lipDeviation = Math.abs(lipRatio - 0.5) / 0.5;
  scores.lipRatio = Math.max(4.2, Math.min(9.6, 9.2 - lipDeviation * 12));

  // 5. Jawline definition
  const jawWidth = dist(lm[4], lm[12]);
  const cheekWidth = dist(lm[1], lm[15]) || 1;
  const jawRatio = jawWidth / cheekWidth;
  const jawDeviation = Math.abs(jawRatio - 0.80) / 0.80;
  scores.jawline = Math.max(4.0, Math.min(9.9, 9.6 - jawDeviation * 16));

  // 6. Canthal tilt
  const leftTilt = (lm[39].y - lm[36].y) / (dist(lm[36], lm[39]) || 1);
  const rightTilt = (lm[42].y - lm[45].y) / (dist(lm[42], lm[45]) || 1);
  const avgTilt = (leftTilt + rightTilt) / 2;
  scores.canthalTilt = Math.max(4.0, Math.min(9.8, 7.2 + avgTilt * 30));

  // 7. Facial symmetry. Normalize camera roll first; comparing raw y-values
  // makes a level face look asymmetric whenever the phone is held at an angle.
  const leftEye = midpoint(lm[36], lm[39]);
  const rightEye = midpoint(lm[42], lm[45]);
  const roll = Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x);
  const faceCenter = midpoint(lm[27], lm[8]);
  const normalized = lm.map(point => rotatePoint(point, faceCenter, -roll));
  const centerX = (normalized[0].x + normalized[16].x) / 2;
  let totalAsymmetry = 0;
  let pairsCount = 0;

  const pairs = [
    [0, 16], [1, 15], [2, 14], [3, 13], [4, 12], [5, 11], [6, 10], [7, 9],
    [17, 26], [18, 25], [19, 24], [20, 23], [21, 22],
    [36, 45], [37, 44], [38, 43], [39, 42], [40, 47], [41, 46],
    [31, 35], [32, 34],
    [48, 54], [49, 53], [50, 52], [59, 55], [58, 56],
    [60, 64], [61, 63], [67, 65]
  ];

  pairs.forEach(([l, r]) => {
    const leftDist = Math.abs(normalized[l].x - centerX);
    const rightDist = Math.abs(normalized[r].x - centerX);
    const leftY = normalized[l].y;
    const rightY = normalized[r].y;
    const avgDist = (leftDist + rightDist) / 2 || 1;
    const xAsym = Math.abs(leftDist - rightDist) / avgDist;
    const yAsym = Math.abs(leftY - rightY) / faceWidth;
    totalAsymmetry += (xAsym * 0.65) + (yAsym * 0.35);
    pairsCount++;
  });

  const avgAsymmetry = totalAsymmetry / pairsCount;
  const symmetryPercent = Math.max(0, Math.min(100, (1 - avgAsymmetry) * 100));
  scores.symmetry = Math.round(symmetryPercent * 10) / 10;

  // 8. Philtrum ratio
  const philtrumLength = dist(lm[33], lm[51]);
  const philtrumRatio = philtrumLength / (lowFace || 1);
  const philtrumDeviation = Math.abs(philtrumRatio - 0.32) / 0.32;
  scores.philtrum = Math.max(4.0, Math.min(9.7, 9.3 - philtrumDeviation * 15));

  // 9. Bigonial width
  const bigonialRatio = jawWidth / faceWidth;
  const bigonialDeviation = Math.abs(bigonialRatio - 0.75) / 0.75;
  scores.bigonialWidth = Math.max(4.0, Math.min(9.8, 9.4 - bigonialDeviation * 16));

  // Compute PSL rating (weighted average)
  const psl = (
    scores.facialThirds * 0.15 +
    scores.eyeSpacing * 0.10 +
    scores.noseRatio * 0.10 +
    scores.lipRatio * 0.08 +
    scores.jawline * 0.15 +
    scores.canthalTilt * 0.12 +
    scores.philtrum * 0.08 +
    scores.bigonialWidth * 0.10 +
    (scores.symmetry / 10) * 0.12
  );

  scores.psl = Math.round(psl * 10) / 10;

  // Average score
  const metricScores = [
    scores.facialThirds, scores.eyeSpacing, scores.noseRatio,
    scores.lipRatio, scores.jawline, scores.canthalTilt,
    scores.philtrum, scores.bigonialWidth
  ];
  scores.average = Math.round((metricScores.reduce((a, b) => a + b, 0) / metricScores.length) * 10) / 10;

  return scores;
}

// Raw measurements make the result auditable instead of reducing the face to
// one opaque score. These are ratios, so they remain useful across photo sizes.
function calculateFaceProfile(detection, scores) {
  const raw = detection.landmarks.positions;
  const angle = Math.atan2(midpoint(raw[42], raw[45]).y - midpoint(raw[36], raw[39]).y, midpoint(raw[42], raw[45]).x - midpoint(raw[36], raw[39]).x);
  const lm = raw.map(p => rotatePoint(p, midpoint(raw[27], raw[8]), -angle));
  const faceWidth = dist(lm[0], lm[16]) || 1;
  const faceHeight = Math.abs(lm[8].y - lm[19].y) || 1;
  const eyeDistance = dist(midpoint(lm[36], lm[39]), midpoint(lm[42], lm[45]));
  const jawWidth = dist(lm[4], lm[12]);
  const cheekWidth = dist(lm[1], lm[15]) || 1;
  const browEyeGap = (Math.abs(lm[19].y - lm[37].y) + Math.abs(lm[24].y - lm[44].y)) / 2;
  const leftEyeOpen = dist(lm[37], lm[41]) / (dist(lm[36], lm[39]) || 1);
  const rightEyeOpen = dist(lm[43], lm[47]) / (dist(lm[42], lm[45]) || 1);
  const noseLength = dist(lm[27], lm[33]);
  const noseWidth = dist(lm[31], lm[35]);
  const mouthWidth = dist(lm[48], lm[54]);
  const mouthOpen = dist(lm[62], lm[66]) / (mouthWidth || 1);
  const chinHeight = Math.abs(lm[8].y - lm[57].y);
  const top = Math.max(0, lm[27].y - lm[19].y);
  const middle = Math.max(0, lm[33].y - lm[27].y);
  const lower = Math.max(0, lm[8].y - lm[33].y);
  const totalThirds = top + middle + lower || 1;
  const shapeRatio = faceWidth / faceHeight;
  let shape = 'oval';
  if (shapeRatio >= .92 && jawWidth / faceWidth >= .72) shape = 'square';
  else if (shapeRatio >= .92) shape = 'round';
  else if (shapeRatio <= .72) shape = 'oblong';
  else if (jawWidth / faceWidth < .66) shape = 'heart / tapering';

  // This is a stability heuristic, not a claim that blur can be reconstructed.
  const geometryStable = [faceWidth, faceHeight, eyeDistance, jawWidth, noseWidth].every(Number.isFinite) && faceWidth > 0;
  const stability = geometryStable ? 'Landmarks detected' : 'Retake recommended';

  return {
    shape,
    stability,
    faceRatio: shapeRatio,
    thirds: [top / totalThirds * 100, middle / totalThirds * 100, lower / totalThirds * 100],
    eyeDistanceRatio: eyeDistance / faceWidth,
    jawRatio: jawWidth / faceWidth,
    cheekJawRatio: jawWidth / cheekWidth,
    browEyeGapRatio: browEyeGap / faceHeight,
    eyeOpenness: (leftEyeOpen + rightEyeOpen) / 2,
    noseLengthRatio: noseLength / faceHeight,
    noseWidthRatio: noseWidth / faceWidth,
    mouthWidthRatio: mouthWidth / faceWidth,
    mouthOpenRatio: mouthOpen,
    chinRatio: chinHeight / faceHeight,
    symmetry: scores.symmetry,
    facialThirds: scores.facialThirds,
    eyeSpacing: scores.eyeSpacing,
    canthalTilt: scores.canthalTilt,
    jawline: scores.jawline,
    noseRatio: scores.noseRatio,
    lipRatio: scores.lipRatio,
    philtrum: scores.philtrum,
    bigonialWidth: scores.bigonialWidth,
  };
}

function renderFaceProfile(profile) {
  const summary = document.getElementById('profile-summary');
  const grid = document.getElementById('profile-grid');
  const note = document.getElementById('measurement-note');
  if (!summary || !grid || !note) return;

  summary.innerHTML = `
    <span class="profile-pill">EST. FACE SHAPE <strong>${profile.shape}</strong></span>
    <span class="profile-pill">MEASUREMENT STATUS <strong>${profile.stability}</strong></span>
    <span class="profile-pill">SYMMETRY <strong>${profile.symmetry.toFixed(1)}%</strong></span>`;

  const items = [
    ['Face width : height', profile.faceRatio.toFixed(2) + '×', 'overall frame ratio'],
    ['Brow / bridge / lower segments', profile.thirds.map(v => v.toFixed(1) + '%').join(' / '), 'visible segments; hairline not measured'],
    ['Eye separation', (profile.eyeDistanceRatio * 100).toFixed(1) + '%', 'of total face width'],
    ['Jaw width', (profile.jawRatio * 100).toFixed(1) + '%', 'of total face width'],
    ['Jaw : cheek width', profile.cheekJawRatio.toFixed(2) + '×', 'lower-face taper'],
    ['Brow-to-eye gap', (profile.browEyeGapRatio * 100).toFixed(1) + '%', 'of face height'],
    ['Eye openness', profile.eyeOpenness.toFixed(2) + '×', 'lid opening / eye width'],
    ['Nose length', (profile.noseLengthRatio * 100).toFixed(1) + '%', 'of face height'],
    ['Nose width', (profile.noseWidthRatio * 100).toFixed(1) + '%', 'of face width'],
    ['Mouth width', (profile.mouthWidthRatio * 100).toFixed(1) + '%', 'of face width'],
    ['Mouth opening', profile.mouthOpenRatio.toFixed(2) + '×', 'opening / mouth width'],
    ['Chin height', (profile.chinRatio * 100).toFixed(1) + '%', 'from lower lip to chin'],
  ];
  grid.innerHTML = items.map(([label, value, detail]) => `
    <div class="profile-item"><div class="profile-item-label">${label}</div><div class="profile-item-value">${value}</div><div class="profile-item-detail">${detail}</div></div>
  `).join('');
  note.textContent = 'Important: these measurements describe the image, not your identity, health, personality, or attractiveness. Blur, perspective, expression, lighting, facial hair, and camera distance can shift landmark positions. Use a sharp, neutral, front-facing photo for the most stable comparison; missing detail is not safely predictable.';
}

function enhanceProfileHover(profile) {
  const grid = document.getElementById('profile-grid');
  if (!grid) return;
  const checks = [
    ['facialFrame', (profile.jawline + profile.bigonialWidth) / 2],
    ['facialThirds', profile.facialThirds], ['eyeSpacing', profile.eyeSpacing],
    ['jawWidth', profile.bigonialWidth], ['jawline', profile.jawline],
    ['browEyeGap', profile.canthalTilt], ['eyeOpenness', profile.canthalTilt],
    ['noseLength', profile.noseRatio], ['noseWidth', profile.noseRatio],
    ['mouthWidth', profile.lipRatio], ['mouthOpening', profile.lipRatio],
    ['chinHeight', profile.philtrum],
  ];
  grid.querySelectorAll('.profile-item').forEach((item, index) => {
    const [key] = checks[index] || checks[0];
    item.classList.add('metric-hover');
    item.dataset.highlight = key;
    const detail = item.querySelector('.profile-item-detail');
    if (detail) detail.textContent += ' · select to inspect';
    item.tabIndex = 0;
    item.addEventListener('mouseenter', () => setMetricHighlight(key));
    item.addEventListener('mouseleave', clearMetricHighlight);
    item.addEventListener('focus', () => setMetricHighlight(key));
    item.addEventListener('blur', clearMetricHighlight);
    item.addEventListener('click', () => setMetricHighlight(key));
    item.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        setMetricHighlight(key);
      }
    });
    item.setAttribute('role', 'button');
  });
}

// Side-view scores use a separate image so the front-view proportions are not
// accidentally presented as depth measurements. The values are descriptive
// geometry ratings, not an attractiveness or identity judgment.


// ---- Render Results ----

function renderResults(scores) {
  const container = document.getElementById('results-container');
  container.classList.add('active');

  // Animate main scores
  animateRing('ring-psl', scores.psl, 10);
  animateRing('ring-symmetry', scores.symmetry, 100);
  animateRing('ring-avg', scores.average, 10);

  animateCounter('val-psl', scores.psl, 1);
  animateCounter('val-symmetry', scores.symmetry, 1);
  animateCounter('val-avg', scores.average, 1);

  // Badges
  document.getElementById('badge-psl').textContent = getRatingLabel(scores.psl);
  document.getElementById('badge-symmetry').textContent = getSymmetryLabel(scores.symmetry);
  document.getElementById('badge-avg').textContent = getRatingLabel(scores.average);

  const sideList = document.getElementById('side-rating-list');
  if (sideList) {
    sideList.innerHTML = scores.sideProfile ? [
      ['Profile average', scores.sideProfile.average],
      ['Projection', scores.sideProfile.projection],
      ['Chin balance', scores.sideProfile.chinBalance],
      ['Lower-face balance', scores.sideProfile.lowerFace]
    ].map(([label, value]) => `<div class="side-rating">${label}<strong>${value.toFixed(1)}<small>/10</small></strong></div>`).join('') : (scores.sideProfileProvided ? '<div class="side-rating">Side photo saved for this session<strong>Reference only — projection not measured</strong></div>' : '<div class="side-rating">Optional side view not supplied<strong>Front view only</strong></div>');
  }

  // Potential cannot be predicted from a photograph.

  // Detail breakdown
  renderDetailGrid(scores);
  if (scores.detection) {
    const profile = calculateFaceProfile(scores.detection, scores);
    renderFaceProfile(profile);
    enhanceProfileHover(profile);
  }

  // Tips
  renderTips(scores);
  renderGuide(scores);

  // Scroll to results
  setTimeout(() => {
    if (!container.classList.contains('active')) return;
    if (lenis) lenis.scrollTo(container, { offset: -100, duration: 1.5 });
    else container.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'start' });
  }, 300);

  container.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));
}

function animateRing(id, value, max) {
  const ring = document.getElementById(id);
  if (!ring) return;
  const circumference = 2 * Math.PI * 40;
  const offset = circumference - (value / max) * circumference;
  setTimeout(() => {
    ring.style.strokeDashoffset = offset;
  }, 100);
}

function animateCounter(id, target, decimals) {
  const el = document.getElementById(id);
  if (!el) return;
  if (reducedMotion) { el.textContent = target.toFixed(decimals); return; }
  const token = generation;
  let current = 0;
  const duration = 1500;
  const start = performance.now();

  function update(now) {
    if (token !== generation) return;
    const elapsed = now - start;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    current = eased * target;
    el.textContent = current.toFixed(decimals);
    if (progress < 1) requestAnimationFrame(update);
  }
  requestAnimationFrame(update);
}

function getRatingLabel(score) {
  if (score >= 8) return 'CLOSE TO REFERENCE';
  if (score >= 6) return 'MODERATE DIFFERENCE';
  return 'FURTHER FROM REFERENCE';
}

function getSymmetryLabel(score) {
  if (score >= 92) return '◆ HIGHLY SYMMETRIC';
  if (score >= 80) return '◆ GOOD SYMMETRY';
  if (score >= 65) return '◆ MODERATE';
  return '◆ ASYMMETRIC';
}

// ---- Detail grid ----

const DETAIL_METRICS = [
  { key: 'facialThirds', name: 'Visible Vertical Segments', desc: 'Brow, bridge, nose base and chin segments; excludes the hairline' },
  { key: 'eyeSpacing', name: 'Eye Spacing', desc: 'Eye-center distance relative to face width' },
  { key: 'canthalTilt', name: 'Canthal Tilt', desc: 'Angle of the eye from inner to outer corner' },
  { key: 'jawline', name: 'Jawline', desc: 'Jaw definition and V-shape taper ratio' },
  { key: 'noseRatio', name: 'Nose Proportion', desc: 'Nose width relative to eye-center distance' },
  { key: 'lipRatio', name: 'Lip Ratio', desc: 'Upper to lower lip height balance' },
  { key: 'philtrum', name: 'Philtrum Length', desc: 'Nose-to-lip distance ratio within lower face' },
  { key: 'bigonialWidth', name: 'Bigonial Width', desc: 'Jaw width relative to total face width' },
];

function renderDetailGrid(scores) {
  const grid = document.getElementById('detail-grid');
  grid.innerHTML = '';

  DETAIL_METRICS.forEach((metric, i) => {
    const score = Math.round(scores[metric.key] * 10) / 10;
    const card = document.createElement('div');
    card.className = `detail-card reveal reveal-delay-${Math.min(i + 1, 5)}`;
    card.innerHTML = `
      <div class="detail-header">
        <span class="detail-name">${metric.name}</span>
        <span class="detail-score">${score.toFixed(1)}<span style="color:var(--grey);font-size:11px">/10</span></span>
      </div>
      <div class="detail-bar">
        <div class="detail-bar-fill" data-width="${score * 10}"></div>
      </div>
      <div class="detail-desc">${metric.desc}</div>
    `;
    grid.appendChild(card);

    setTimeout(() => {
      const bar = card.querySelector('.detail-bar-fill');
      bar.style.width = `${score * 10}%`;
    }, 200 + i * 100);
  });

  grid.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));
}

// ---- Tips ----

const IMPROVEMENT_TIPS = {
  "facialThirds": {
    "title": "Facial Balance",
    "tip": "Try different hair partings or face-framing styles. Choose what you enjoy; these measurements do not require correction."
  },
  "eyeSpacing": {
    "title": "Eye Area",
    "tip": "Keep brow grooming gentle and follow your natural shape. Grooming does not change the distance between your eyes."
  },
  "canthalTilt": {
    "title": "Eye Angle",
    "tip": "Eye angle is a structural feature. Sleep, creams, and exercises cannot promise to change it. Camera roll also affects its appearance."
  },
  "jawline": {
    "title": "Jawline",
    "tip": "Experiment with hair or beard outlines if you like. A photo cannot prescribe weight loss, jaw exercises, or changes to bone structure."
  },
  "noseRatio": {
    "title": "Nose Proportion",
    "tip": "Camera distance can change how prominent the nose appears. Retake at eye level with the camera farther away for a more consistent comparison."
  },
  "lipRatio": {
    "title": "Lip Balance",
    "tip": "A relaxed, closed-mouth expression gives a more repeatable measurement. Gentle lip care is optional; exercises do not reliably change lip proportions."
  },
  "philtrum": {
    "title": "Lower Face",
    "tip": "Expression and camera angle affect this measurement. Explore facial-hair styling if it suits you; no exercise is prescribed to shorten this distance."
  },
  "bigonialWidth": {
    "title": "Facial Width",
    "tip": "Explore a haircut or beard shape that feels balanced to you. Width varies naturally and does not need to match a single ratio."
  }
};

function renderTips(scores) {
  const grid = document.getElementById('tips-grid');
  grid.innerHTML = '';

  const sorted = DETAIL_METRICS
    .map(m => ({ ...m, score: scores[m.key] }))
    .sort((a, b) => a.score - b.score)
    .slice(0, 3);

  sorted.forEach((metric, i) => {
    const tipData = IMPROVEMENT_TIPS[metric.key];
    const card = document.createElement('div');
    card.className = `tip-card reveal reveal-delay-${i + 1}`;
    card.innerHTML = `
      <div class="tip-number">FOCUS ${String(i + 1).padStart(2, '0')}</div>
      <h4>${tipData.title}</h4>
      <p>${tipData.tip}</p>
      <div class="rating-badge" style="margin-top:14px">${metric.score.toFixed(1)}/10 — ${getRatingLabel(metric.score)}</div>
    `;
    grid.appendChild(card);
  });

  grid.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));
}

// ---- Scrollspy for guide page ----

function initScrollspy() {
  const links = document.querySelectorAll('.guide-nav a');
  if (!links.length) return;
  const sections = Array.from(links).map(l => document.querySelector(l.getAttribute('href')));

  function onScroll() {
    let current = sections[0];
    const scrollPos = (lenis ? lenis.scroll : window.scrollY) + 140;
    sections.forEach(sec => {
      if (sec && sec.offsetTop <= scrollPos) current = sec;
    });
    links.forEach(l => {
      l.classList.toggle('active', l.getAttribute('href') === '#' + current.id);
    });
  }

  if (lenis) lenis.on('scroll', onScroll);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
}

const GUIDE_STEPS = {
  "facialThirds": {
    "title": "Facial Balance",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "Try different hair partings or face-framing styles. Choose what you enjoy; these measurements do not require correction.",
      "Read the guide for everyday care and styling ideas."
    ]
  },
  "eyeSpacing": {
    "title": "Eye Area",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "Keep brow grooming gentle and follow your natural shape. Grooming does not change the distance between your eyes.",
      "Read the guide for everyday care and styling ideas."
    ]
  },
  "canthalTilt": {
    "title": "Eye Angle",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "Eye angle is a structural feature. Sleep, creams, and exercises cannot promise to change it. Camera roll also affects its appearance.",
      "Read the guide for everyday care and styling ideas."
    ]
  },
  "jawline": {
    "title": "Jawline",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "Experiment with hair or beard outlines if you like. A photo cannot prescribe weight loss, jaw exercises, or changes to bone structure.",
      "Read the guide for everyday care and styling ideas."
    ]
  },
  "noseRatio": {
    "title": "Nose Proportion",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "Camera distance can change how prominent the nose appears. Retake at eye level with the camera farther away for a more consistent comparison.",
      "Read the guide for everyday care and styling ideas."
    ]
  },
  "lipRatio": {
    "title": "Lip Balance",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "A relaxed, closed-mouth expression gives a more repeatable measurement. Gentle lip care is optional; exercises do not reliably change lip proportions.",
      "Read the guide for everyday care and styling ideas."
    ]
  },
  "philtrum": {
    "title": "Lower Face",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "Expression and camera angle affect this measurement. Explore facial-hair styling if it suits you; no exercise is prescribed to shorten this distance.",
      "Read the guide for everyday care and styling ideas."
    ]
  },
  "bigonialWidth": {
    "title": "Facial Width",
    "cadence": "At your own pace", "actions": [
      "Use the same lighting, distance, and neutral expression for comparisons.",
      "Explore a haircut or beard shape that feels balanced to you. Width varies naturally and does not need to match a single ratio.",
      "Read the guide for everyday care and styling ideas."
    ]
  }
};

function renderGuide(scores) {
  const grid = document.getElementById('guide-grid');
  if (!grid) return;
  grid.innerHTML = '';

  const priorities = DETAIL_METRICS
    .map(metric => ({ ...metric, score: scores[metric.key] }))
    .sort((a, b) => a.score - b.score)
    .slice(0, 3);

  const steps = [
    { title: 'Foundation — every day', cadence: 'Start today', actions: ['Keep a sleep schedule suited to your needs.', 'Use gentle cleanser, moisturizer, and broad-spectrum sunscreen.', 'Keep hydration, movement, and nutrition consistent rather than extreme.'] },
    ...priorities.map(metric => ({ ...GUIDE_STEPS[metric.key], score: metric.score, metricName: metric.name })),
    { title: 'Measure again', cadence: 'After 8–12 weeks', actions: ['Retake a neutral, front-facing photo using the same distance, lighting, and expression.', 'Expect photo-to-photo variation; do not treat a score change as a health outcome.', 'Keep the habits that help and replace the ones that are not sustainable.'] },
  ];

  steps.forEach((step, index) => {
    const card = document.createElement('article');
    card.className = 'guide-card reveal';
    card.innerHTML = `
      <div class="guide-number">STEP ${String(index + 1).padStart(2, '0')}</div>
      <div class="guide-meta">${step.cadence}${step.metricName ? ` · ${step.metricName} ${step.score.toFixed(1)}/10` : ''}</div>
      <h3>${step.title}</h3>
      <ul>${step.actions.map(action => `<li>${action}</li>`).join('')}</ul>
    `;
    grid.appendChild(card);
  });
  grid.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));
}

// ---- Smooth scroll for anchor links ----
document.addEventListener('click', (e) => {
  const anchor = e.target.closest('a[href^="#"]');
  if (!anchor) return;
  const target = document.getElementById(anchor.getAttribute('href').slice(1));
  if (!target) return;
  e.preventDefault();
  if (lenis) lenis.scrollTo(target, { offset: -80, duration: 1.5 });
  else target.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth' });
  history.replaceState(null, '', anchor.getAttribute('href'));
});

// ---- Init ----
document.addEventListener('DOMContentLoaded', () => {
  initScrollspy();

});
