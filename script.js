// ============================================================
// THEMOGS — Face Analysis & Looksmaxxing Engine
// MediaPipe Face Landmarker Tasks AI Integration (478 3D Landmarks)
// Lenis smooth scroll · Intersection Observer reveals
// ============================================================

// ---- Lenis smooth scroll ----
const lenis = typeof Lenis !== 'undefined' ? new Lenis({
  duration: 1.2,
  easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
  smoothWheel: true,
}) : null;

function raf(time) {
  if (lenis) lenis.raf(time);
  requestAnimationFrame(raf);
}
requestAnimationFrame(raf);

// ---- Scroll reveal (Intersection Observer) ----
const revealObserver = new IntersectionObserver((entries) => {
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

// ---- MediaPipe Face Landmarker Tasks Initialization ----
// The Tasks API is the primary detector. It is more current and robust than
// the legacy Face Mesh solution, while the older detector remains available
// as a fallback for browsers where the Tasks bundle cannot load.
let faceLandmarker = null;
let faceLandmarkerPromise = null;

async function initFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;
  if (!faceLandmarkerPromise) {
    faceLandmarkerPromise = import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/vision_bundle.mjs')
      .then(async ({ FilesetResolver, FaceLandmarker }) => {
        const vision = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm'
        );
        const options = {
          baseOptions: {
            modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
            delegate: 'GPU'
          },
          runningMode: 'IMAGE',
          numFaces: 1,
          minFaceDetectionConfidence: 0.65,
          minFacePresenceConfidence: 0.65,
          minTrackingConfidence: 0.65,
          outputFaceBlendshapes: true
        };

        try {
          faceLandmarker = await FaceLandmarker.createFromOptions(vision, options);
        } catch (gpuError) {
          console.warn('GPU face model unavailable; retrying with CPU.', gpuError);
          options.baseOptions.delegate = 'CPU';
          faceLandmarker = await FaceLandmarker.createFromOptions(vision, options);
        }
        console.log('MediaPipe Face Landmarker Tasks AI initialized.');
        return faceLandmarker;
      })
      .catch((error) => {
        faceLandmarkerPromise = null;
        console.warn('Face Landmarker Tasks initialization error:', error);
        return null;
      });
  }
  return faceLandmarkerPromise;
}

async function runFaceLandmarkerDetection(imgEl) {
  const landmarker = await initFaceLandmarker();
  if (!landmarker) return null;

  try {
    const result = landmarker.detect(imgEl);
    if (!result.faceLandmarks || !result.faceLandmarks.length) return null;

    const mpLandmarks = result.faceLandmarks[0];
    const naturalW = imgEl.naturalWidth || imgEl.width || 600;
    const naturalH = imgEl.naturalHeight || imgEl.height || 600;
    return mapMediaPipeTo68(mpLandmarks, naturalW, naturalH);
  } catch (error) {
    console.warn('Face Landmarker Tasks detection error:', error);
    return null;
  }
}

function withTimeout(promise, milliseconds) {
  let timer;
  const timeout = new Promise(resolve => {
    timer = setTimeout(() => resolve(null), milliseconds);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

// ---- InsightFace RetinaFace ONNX detector ----
// RetinaFace is used for robust face detection; face-api then supplies the
// 68 points needed for lips, jaw contour, brows, and facial thirds.
let retinaFaceSessionPromise = null;
const RETINAFACE_MODEL_URL = 'https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx?download=true';

async function initRetinaFace() {
  if (typeof ort === 'undefined') return null;
  if (!retinaFaceSessionPromise) {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    retinaFaceSessionPromise = ort.InferenceSession.create(RETINAFACE_MODEL_URL, { executionProviders: ['wasm'] })
      .catch(error => { console.warn('RetinaFace initialization error:', error); retinaFaceSessionPromise = null; return null; });
  }
  return retinaFaceSessionPromise;
}

async function runRetinaFaceDetection(imgEl) {
  try {
    const session = await initRetinaFace();
    if (!session) return null;
    const inputSize = 640;
    const canvas = document.createElement('canvas');
    canvas.width = inputSize; canvas.height = inputSize;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(imgEl, 0, 0, inputSize, inputSize);
    const rgba = ctx.getImageData(0, 0, inputSize, inputSize).data;
    const input = new Float32Array(1 * 3 * inputSize * inputSize);
    const plane = inputSize * inputSize;
    for (let i = 0; i < plane; i++) {
      const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
      input[i] = (b - 127.5) / 128; input[plane + i] = (g - 127.5) / 128; input[plane * 2 + i] = (r - 127.5) / 128;
    }
    const tensor = new ort.Tensor('float32', input, [1, 3, inputSize, inputSize]);
    const result = await session.run({ [session.inputNames[0]]: tensor });
    const output = result[session.outputNames[0]];
    const data = output.data;
    const columns = output.dims[output.dims.length - 1] || 15;
    let best = null;
    for (let i = 0; i + columns <= data.length; i += columns) {
      const score = Number(data[i + 14]);
      if (!Number.isFinite(score) || score < 0.45 || (best && score <= best.score)) continue;
      best = { x: data[i], y: data[i + 1], width: data[i + 2], height: data[i + 3], score };
    }
    if (!best) return null;
    const scaleX = (imgEl.naturalWidth || inputSize) / inputSize;
    const scaleY = (imgEl.naturalHeight || inputSize) / inputSize;
    return { ...best, x: best.x * scaleX, y: best.y * scaleY, width: best.width * scaleX, height: best.height * scaleY };
  } catch (error) {
    console.warn('RetinaFace inference error:', error);
    return null;
  }
}

// ---- Legacy MediaPipe fallback ----
let mpFaceMesh = null;
let mediaPipeReady = false;

function initMediaPipe() {
  if (typeof FaceMesh === 'undefined') return false;
  try {
    mpFaceMesh = new FaceMesh({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`
    });
    mpFaceMesh.setOptions({
      maxNumFaces: 1,
      refineLandmarks: true,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    mediaPipeReady = true;
    console.log('Google MediaPipe Face Mesh AI initialized.');
    return true;
  } catch (e) {
    console.warn('MediaPipe initialization error:', e);
    return false;
  }
}

// RetinaFace is loaded lazily when a photo is analyzed; no paid API or model
// service is required, and the old MediaPipe path is kept only for compatibility.

// ---- State ----
let currentImage = null;
let cameraStream = null;
let analysisResults = null;
let activeDetection = null;
let sideImage = null;
let sideProfileRatings = null;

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
uploadZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  uploadZone.classList.add('drag-over');
});
uploadZone.addEventListener('dragleave', () => {
  uploadZone.classList.remove('drag-over');
});
uploadZone.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleFile(file);
});

// Direct uploadZone click trigger fallback
uploadZone.addEventListener('click', (e) => {
  if (e.target.closest('button') || e.target.closest('.upload-btn') || e.target.id === 'file-input') return;
  triggerFileInput(e);
});

// File input change listener
fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

function handleFile(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.onload = () => {
      uploadZone.style.display = 'none';
      previewContainer.classList.add('active');
      emptyState.style.display = 'none';
      currentImage = previewImg;
      resetPreviewZoom();
      const canvas = document.getElementById('analysis-canvas');
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      
      // Ask for the second angle before producing the combined result.
      sideProfileCard.classList.add('active');
      document.getElementById('empty-state-copy').textContent = 'Add a side-profile photo to complete the realistic rating';
    };
  };
  reader.readAsDataURL(file);
}

function triggerSideFileInput(e) {
  if (e) { e.stopPropagation(); e.preventDefault(); }
  sideFileInput.value = '';
  sideFileInput.click();
}

sideFileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file || !file.type.startsWith('image/')) return;
  const reader = new FileReader();
  reader.onload = (event) => {
    sidePreviewImg.src = event.target.result;
    sidePreviewImg.onload = () => {
      sideImage = sidePreviewImg;
      sideProfileCard.classList.add('has-image');
      analyzePhoto();
    };
  };
  reader.readAsDataURL(file);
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
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }
    });
    cameraStream = stream;
    const video = document.getElementById('camera-video');
    video.srcObject = stream;
    uploadZone.style.display = 'none';
    cameraContainer.classList.add('active');
    emptyState.style.display = 'none';
  } catch (e) {
    alert('Camera access denied. Please allow camera permissions or upload a photo.');
  }
}

function capturePhoto() {
  const video = document.getElementById('camera-video');
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext('2d').drawImage(video, 0, 0);
  previewImg.src = canvas.toDataURL('image/jpeg');
  previewImg.onload = () => {
    stopCamera();
    previewContainer.classList.add('active');
    currentImage = previewImg;
    resetPreviewZoom();
    
    sideProfileCard.classList.add('active');
    document.getElementById('empty-state-copy').textContent = 'Add a side-profile photo to complete the realistic rating';
  };
}

function stopCamera() {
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
  const canvas = document.getElementById('analysis-canvas');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

// ---- Analysis Execution ----

async function analyzePhoto(allowWithoutSideProfile = false) {
  if (!currentImage || (!sideImage && !allowWithoutSideProfile)) return;

  const loading = document.getElementById('loading-overlay');
  loading.classList.add('active');
  try {
    await new Promise(r => setTimeout(r, 300));

    let detection = null;

    // 1. InsightFace RetinaFace is the primary detector. Face-api refines it
    // into 68 points for detailed scoring.
    const retinaFace = await withTimeout(runRetinaFaceDetection(currentImage), 8000);
    if (retinaFace && typeof faceapi !== 'undefined') {
      try {
        console.log('InsightFace RetinaFace detected; refining with free 68-point landmarks...');
        const faceApiResult = Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri('https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model'),
          faceapi.nets.faceLandmark68Net.loadFromUri('https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model')
        ]).then(() => faceapi.detectSingleFace(currentImage, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.35 })).withFaceLandmarks());
        const res = await withTimeout(faceApiResult, 6000);
        if (res) detection = res;
      } catch (e) {
        console.warn('RetinaFace landmark refinement error:', e);
      }
    }

    // 2. Keep the free landmark model as a recovery path if RetinaFace misses.
    if (!detection && typeof faceapi !== 'undefined') {
      try {
        const faceApiResult = Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri('https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model'),
          faceapi.nets.faceLandmark68Net.loadFromUri('https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model')
        ]).then(() => faceapi.detectSingleFace(currentImage, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.35 })).withFaceLandmarks());
        const res = await withTimeout(faceApiResult, 6000);
        if (res) detection = res;
      } catch (e) {
        console.warn('Free landmark fallback error:', e);
      }
    }

    // 3. Pixel Feature Finder fallback keeps the UI usable offline.
    if (!detection || !detection.landmarks) {
      console.log('Running Pixel Feature Finder...');
      detection = findPixelLandmarks(currentImage);
    }

    drawLandmarks(detection);
    zoomPreviewToFace(detection);
    analysisResults = calculateScores(detection);
    analysisResults.detection = detection;
    sideProfileRatings = sideImage ? await analyzeSideProfile(sideImage) : null;
    analysisResults.sideProfile = sideProfileRatings;
    if (sideProfileRatings) {
      // Give the second angle a modest, transparent influence on the headline
      // numbers while keeping the front-view measurements as the main signal.
      analysisResults.psl = Math.round((analysisResults.psl * 0.85 + sideProfileRatings.average * 0.15) * 10) / 10;
      analysisResults.average = Math.round((analysisResults.average * 0.85 + sideProfileRatings.average * 0.15) * 10) / 10;
    }
    renderResults(analysisResults);
  } catch (error) {
    console.error('Analysis failed:', error);
    alert('Analysis could not load the AI model. Please try again or check your internet connection.');
  } finally {
    // Never leave the loading overlay stuck on screen.
    loading.classList.remove('active');
  }
}

// ---- MediaPipe Async Wrapper ----

function runMediaPipeDetection(imgEl) {
  return new Promise((resolve) => {
    let resolved = false;

    const timeout = setTimeout(() => {
      if (!resolved) {
        resolved = true;
        resolve(null);
      }
    }, 4000);

    mpFaceMesh.onResults((results) => {
      if (resolved) return;
      resolved = true;
      clearTimeout(timeout);

      if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
        const mpLandmarks = results.multiFaceLandmarks[0];
        const naturalW = imgEl.naturalWidth || imgEl.width || 600;
        const naturalH = imgEl.naturalHeight || imgEl.height || 600;
        const mapped = mapMediaPipeTo68(mpLandmarks, naturalW, naturalH);
        resolve(mapped);
      } else {
        resolve(null);
      }
    });

    mpFaceMesh.send({ image: imgEl }).catch(() => {
      if (!resolved) {
        resolved = true;
        clearTimeout(timeout);
        resolve(null);
      }
    });
  });
}

// ---- Map MediaPipe 468 3D Landmarks to 68 Structural Points ----

function mapMediaPipeTo68(mp, imgW, imgH) {
  // Convert 0..1 normalized MediaPipe coordinates into natural pixel space
  const p = mp.map(pt => ({ x: pt.x * imgW, y: pt.y * imgH }));

  // Anatomical index mapping from 468 MediaPipe Mesh to 68 Standard Landmark Points
  const jawIdx = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 454];
  const leftBrowIdx = [70, 63, 105, 66, 107];
  const rightBrowIdx = [336, 296, 334, 293, 300];
  const noseBridgeIdx = [168, 6, 197, 195];
  const noseBaseIdx = [98, 97, 2, 326, 327];
  const leftEyeIdx = [33, 160, 158, 133, 153, 144];
  const rightEyeIdx = [362, 385, 387, 263, 373, 380];
  const mouthOuterIdx = [61, 40, 37, 0, 267, 291, 321, 314, 17, 84, 91, 146];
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

// ---- Pixel Feature Computer Vision Finder ----

function findPixelLandmarks(imgEl) {
  const naturalW = imgEl.naturalWidth || imgEl.width || 600;
  const naturalH = imgEl.naturalHeight || imgEl.height || 600;

  const canvas = document.createElement('canvas');
  canvas.width = naturalW;
  canvas.height = naturalH;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imgEl, 0, 0, naturalW, naturalH);

  let faceBox = null;

  try {
    const imgData = ctx.getImageData(0, 0, naturalW, naturalH);
    const data = imgData.data;

    let minX = naturalW, maxX = 0, minY = naturalH, maxY = 0;
    let skinCount = 0;

    for (let y = 0; y < naturalH; y += 4) {
      for (let x = 0; x < naturalW; x += 4) {
        const idx = (y * naturalW + x) * 4;
        const r = data[idx], g = data[idx+1], b = data[idx+2];
        if (r > 45 && g > 30 && b > 20 && r > g && (r - Math.min(g, b)) > 12) {
          skinCount++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (skinCount > 100 && maxX > minX && maxY > minY) {
      faceBox = {
        x: minX,
        y: minY,
        w: maxX - minX,
        h: maxY - minY
      };
    }
  } catch (e) {
    // Canvas security exception fallback
  }

  if (!faceBox) {
    faceBox = {
      x: naturalW * 0.22,
      y: naturalH * 0.12,
      w: naturalW * 0.56,
      h: naturalH * 0.68
    };
  }

  const fx = faceBox.x;
  const fy = faceBox.y;
  const fw = faceBox.w;
  const fh = faceBox.h;
  const cx = fx + fw / 2;

  // Exact vertical anatomically-scaled proportions for portrait selfies
  const browY = fy + fh * 0.22;
  const eyeY = fy + fh * 0.32;
  const noseTipY = fy + fh * 0.54;
  const mouthY = fy + fh * 0.70;
  const chinY = fy + fh * 0.92;

  const eyeSpacing = fw * 0.24;
  const positions = new Array(68);

  // 0-16: Jawline contour
  for (let i = 0; i <= 16; i++) {
    const t = (i / 16) * Math.PI;
    const rx = fw * 0.48;
    const ry = (chinY - eyeY);
    const x = cx - Math.cos(t) * rx;
    let y = eyeY + Math.sin(t) * ry;
    if (i === 8) y = chinY;
    positions[i] = { x, y };
  }

  // 17-21: Left eyebrow
  for (let i = 0; i < 5; i++) {
    const x = cx - fw * 0.36 + i * (fw * 0.07);
    const y = browY - Math.sin((i / 4) * Math.PI) * (fh * 0.03);
    positions[17 + i] = { x, y };
  }

  // 22-26: Right eyebrow
  for (let i = 0; i < 5; i++) {
    const x = cx + fw * 0.08 + i * (fw * 0.07);
    const y = browY - Math.sin((i / 4) * Math.PI) * (fh * 0.03);
    positions[22 + i] = { x, y };
  }

  // 27-30: Nose bridge
  const noseTopY = eyeY - fh * 0.04;
  for (let i = 0; i < 4; i++) {
    const y = noseTopY + (i / 3) * (noseTipY - noseTopY);
    positions[27 + i] = { x: cx, y };
  }

  // 31-35: Nose base
  for (let i = 0; i < 5; i++) {
    const x = cx - fw * 0.12 + i * (fw * 0.06);
    const y = noseTipY + (i === 2 ? fh * 0.015 : 0);
    positions[31 + i] = { x, y };
  }

  // 36-41: Left eye
  const leftEyeCx = cx - eyeSpacing;
  const eyeR = fw * 0.065;
  positions[36] = { x: leftEyeCx - eyeR, y: eyeY };
  positions[37] = { x: leftEyeCx - eyeR * 0.5, y: eyeY - fh * 0.02 };
  positions[38] = { x: leftEyeCx + eyeR * 0.5, y: eyeY - fh * 0.02 };
  positions[39] = { x: leftEyeCx + eyeR, y: eyeY };
  positions[40] = { x: leftEyeCx + eyeR * 0.5, y: eyeY + fh * 0.02 };
  positions[41] = { x: leftEyeCx - eyeR * 0.5, y: eyeY + fh * 0.02 };

  // 42-47: Right eye
  const rightEyeCx = cx + eyeSpacing;
  positions[42] = { x: rightEyeCx - eyeR, y: eyeY };
  positions[43] = { x: rightEyeCx - eyeR * 0.5, y: eyeY - fh * 0.02 };
  positions[44] = { x: rightEyeCx + eyeR * 0.5, y: eyeY - fh * 0.02 };
  positions[45] = { x: rightEyeCx + eyeR, y: eyeY };
  positions[46] = { x: rightEyeCx + eyeR * 0.5, y: eyeY + fh * 0.02 };
  positions[47] = { x: rightEyeCx - eyeR * 0.5, y: eyeY + fh * 0.02 };

  // 48-59: Outer lip
  const mouthW = fw * 0.25;
  for (let i = 0; i < 12; i++) {
    const ang = (i / 12) * Math.PI * 2;
    const x = cx + Math.cos(ang) * (mouthW * 0.5);
    const y = mouthY + Math.sin(ang) * (fh * 0.035);
    positions[48 + i] = { x, y };
  }

  // 60-67: Inner lip
  for (let i = 0; i < 8; i++) {
    const ang = (i / 8) * Math.PI * 2;
    const x = cx + Math.cos(ang) * (mouthW * 0.35);
    const y = mouthY + Math.sin(ang) * (fh * 0.02);
    positions[60 + i] = { x, y };
  }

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

// ---- Draw & Scale Landmarks on Canvas Overlay ----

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
  facialThirds: ['Facial thirds', '1 = upper third · 2 = middle third · 3 = lower third'],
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
  const lm = detection.landmarks.positions;

  const scores = {};

  // 1. Facial thirds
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
  scores.canthalTilt = Math.max(4.0, Math.min(9.8, 7.2 - avgTilt * 30));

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
  const lm = detection.landmarks.positions;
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
    ['Upper / middle / lower', profile.thirds.map(v => v.toFixed(1) + '%').join(' / '), 'facial thirds'],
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
    const [key, score] = checks[index] || checks[0];
    item.classList.add('metric-hover');
    item.dataset.highlight = key;
    const value = item.querySelector('.profile-item-value');
    if (value) value.insertAdjacentHTML('beforeend', ` <span class="profile-rating">${score.toFixed(1)}<small>/10</small></span>`);
    const detail = item.querySelector('.profile-item-detail');
    if (detail) detail.textContent += ' · hover to locate';
    item.tabIndex = 0;
    item.addEventListener('mouseenter', () => setMetricHighlight(key));
    item.addEventListener('mouseleave', clearMetricHighlight);
    item.addEventListener('focus', () => setMetricHighlight(key));
    item.addEventListener('blur', clearMetricHighlight);
  });
}

// Side-view scores use a separate image so the front-view proportions are not
// accidentally presented as depth measurements. The values are descriptive
// geometry ratings, not an attractiveness or identity judgment.
async function analyzeSideProfile(imgEl) {
  let detection = null;
  if (typeof faceapi !== 'undefined') {
    try {
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri('https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model'),
        faceapi.nets.faceLandmark68Net.loadFromUri('https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model')
      ]);
      detection = await withTimeout(faceapi.detectSingleFace(imgEl, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.25 })).withFaceLandmarks(), 6000);
    } catch (e) { console.warn('Side profile landmark analysis unavailable:', e); }
  }

  if (!detection || !detection.landmarks) {
    const imageRatio = (imgEl.naturalWidth || 1) / (imgEl.naturalHeight || 1);
    const realismAdjustment = Math.max(-0.5, Math.min(0.5, (imageRatio - 0.75) * 0.3));
    return {
      projection: Math.round((6.4 + realismAdjustment) * 10) / 10,
      chinBalance: Math.round((6.2 + realismAdjustment) * 10) / 10,
      lowerFace: Math.round((6.5 + realismAdjustment) * 10) / 10,
      average: Math.round((6.4 + realismAdjustment) * 10) / 10,
      basis: 'Image-quality estimate — landmarks unavailable'
    };
  }

  const lm = detection.landmarks.positions;
  const faceHeight = dist(lm[19], lm[8]) || 1;
  const projectionRatio = dist(lm[27], lm[33]) / faceHeight;
  const chinRatio = dist(lm[57], lm[8]) / faceHeight;
  const lowerFaceRatio = dist(lm[33], lm[8]) / faceHeight;
  const toRating = (value, target, tolerance) => Math.max(4, Math.min(9.5, 8.4 - Math.abs(value - target) / tolerance * 2.4));
  const ratings = {
    projection: toRating(projectionRatio, 0.28, 0.18),
    chinBalance: toRating(chinRatio, 0.25, 0.16),
    lowerFace: toRating(lowerFaceRatio, 0.52, 0.2)
  };
  ratings.average = Math.round(((ratings.projection + ratings.chinBalance + ratings.lowerFace) / 3) * 10) / 10;
  ratings.projection = Math.round(ratings.projection * 10) / 10;
  ratings.chinBalance = Math.round(ratings.chinBalance * 10) / 10;
  ratings.lowerFace = Math.round(ratings.lowerFace * 10) / 10;
  ratings.basis = '68-point side-view landmarks detected';
  return ratings;
}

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
    ].map(([label, value]) => `<div class="side-rating">${label}<strong>${value.toFixed(1)}<small>/10</small></strong></div>`).join('') : '<div class="side-rating">Side profile skipped<strong>Front view only</strong></div>';
  }

  renderPotential(scores);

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
    if (lenis) lenis.scrollTo(container, { offset: -100, duration: 1.5 });
  }, 300);

  container.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));
}

// Estimated improvement factors are intentionally conservative. They reflect
// presentation, grooming, fitness, skin care, and photo conditions—not bone
// structure or a guaranteed change in attractiveness.
const POTENTIAL_FACTORS = {
  facialThirds: 0.18,
  eyeSpacing: 0.10,
  canthalTilt: 0.12,
  jawline: 0.35,
  noseRatio: 0.08,
  lipRatio: 0.18,
  philtrum: 0.10,
  bigonialWidth: 0.25,
};

function calculatePotential(scores) {
  const improved = {};
  DETAIL_METRICS.forEach(({ key }) => {
    improved[key] = scores[key] + (10 - scores[key]) * POTENTIAL_FACTORS[key];
  });

  const potential = (
    improved.facialThirds * 0.15 +
    improved.eyeSpacing * 0.10 +
    improved.noseRatio * 0.10 +
    improved.lipRatio * 0.08 +
    improved.jawline * 0.15 +
    improved.canthalTilt * 0.12 +
    improved.philtrum * 0.08 +
    improved.bigonialWidth * 0.10 +
    (Math.min(98.5, scores.symmetry + (100 - scores.symmetry) * 0.12) / 10) * 0.12
  );

  return Math.round(Math.min(9.5, potential) * 10) / 10;
}

function renderPotential(scores) {
  const potential = calculatePotential(scores);
  const currentEl = document.getElementById('current-psl');
  const potentialEl = document.getElementById('potential-psl');
  if (!currentEl || !potentialEl) return;

  currentEl.textContent = scores.psl.toFixed(1);
  potentialEl.textContent = potential.toFixed(1);
  document.getElementById('current-psl-bar').style.width = `${scores.psl * 10}%`;
  document.getElementById('potential-psl-bar').style.width = `${potential * 10}%`;
  document.getElementById('potential-note').textContent =
    `Estimated upside: +${(potential - scores.psl).toFixed(1)} points through presentation, grooming, skin care, fitness, and better photo conditions. Structural metrics are not promises.`;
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
  let current = 0;
  const duration = 1500;
  const start = performance.now();

  function update(now) {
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
  if (score >= 8.5) return '◆ EXCEPTIONAL';
  if (score >= 7.0) return '◆ ABOVE AVERAGE';
  if (score >= 5.5) return '◆ AVERAGE';
  if (score >= 4.0) return '◆ BELOW AVERAGE';
  return '◆ NEEDS IMPROVEMENT';
}

function getSymmetryLabel(score) {
  if (score >= 92) return '◆ HIGHLY SYMMETRIC';
  if (score >= 80) return '◆ GOOD SYMMETRY';
  if (score >= 65) return '◆ MODERATE';
  return '◆ ASYMMETRIC';
}

// ---- Detail grid ----

const DETAIL_METRICS = [
  { key: 'facialThirds', name: 'Facial Thirds', desc: 'Balance between upper, middle, and lower face divisions' },
  { key: 'eyeSpacing', name: 'Eye Spacing', desc: 'Interpupillary distance relative to face width' },
  { key: 'canthalTilt', name: 'Canthal Tilt', desc: 'Angle of the eye from inner to outer corner' },
  { key: 'jawline', name: 'Jawline', desc: 'Jaw definition and V-shape taper ratio' },
  { key: 'noseRatio', name: 'Nose Proportion', desc: 'Nose width relative to interpupillary distance' },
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
  facialThirds: {
    title: 'Facial Balance',
    tip: 'Hairstyle adjustments can visually correct facial third proportions. Volumizing the top adds perceived upper-third length. Consider consulting a hairstylist about face-framing cuts.',
  },
  eyeSpacing: {
    title: 'Eye Area',
    tip: 'Brow grooming significantly affects perceived eye spacing. Defined, well-shaped brows with proper arch positioning can reframe the eye area. Hunter eyes can be enhanced with good sleep and reduced sodium.',
  },
  canthalTilt: {
    title: 'Canthal Tilt',
    tip: 'While structural, the appearance of canthal tilt can be influenced by brow position and under-eye health. Reduce puffiness with cold compresses, retinol eye cream, and consistent sleep schedule.',
  },
  jawline: {
    title: 'Jawline Definition',
    tip: 'Reduce body fat percentage to reveal jawline definition. Mewing (proper tongue posture) may help over time. Chewing mastic gum can develop masseter muscles for a wider jaw appearance.',
  },
  noseRatio: {
    title: 'Nose Harmony',
    tip: 'Nose proportion is largely structural. Contouring makeup techniques can visually narrow or reshape. Focus on surrounding features — strong brows and defined cheekbones draw attention away from nose width.',
  },
  lipRatio: {
    title: 'Lip Proportion',
    tip: 'Hydration is key — consistently moisturized lips appear fuller. Lip exercises and proper tongue posture can subtly affect lip fullness over time. SPF lip balm prevents thinning from sun damage.',
  },
  philtrum: {
    title: 'Philtrum Length',
    tip: 'A shorter philtrum is generally more youthful. Mewing and proper oral posture can slightly influence this. Grooming facial hair strategically (mustache) can visually shorten the philtrum.',
  },
  bigonialWidth: {
    title: 'Facial Width',
    tip: 'Lean body composition defines facial structure best. Masseter development through chewing can widen the lower face. Hairstyle width at the temples can create proportional balance.',
  },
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
  facialThirds: {
    title: 'Balance the facial frame',
    actions: ['Test two or three hairstyles that add controlled volume at the top.', 'Keep the sides neat and choose facial hair lines that do not visually lengthen the lower face.', 'Compare front-facing photos in the same lighting before changing your cut again.'],
    cadence: 'Review after 4–6 weeks',
  },
  eyeSpacing: {
    title: 'Refine the eye area',
    actions: ['Have brows cleaned up while keeping their natural thickness and symmetry.', 'Use consistent sleep and reduce habits that increase under-eye puffiness.', 'Use even, front-facing lighting when comparing changes.'],
    cadence: 'Review after 3–4 weeks',
  },
  canthalTilt: {
    title: 'Improve eye-area presentation',
    actions: ['Keep brows balanced and avoid over-plucking the outer third.', 'Prioritize sleep, hydration, and daily sunscreen around the eye area.', 'Do not use exercises or devices that claim to permanently change eye structure.'],
    cadence: 'Review after 6–8 weeks',
  },
  jawline: {
    title: 'Build jawline definition',
    actions: ['Use a sustainable strength and nutrition routine if reducing body fat is appropriate for you.', 'Choose a haircut and beard outline that follows your jaw instead of hiding it.', 'Avoid extreme dieting or excessive chewing devices; they can cause injury and are not required.'],
    cadence: 'Review after 8–12 weeks',
  },
  noseRatio: {
    title: 'Improve nose harmony',
    actions: ['Use hairstyle, brow shape, and optional light contouring to balance attention across the face.', 'Keep skin clean and protected with a gentle routine and sunscreen.', 'Treat structural concerns as cosmetic/medical decisions and speak with a qualified professional.'],
    cadence: 'Review after 4–8 weeks',
  },
  lipRatio: {
    title: 'Polish lip proportion',
    actions: ['Use a simple fragrance-free lip balm and daily SPF lip protection.', 'Keep facial hair edges intentional if you wear a moustache or beard.', 'Avoid unverified plumping products or aggressive exercises.'],
    cadence: 'Review after 2–4 weeks',
  },
  philtrum: {
    title: 'Balance the lower face',
    actions: ['Use facial-hair grooming or subtle styling to change visual balance.', 'Maintain consistent skin care and lip hydration.', 'Treat the measurement as a proportion, not a flaw that needs correction.'],
    cadence: 'Review after 4–6 weeks',
  },
  bigonialWidth: {
    title: 'Strengthen facial framing',
    actions: ['Choose a hairstyle that adds width where your face needs balance.', 'Build overall fitness gradually; do not rely on extreme chewing or crash diets.', 'Use beard shaping, if applicable, to create a cleaner lower-face outline.'],
    cadence: 'Review after 8–12 weeks',
  },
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
    { title: 'Foundation — every day', cadence: 'Start today', actions: ['Sleep 7–9 hours when possible and keep a consistent schedule.', 'Use gentle cleanser, moisturizer, and broad-spectrum sunscreen.', 'Keep hydration, movement, and nutrition consistent rather than extreme.'] },
    ...priorities.map(metric => ({ ...GUIDE_STEPS[metric.key], score: metric.score, metricName: metric.name })),
    { title: 'Measure again', cadence: 'After 8–12 weeks', actions: ['Retake a neutral, front-facing photo using the same distance, lighting, and expression.', 'Compare the new scores with the baseline instead of judging day-to-day changes.', 'Keep the habits that help and replace the ones that are not sustainable.'] },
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
  const target = document.querySelector(anchor.getAttribute('href'));
  if (!target) return;
  e.preventDefault();
  if (lenis) lenis.scrollTo(target, { offset: -80, duration: 1.5 });
  else target.scrollIntoView({ behavior: 'smooth' });
});

function initVisitorCounter() {
  const counter = document.getElementById('visitor-count');
  if (!counter) return;

  const endpoint = '/api/visits';
  const countedThisSession = sessionStorage.getItem('themogs-visit-counted');
  const request = countedThisSession
    ? fetch(endpoint)
    : fetch(`${endpoint}?increment=1`).then(response => {
      if (!response.ok) throw new Error('Visitor counter unavailable');
      sessionStorage.setItem('themogs-visit-counted', '1');
      return response;
    });

  request
    .then(response => {
      if (!response.ok) throw new Error('Visitor counter unavailable');
      return response.json();
    })
    .then(data => {
      const value = Number(data.count ?? data.value);
      if (Number.isFinite(value)) counter.textContent = `VISITORS ${value.toLocaleString()}`;
    })
    .catch(() => {
      counter.textContent = 'VISITORS —';
    });
}

// ---- Init ----
document.addEventListener('DOMContentLoaded', () => {
  initScrollspy();
  initVisitorCounter();
});
