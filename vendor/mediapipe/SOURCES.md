# Bundled detector assets

- Runtime: `@mediapipe/tasks-vision` version **1.2.0** from the official npm registry:
  https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-1.2.0.tgz
- Package metadata and upstream README are retained under `package/`.
- Model: Google's Face Landmarker float16 bundle, version **1**:
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- Documentation:
  https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/web_js

Unused CommonJS, classic script bundle, sourcemaps, and module-worker WASM
variants were omitted. Both SIMD and non-SIMD classic-worker runtimes are
retained. The npm package declares Apache-2.0 licensing.

This is a practical browser-local choice, not a claim of benchmark superiority
over every face-analysis model. More landmarks do not validate attractiveness
scores or make a single photo a reliable measurement of true 3D proportions.
