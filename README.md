# THEMOGS

Static face-proportion explorer and practical grooming guide.

## Run locally

From this directory, run `node serve.cjs`, then open http://127.0.0.1:4173.
Set `PORT` to use a different port. No package installation is required.
Use HTTPS or localhost for webcam access.

## Checks

Run `node --check script.js` and `node --test regression.test.cjs`.
The regression suite uses a lightweight DOM mock and covers initialization on
both pages, file validation, camera readiness, reset/cancellation, no-face
handling, plan generation, landmark mapping, rotation consistency, and local links.

Browser verification on 2026-10-29 covered desktop and narrow layouts,
navigation to the guide and its sections, and upload → real face detection →
results and plan using a public OpenCV sample photo. No console errors were
reported in those flows. The detector was subsequently replaced with MediaPipe
Tasks Vision 1.2.0 and verified with a real public sample portrait. Live webcam
capture remains unverified with real hardware.

On 2026-10-31, all 16 regression tests passed. Browser testing confirmed that a
blank image produces a recoverable no-face error. A wide two-person composite
also returned no-face rather than inventing measurements; small faces remain a
limitation of the detector. Use a close, unobstructed portrait. Unit tests cover
explicit rejection when the model returns more than one face.
A close two-face composite was also tested in the browser and correctly showed
"More than one face detected" without generating scores. A valid portrait
successfully produced all 478 landmarks after earlier invalid-image attempts,
with no console errors. The test images were removed after verification.

## How analysis works

Photos are decoded and resized locally to a maximum dimension of 1600 pixels.
JPG, PNG, and WebP files up to 15 MB are accepted. MediaPipe Face Landmarker
detects a 478-point mesh; 68 selected anchors feed the existing measurements.
The official Tasks Vision 1.2.0 runtime and float16 model are bundled under
`vendor/mediapipe`, eliminating the broken external model fallback. Serve that
directory unchanged when deploying, including `.mjs`, `.wasm`, and `.task` files
with appropriate content types. `serve.cjs` handles those content types locally.
Inference runs on CPU in a dedicated worker, keeping the UI responsive.
Cancellation and the 45-second timeout terminate the worker; retry creates a
fresh one. Successful requests reuse the loaded model. Photos are not sent
to a server or saved by the app. Reloading clears the session.

Only model-detected landmarks produce results. Missing or invalid detections
show a recoverable error. A side photo is an optional session-only reference;
the current model does not measure true side-profile projection.

Scores use fixed, experimental reference ratios. They are not scientifically
validated attractiveness rankings or health assessments. The standard 68
landmarks do not include the hairline: vertical segment measurements must not
be interpreted as full anatomical facial thirds. Future potential cannot be
predicted from these photos.

The guide links to AAD, AAO, and NIDDK sources. The unused legacy visits.js
handler is retained, but the broken visitor-counter UI and its requests were
removed. This checkout has no hosting configuration; changes are local and
have not been published.
