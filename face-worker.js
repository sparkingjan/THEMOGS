// Official MediaPipe Tasks Vision 1.2.0. Inference stays off the UI thread.
let modelPromise;
async function getModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      const { FaceLandmarker, FilesetResolver } = await import('./vendor/mediapipe/package/vision_bundle.mjs');
      const files = await FilesetResolver.forVisionTasks(new URL('./vendor/mediapipe/package/wasm', self.location.href).href);
      return FaceLandmarker.createFromOptions(files, {
        baseOptions: {
          modelAssetPath: new URL('./vendor/mediapipe/face_landmarker.task', self.location.href).href,
          delegate: 'CPU'
        },
        canvas: new OffscreenCanvas(1, 1),
        runningMode: 'IMAGE',
        numFaces: 2,
        minFaceDetectionConfidence: 0.6,
        minFacePresenceConfidence: 0.6,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: false
      });
    })().catch(error => { modelPromise = null; throw error; });
  }
  return modelPromise;
}
self.onmessage = async ({ data }) => {
  const { id, image } = data;
  let stage = 'loading';
  try {
    self.postMessage({ id, stage });
    const model = await getModel();
    stage = 'detecting';
    self.postMessage({ id, stage });
    const result = model.detect(image);
    self.postMessage({ id, faces: result.faceLandmarks });
  } catch (error) {
    self.postMessage({ id, error: stage === 'loading'
      ? 'The face model could not load. Reload the page and try again. Make sure the vendor model files are available.'
      : 'The face model could not process this image. Try another clear photo or an updated browser.', detail: String(error) });
  } finally { image?.close(); }
};
