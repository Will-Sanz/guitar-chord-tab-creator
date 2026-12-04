import { REFERENCE_FINGERINGS, preparePixels, normalized, prediction, segmentSamples, tabText } from './browser-core.mjs';

const descriptions = new Map(), sessions = new Map();
function readMetadata(path = '/model.json') {
  if (!['/model.json','/studio-model.json'].includes(path)) throw Error('Unexpected model manifest');
  if (!descriptions.has(path)) descriptions.set(path, fetch(path).then(async response => {
    if (!response.ok) throw Error('The model description could not be loaded.');
    const m = await response.json();
    if (!Array.isArray(m.labels) || m.labels.at(-1) !== 'unknown' || new Set(m.labels).size !== m.labels.length ||
        !m.labels.slice(0,-1).every(label => Object.hasOwn(REFERENCE_FINGERINGS,label)) ||
        !/^[\w-]+\.onnx$/.test(m.file) || !/^[a-f0-9]{64}$/.test(m.onnx_sha256)) throw Error('Unexpected model description');
    return m;
  }).catch(error => { descriptions.delete(path); throw error; }));
  return descriptions.get(path);
}
async function session(path = '/model.json') {
  if (!sessions.has(path)) sessions.set(path, (async () => {
    const metadata = await readMetadata(path);
    const response = await fetch('/' + metadata.file);
    if (!response.ok) throw Error('The chord model could not be downloaded.');
    const bytes = await response.arrayBuffer();
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), x => x.toString(16).padStart(2, '0')).join('');
    if (hash !== metadata.onnx_sha256) throw Error('Model verification failed');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = location.origin + '/runtime/';
    ort.env.wasm.proxy = true;
    return { model: await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }), metadata };
  })().catch(error => { sessions.delete(path); throw error; }));
  return sessions.get(path);
}

// The upload workbench and the live player can use the same WASM session at once.
// Run their individual frames serially; neither caller queues an entire video.
let lastFrame = Promise.resolve();
function classifyFrame(runtime, rgba, width, height, withInput = false) {
  const pixels = preparePixels(rgba, width, height);
  const run = lastFrame.then(async () => {
    const tensor = new ort.Tensor('float32', normalized(pixels), [1, 3, 224, 224]);
    let outputs;
    try {
      outputs = await runtime.model.run({ input: tensor });
      const result = prediction(outputs.logits.data, runtime.metadata.labels);
      let sum = 0, squares = 0;
      for (let j = 0; j < rgba.length; j += 4) {
        const gray = .299 * rgba[j] + .587 * rgba[j + 1] + .114 * rgba[j + 2];
        sum += gray; squares += gray * gray;
      }
      const count = width * height;
      if (Math.sqrt(Math.max(0, squares / count - (sum / count) ** 2)) < 2) result.chord = 'unknown';
      if (withInput) result.input = pixels;
      return result;
    } finally {
      tensor.dispose();
      if (outputs) Object.values(outputs).forEach(value => value.dispose());
    }
  });
  lastFrame = run.catch(() => {});
  return run;
}

function waitFor(video, event, action) {
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => finish(Error('Video decoding timed out. Try an MP4 with H.264 video.')), 20000);
    const done = () => finish(), failed = () => finish(Error('This video could not be decoded. Try an MP4 with H.264 video.'));
    function finish(error) { clearTimeout(timeout); video.removeEventListener(event, done); video.removeEventListener('error', failed); error ? reject(error) : resolve(); }
    video.addEventListener(event, done, { once: true }); video.addEventListener('error', failed, { once: true });
    try { action(); } catch (error) { finish(error); }
  });
}

window.tabAPI = {
  async openLiveClassifier(path = '/model.json') {
    const runtime = await session(path);
    return (rgba, width, height) => classifyFrame(runtime, rgba, width, height, true);
  },
  config: async () => {
    const labels=(await readMetadata()).labels.slice(0,-1);
    return { labels, fingerings: REFERENCE_FINGERINGS, max_bytes:256*1024*1024 };
  },
  async analyze(file, roi, progress) {
    if (!file.size || file.size > 256 * 1024 * 1024 || roi.length !== 4 || !roi.every(Number.isFinite) || !(0 <= roi[0] && roi[0] < roi[2] && roi[2] <= 1 && 0 <= roi[1] && roi[1] < roi[3] && roi[3] <= 1)) throw Error('Invalid video or hand region');
    progress(0, 'Loading the chord model… Your video stays in this browser.');
    const runtime = await session(), { metadata } = runtime, started = performance.now();
    const video = document.createElement('video'), url = URL.createObjectURL(file);
    video.muted = true; video.playsInline = true; video.preload = 'auto';
    const canvas = document.createElement('canvas'), context = canvas.getContext('2d', { willReadFrequently: true });
    try {
      await waitFor(video, 'loadeddata', () => { video.src = url; video.load(); });
      const duration = video.duration, w = video.videoWidth, h = video.videoHeight;
      if (!Number.isFinite(duration) || duration <= 0 || duration > 600 || w * h > 16777216) throw Error('Choose a video up to 10 minutes and 16 megapixels per frame.');
      const x = Math.floor(roi[0] * w), y = Math.floor(roi[1] * h);
      canvas.width = Math.floor(roi[2] * w) - x; canvas.height = Math.floor(roi[3] * h) - y;
      if (!canvas.width || !canvas.height) throw Error('Select a larger hand region');
      const samples = [];
      for (let i = 0; i / 5 < duration; i++) {
        const seconds = i / 5;
        if (video.currentTime !== seconds) await waitFor(video, 'seeked', () => { video.currentTime = seconds; });
        context.drawImage(video, x, y, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
        const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
        const result = await classifyFrame(runtime, rgba, canvas.width, canvas.height);
        samples.push({ seconds, ...result });
        progress(Math.min(.99, (seconds + .2) / duration));
        await new Promise(resolve => setTimeout(resolve, 0));
      }
      return { duration, segments: segmentSamples(samples, duration, metadata.labels), samples, model: metadata, sample_hz: 5, roi, processing_seconds: (performance.now() - started) / 1000 };
    } finally { video.removeAttribute('src'); video.load(); URL.revokeObjectURL(url); canvas.width = canvas.height = 0; }
  },
  export: async (segments, duration, title) => new Blob([tabText(segments, duration, title)], { type: 'text/plain;charset=utf-8' })
};
require('./app.js');
