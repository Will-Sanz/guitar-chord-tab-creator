import { preparePixels, REFERENCE_FINGERINGS } from './browser-core.mjs';

const examples = {
  E: {
    id: 'studio-e', name: 'E major', savedCall: 'E', credit: 'Andy Guitar · teaching footage',
    hash: '6769d1965f04dbda28b2c12198563d2524176875e433fbbe77027b59816a3684',
    // Reviewed fret/string regions in the 960 × 540 frame at 0.60 s. These are human annotations.
    marks: [[424, 180, 'A, fret 2'], [379, 228, 'D, fret 2'], [551, 239, 'G, fret 1']]
  },
  Em: {
    id: 'take-04', name: 'E minor', savedCall: 'A', credit: 'Will Sanz · team recording',
    hash: '72285b117538aece05c985d19c8db9d9d442b9fb6bfa4a1ed2fc38900a89817e',
    marks: [[702, 250, 'A, fret 2'], [690, 259, 'D, fret 2']]
  }
};
const sampleTime = 0.6;
const names = { C: 'C major', D: 'D major', E: 'E major', Em: 'E minor', G: 'G major',
  A: 'A major', Am: 'A minor', Dm: 'D minor', F: 'F major', Bm: 'B minor', unknown: 'Unsure' };
const steps = [
  { tab: 'Hand', title: 'Find the fretting hand.', body: 'Our marks identify the string and fret in this recorded grip. E major presses the G string at fret one. E minor leaves it open.' },
  { tab: 'Crop', title: 'See the model’s input.', body: 'We take the pixels inside the outlined box, resize them without stretching the neck, and pad the image to 224 × 224. MobileNetV2 reads this RGB image.' },
  { tab: 'Chord', title: 'Read the chord.', body: 'The classifier returns a chord name or “Unsure.” We look up a standard fingering for its answer. Switch recordings to see whether the answer matches the player.' }
];

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function waitForMedia(video, event, start) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(new Error('The frame took too long to load.')), 15000);
    const done = () => finish();
    const failed = () => finish(new Error('The recording could not be decoded.'));
    function finish(error) {
      clearTimeout(timer);
      video.removeEventListener(event, done);
      video.removeEventListener('error', failed);
      if (error) reject(error); else resolve();
    }
    video.addEventListener(event, done, { once: true });
    video.addEventListener('error', failed, { once: true });
    try { start(); } catch (error) { finish(error); }
  });
}

async function readFrame(example, manifest) {
  const clip = [...manifest.studioClips, ...manifest.clips].find(item => item.id === example.id);
  if (!clip || clip.mediaSha256 !== example.hash) throw new Error('The annotated recording has changed.');
  const area = clip.roi || manifest.model.roi;
  if (!Array.isArray(area) || area.length !== 4 || !area.every(n => Number.isFinite(n) && n >= 0 && n <= 1) ||
      area[0] >= area[2] || area[1] >= area[3]) throw new Error('Invalid crop.');
  const response = await fetch('/demo-media/' + example.id + '.mp4');
  if (!response.ok) throw new Error('The recording could not be loaded.');
  const url = URL.createObjectURL(await response.blob());
  const video = element('video');
  video.playsInline = true;
  video.muted = true;
  video.preload = 'auto';
  try {
    await waitForMedia(video, 'loadedmetadata', () => { video.src = url; video.load(); });
    await waitForMedia(video, 'seeked', () => { video.currentTime = sampleTime; });
    const width = video.videoWidth, height = video.videoHeight;
    if (!width || !height || Math.abs(width / height - 16 / 9) > .01) throw new Error('Unexpected recording dimensions.');
    const full = element('canvas');
    full.width = width; full.height = height;
    const ctx = full.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(video, 0, 0, width, height);
    const x = Math.floor(width * area[0]), y = Math.floor(height * area[1]);
    const w = Math.floor(width * area[2]) - x, h = Math.floor(height * area[3]) - y;
    const crop = ctx.getImageData(x, y, w, h);
    return { full, crop, input: preparePixels(crop.data, w, h), area };
  } finally {
    video.removeAttribute('src'); video.load();
    URL.revokeObjectURL(url);
  }
}

function drawInput(canvas, rgb) {
  const ctx = canvas.getContext('2d');
  const field = ctx.createImageData(224, 224);
  for (let src = 0, dst = 0; src < rgb.length; src += 3, dst += 4) {
    field.data[dst] = rgb[src]; field.data[dst + 1] = rgb[src + 1]; field.data[dst + 2] = rgb[src + 2]; field.data[dst + 3] = 255;
  }
  ctx.putImageData(field, 0, 0);
}

function drawReference(node, chord, frets = REFERENCE_FINGERINGS[chord]) {
  node.replaceChildren();
  if (!frets) { node.append(element('p', 'fp-no-shape', 'No reference shape')); return; }
  const labels = ['E', 'A', 'D', 'G', 'B', 'e'];
  const board = element('div', 'fp-board');
  board.style.setProperty('--frets', Math.max(3, ...[...frets].map(Number).filter(Number.isFinite)));
  board.setAttribute('aria-hidden', 'true');
  for (const [i, fret] of [...frets].entries()) {
    const string = element('div', 'fp-string');
    string.append(element('span', 'fp-open', fret === '0' ? '○' : fret === 'x' ? '×' : ''));
    if (/^[1-4]$/.test(fret)) {
      const dot = element('span', 'fp-fret-dot');
      dot.style.setProperty('--fret', fret);
      string.append(dot);
    }
    string.append(element('span', 'fp-string-name', labels[i]));
    board.append(string);
  }
  const description = [...frets].map((f, i) => labels[i] + ' ' + (f === '0' ? 'open' : f === 'x' ? 'muted' : 'fret ' + f)).join(', ');
  const accessible = element('span', 'fp-sr', description + ', low to high.');
  node.append(board, accessible);
}

function buildProcess(root) {
  const layout = element('div', 'fp-layout');
  layout.innerHTML = `<div class="fp-stage" data-step="0">
    <div class="fp-toolbar"><span class="fp-tool-label">Compare a grip</span><div class="fp-picker" role="group" aria-label="Choose a recorded chord">
      <button type="button" data-example="E" aria-pressed="true">E major</button><button type="button" data-example="Em" aria-pressed="false">E minor</button>
    </div></div>
    <div class="fp-scene">
      <div class="fp-source"><img class="fp-poster" alt="" src="/demo-media/studio-e.jpg" loading="lazy"><canvas class="fp-frame" width="960" height="540" hidden></canvas>
        <div class="fp-roi" hidden><span>Crop</span></div><div class="fp-marks" aria-hidden="true"></div></div>
      <div class="fp-field"><canvas class="fp-pixels" width="224" height="224" role="img" aria-label="Exact square RGB image supplied to the classifier"></canvas><span>224 × 224 RGB</span></div>
      <div class="fp-readout"><p class="fp-readout-label">Model call</p><strong class="fp-call">…</strong><div class="fp-reference"></div><span class="fp-shape-label">Reference fingering</span></div>
    </div>
    <div class="fp-caption"><div><strong class="fp-caption-title"></strong><p class="fp-caption-detail"></p></div><span class="fp-time">0.60 s</span></div>
    <div class="fp-tabs" role="group" aria-label="Explore model steps"></div>
  </div><ol class="fp-story" aria-label="How chord recognition works"></ol>`;
  root.append(layout);
  const q = selector => layout.querySelector(selector);
  const stage = q('.fp-stage'), story = q('.fp-story'), tabs = q('.fp-tabs');
  const frame = q('.fp-frame'), poster = q('.fp-poster'), region = q('.fp-roi'), marks = q('.fp-marks');
  const field = q('.fp-field'), readout = q('.fp-readout'), source = q('.fp-source');
  const buttons = [], chapters = [];
  let step = 0, exampleKey = 'E', active = false, request = 0, hasFrame = false;
  let outcome = null, origin = '', frameError = false, manifestRequest, modelRequest;
  const cache = new Map();
  const trackable = matchMedia('(min-width: 800px) and (min-height: 560px), (max-width: 799px) and (min-height: 700px)');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const credit = element('p', 'fp-credit');
  root.append(credit);

  function caption() {
    const example = examples[exampleKey];
    let title, description;
    if (step === 0) {
      title = example.name + ' · recorded grip';
      description = hasFrame ? 'Marked by hand · ' + example.marks.map(mark => mark[2]).join(' / ') :
        frameError ? 'Showing the recording poster. The annotated video frame is unavailable.' : 'Opening the annotated frame…';
    } else if (step === 1) {
      title = 'The selected image region';
      description = hasFrame ? 'The box on the recording is the source of these square input pixels.' :
        frameError ? 'The original video is needed to show the exact crop.' : 'Preparing the RGB crop…';
    } else {
      title = outcome ? origin + ' · ' + (names[outcome] || outcome) : 'Reading the frame…';
      description = !outcome ? 'Fetching the model result.' : outcome === exampleKey
        ? 'The prediction matches the recorded ' + example.name + '.'
        : 'The recording is ' + example.name + '. ' + (outcome === 'unknown' ? 'The model abstained.' : 'The diagram shows the model’s ' + (names[outcome] || outcome) + ' answer.');
    }
    q('.fp-caption-title').textContent = title;
    q('.fp-caption-detail').textContent = description;
  }

  function selectStep(index, manual = false) {
    step = index; stage.dataset.step = String(index);
    q('.fp-caption').setAttribute('aria-live', manual ? 'polite' : 'off');
    q('.fp-caption').setAttribute('aria-atomic', 'true');
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
    chapters.forEach((chapter, i) => chapter.classList.toggle('fp-current', i === index));
    source.setAttribute('aria-hidden', String(index === 2));
    field.setAttribute('aria-hidden', String(index === 0));
    readout.setAttribute('aria-hidden', String(index !== 2));
    caption();
  }
  for (const [i, item] of steps.entries()) {
    const button = element('button', 'fp-tab', item.tab);
    button.type = 'button'; button.addEventListener('click', () => selectStep(i, true));
    tabs.append(button); buttons.push(button);
    const chapter = element('li', 'fp-chapter');
    chapter.append(element('h3', '', item.title), element('p', '', item.body));
    story.append(chapter); chapters.push(chapter);
  }
  tabs.addEventListener('keydown', event => {
    const i = buttons.indexOf(event.target);
    const next = { ArrowRight: (i + 1) % 3, ArrowLeft: (i + 2) % 3, Home: 0, End: 2 }[event.key];
    if (i < 0 || next === undefined) return;
    event.preventDefault(); selectStep(next, true); buttons[next].focus();
  });

  function showCredit(example) {
    credit.textContent = example.credit;
    if (exampleKey === 'E') {
      credit.append(' · Cropped and muted from ');
      const link = element('a', '', 'First 7 Chords To Learn on Guitar');
      link.href = 'https://www.youtube.com/watch?v=R_qmvyUDvEc&t=88s';
      const license = element('a', '', 'Creative Commons attribution');
      license.href = 'https://support.google.com/youtube/answer/2797468?hl=en';
      credit.append(link, ' · ', license);
    }
  }
  function showAnswer(chord, label) {
    outcome = chord; origin = label;
    q('.fp-call').textContent = names[chord] || chord;
    q('.fp-readout-label').textContent = label;
    drawReference(q('.fp-reference'), chord);
    q('.fp-shape-label').hidden = !REFERENCE_FINGERINGS[chord];
    caption();
  }
  async function choose(key) {
    exampleKey = key;
    const example = examples[key], id = ++request;
    hasFrame = false; frameError = false; marks.replaceChildren(); region.hidden = true;
    stage.classList.remove('fp-has-frame');
    frame.hidden = true; poster.hidden = false; poster.src = '/demo-media/' + example.id + '.jpg';
    poster.alt = example.name + ' recording, showing the fretting hand and guitar neck.';
    q('.fp-pixels').getContext('2d').clearRect(0, 0, 224, 224);
    layout.querySelectorAll('[data-example]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.example === key)));
    showCredit(example);
    // The published nine-chord ONNX was replayed on the same 0.60 s frame for this offline fallback.
    showAnswer(example.savedCall, 'Saved nine-chord call');
    try {
      manifestRequest ||= fetch('/demo-media/manifest.json').then(async res => {
        if (!res.ok) throw new Error('Missing recordings'); return res.json();
      }).catch(err => { manifestRequest = null; throw err; });
      if (!cache.has(key)) cache.set(key, manifestRequest.then(m => readFrame(example, m)).catch(err => { cache.delete(key); throw err; }));
      const data = await cache.get(key);
      if (request !== id) return;
      frame.getContext('2d').drawImage(data.full, 0, 0, frame.width, frame.height);
      frame.setAttribute('role', 'img');
      frame.setAttribute('aria-label', example.name + ' at 0.60 seconds with a hand-reviewed crop and fret locations.');
      frame.hidden = false; poster.hidden = true;
      const [x, y, right, bottom] = data.area;
      Object.assign(region.style, { left: x * 100 + '%', top: y * 100 + '%', width: (right - x) * 100 + '%', height: (bottom - y) * 100 + '%' });
      region.hidden = false;
      for (const [px, py, label] of example.marks) {
        const pin = element('i', 'fp-pin');
        pin.style.left = px / 960 * 100 + '%'; pin.style.top = py / 540 * 100 + '%'; pin.title = label; marks.append(pin);
      }
      hasFrame = true; stage.classList.add('fp-has-frame');
      drawInput(q('.fp-pixels'), data.input); caption();
      if (!window.tabAPI?.openLiveClassifier) return;
      modelRequest ||= window.tabAPI.openLiveClassifier(document.querySelector('#live-studio')?.dataset.modelManifest || '/model.json')
        .catch(err => { modelRequest = null; throw err; });
      const classify = await modelRequest;
      if (request !== id) return;
      const answer = await classify(data.crop.data, data.crop.width, data.crop.height);
      if (request === id && Object.hasOwn(names, answer.chord)) showAnswer(answer.chord, 'Browser model call');
    } catch {
      if (request === id) { frameError = !hasFrame; caption(); }
    }
  }
  layout.querySelectorAll('[data-example]').forEach(button => button.addEventListener('click', () => {
    if (!active || button.dataset.example !== exampleKey || frameError) {
      q('.fp-caption').setAttribute('aria-live', 'polite');
      active = true; choose(button.dataset.example);
    }
  }));
  selectStep(0);
  showCredit(examples.E);
  let ticking = false, onScreen = false;
  function followReading() {
    ticking = false;
    if (!onScreen || !trackable.matches || reduced.matches) return;
    const line = innerWidth >= 800 ? innerHeight * .53 : Math.max(innerHeight * .68, stage.getBoundingClientRect().bottom + 30);
    let next = 0;
    for (let i = 1; i < chapters.length; i++) if (chapters[i].getBoundingClientRect().top <= line) next = i;
    if (next !== step) selectStep(next);
  }
  function schedule() {
    if (onScreen && !ticking) { ticking = true; requestAnimationFrame(followReading); }
  }
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      onScreen = entries[0].isIntersecting;
      if (onScreen && !active) { active = true; choose(exampleKey); }
      schedule();
    }, { rootMargin: '120px 0px' });
    observer.observe(root);
  } else { active = true; onScreen = true; choose(exampleKey); }
  addEventListener('scroll', schedule, { passive: true });
  addEventListener('resize', schedule, { passive: true });
}

function buildGripChange(root) {
  // This physical clip begins 15 seconds into the performance. Its native clock starts at zero.
  // In this recording Andy frets both treble strings on G, then leaves both open on Em.
  const release = 2.28, nextHold = 3.88, length = 6.7;
  const section = element('section', 'fp-change');
  section.id = 'grip-change';
  section.setAttribute('aria-labelledby', 'fp-change-heading');
  section.innerHTML = `<div class="fp-change-heading"><h3 id="fp-change-heading">Watch the grip change.</h3>
    <p>Follow Andy’s hand from G major to E minor. We marked the frets in this recording by hand. The diagram clears as he lifts his fingers.</p></div>
    <div class="fp-change-player">
      <div class="fp-change-pair">
        <div class="fp-change-view"><video muted playsinline preload="metadata" poster="/demo-media/performance-grip.jpg" aria-label="Continuous close-up of Andy changing from G major to E minor"></video></div>
        <div class="fp-change-diagram"><span class="fp-change-label">Hand-reviewed fingering</span>
          <strong class="fp-change-grip" role="status" aria-live="polite" aria-atomic="true">G to Em</strong>
          <div class="fp-change-frets fp-reference"></div><span class="fp-change-notes">Low E to high e</span></div>
      </div>
      <div class="fp-change-controls">
        <button class="fp-change-play" type="button" aria-pressed="false">Play grip change</button>
        <label class="fp-sr" for="fp-change-seek">Seek within the grip change</label>
        <input id="fp-change-seek" type="range" min="0" max="6.7" step="0.01" value="0" disabled>
        <span class="fp-change-clock" aria-hidden="true">0.0 / 6.7 s</span>
      </div><p class="fp-change-error" role="status" hidden></p>
    </div>
    <p class="fp-change-credit">Silent close-up from Andy Guitar’s <a href="https://www.youtube.com/watch?v=R_qmvyUDvEc&amp;t=718s">First 7 Chords To Learn on Guitar</a> · <a href="https://support.google.com/youtube/answer/2797468?hl=en">CC BY</a>. The live tab above shows the classifier’s own reading.</p>`;
  root.append(section);
  const q = selector => section.querySelector(selector);
  const video = q('video'), button = q('.fp-change-play'), seek = q('#fp-change-seek');
  const grip = q('.fp-change-grip'), diagram = q('.fp-change-frets'), notes = q('.fp-change-notes');
  const clock = q('.fp-change-clock'), error = q('.fp-change-error');
  video.muted = true; video.playsInline = true;
  let starting = false, finished = false, callback, shown;

  function render(time) {
    const t = Math.min(length, Math.max(0, time));
    const elapsed = Math.round(t * 100) / 100;
    seek.value = String(elapsed);
    seek.setAttribute('aria-valuetext', elapsed.toFixed(1) + ' of ' + length + ' seconds');
    clock.textContent = elapsed.toFixed(1) + ' / ' + length + ' s';
    const chord = t < release ? 'G' : t < nextHold ? null : 'Em';
    if (shown === chord) return;
    shown = chord;
    grip.textContent = chord ? names[chord] : 'Changing grip';
    const frets = chord === 'G' ? '320033' : '022000';
    notes.textContent = chord ? 'Low E to high e · ' + [...frets].join(' ') : 'Between the two reviewed holds';
    if (chord) drawReference(diagram, chord, frets);
    else diagram.replaceChildren();
  }

  function controls() {
    const playing = !video.paused && !finished;
    button.disabled = starting;
    button.textContent = starting ? 'Opening clip…' : playing ? 'Pause grip change' :
      finished ? 'Replay grip change' : video.currentTime > .02 ? 'Resume grip change' : 'Play grip change';
    button.setAttribute('aria-pressed', String(playing));
  }
  function stopClock() {
    if (callback == null) return;
    if (typeof video.cancelVideoFrameCallback === 'function') video.cancelVideoFrameCallback(callback);
    else cancelAnimationFrame(callback);
    callback = undefined;
  }
  function finish(seekToEnd = false) {
    if (finished) return;
    finished = true; stopClock(); video.pause();
    if (seekToEnd && video.currentTime < length) video.currentTime = length;
    render(length); controls();
  }
  function sample(_, metadata) {
    callback = undefined;
    if (video.paused || finished) return;
    const time = metadata?.mediaTime ?? video.currentTime;
    render(time); schedule();
  }
  function schedule() {
    if (callback != null || video.paused || finished) return;
    callback = typeof video.requestVideoFrameCallback === 'function' ? video.requestVideoFrameCallback(sample) : requestAnimationFrame(sample);
  }
  button.addEventListener('click', async () => {
    if (starting) return;
    if (!video.paused) { video.pause(); return; }
    starting = true; controls();
    try {
      if (video.error) video.load();
      if (finished || video.ended) {
        finished = false; video.currentTime = 0; render(0);
      }
      await video.play(); error.hidden = true; schedule();
    } catch {
      error.hidden = false;
      error.textContent = 'The close-up could not play. Press the play button to try again.';
    } finally { starting = false; controls(); }
  });
  seek.addEventListener('input', () => {
    if (seek.disabled) return;
    const time = Number(seek.value);
    if (time >= length) { finish(true); return; }
    finished = false; video.currentTime = time; controls();
  });
  video.addEventListener('loadedmetadata', () => { seek.disabled = false; });
  video.addEventListener('play', () => { controls(); schedule(); });
  video.addEventListener('pause', () => { stopClock(); controls(); });
  video.addEventListener('ended', () => finish());
  video.addEventListener('seeked', () => { render(video.currentTime); controls(); });
  video.addEventListener('timeupdate', () => {
    if (!finished && !video.seeking && (video.paused || typeof video.requestVideoFrameCallback !== 'function')) render(video.currentTime);
  });
  render(0);
  video.src = '/demo-media/performance-grip.mp4';
}

const host = document.querySelector('#how-it-works');
if (host) { buildProcess(host); buildGripChange(host); }
