import { preparePixels, REFERENCE_FINGERINGS } from './browser-core.mjs';

const examples = {
  E: {
    id: 'studio-e', name: 'E major', savedCall: 'E', credit: 'Andy Guitar · teaching footage',
    time: .6, grip: 'E major presses fret 2 on the A and D strings and fret 1 on the G string.',
    hash: 'f968b6ce602f677065eab44f91acbc07bd60b7f818e232d7a0861876f202d963',
    // Reviewed fret/string regions in the 960 × 540 frame at 0.60 s. These are human annotations.
    marks: [[424, 180, 'A, fret 2'], [379, 228, 'D, fret 2'], [551, 239, 'G, fret 1']]
  },
  Em: {
    id: 'take-04', name: 'E minor', savedCall: 'A', credit: 'Will Sanz · team recording',
    time: .6, grip: 'E minor keeps fret 2 on the A and D strings and leaves the G string open.',
    hash: '72285b117538aece05c985d19c8db9d9d442b9fb6bfa4a1ed2fc38900a89817e',
    marks: [[702, 250, 'A, fret 2'], [690, 259, 'D, fret 2']]
  },
  Am: {
    id: 'take-05', name: 'A minor', savedCall: 'Am', credit: 'Will Sanz · team recording',
    time: .5, grip: 'A minor presses fret 2 on the D and G strings and fret 1 on the B string.',
    hash: 'a10d466964d1f6ed269f0c43fbc9dde6e598de67b18780acfafd6424166cfbb9'
  }
};
const names = { C: 'C major', D: 'D major', E: 'E major', Em: 'E minor', G: 'G major',
  A: 'A major', Am: 'A minor', Dm: 'D minor', F: 'F major', Bm: 'B minor', unknown: 'Unsure' };
const examplesInOrder = Object.keys(examples);
const steps = [
  { label: 'Hand', title: 'Start with the fretting hand.' },
  { label: 'Model crop', title: 'Keep the hand and first frets.' },
  { label: 'Chord call', title: 'Turn the chord into a shape.' }
];
const readingTime = 6500;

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
    await waitForMedia(video, 'seeked', () => { video.currentTime = example.time; });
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

function drawReference(node, chord) {
  const frets = REFERENCE_FINGERINGS[chord];
  if (!frets) {
    node.replaceChildren(element('p', 'fp-no-shape', 'No fingering for an unsure call.'));
    return;
  }

  const tuning = ['E', 'A', 'D', 'G', 'B', 'e'];
  const board = element('div', 'fp-board');
  const strings = element('div', 'fp-strings');
  board.setAttribute('aria-hidden', 'true');

  for (const fret of [1, 2, 3, 4]) {
    const number = element('span', 'fp-fret-number', String(fret));
    number.style.setProperty('--fret', fret);
    board.append(number);
  }
  for (const [i, fret] of [...frets].entries()) {
    const string = element('div', 'fp-string');
    string.style.setProperty('--gauge', (2.3 - i * .26) + 'px');
    string.append(element('span', 'fp-open', fret === '0' ? '○' : fret === 'x' ? '×' : ''));
    if (/^[1-4]$/.test(fret)) {
      const dot = element('span', 'fp-fret-dot');
      dot.style.setProperty('--fret', fret);
      string.append(dot);
    }
    string.append(element('span', 'fp-string-name', tuning[i]));
    strings.append(string);
  }
  board.append(strings);
  const description = [...frets].map((fret, i) =>
    tuning[i] + ' ' + (fret === '0' ? 'open' : fret === 'x' ? 'muted' : 'fret ' + fret)).join(', ');
  node.replaceChildren(board, element('span', 'fp-sr', description + ', low to high.'));
}

function buildProcess(root) {
  const stage = element('div', 'fp-stage');
  stage.innerHTML = `<div class="fp-toolbar">
    <button class="fp-play" type="button"></button>
    <div class="fp-picker" role="group" aria-label="Choose a recorded chord"></div>
  </div>
  <div class="fp-columns" aria-live="off">
    <figure class="fp-media">
      <figcaption class="fp-kicker fp-media-label"></figcaption>
      <div class="fp-screen">
        <div class="fp-source">
          <img class="fp-poster" alt="" loading="lazy" width="960" height="540">
          <canvas class="fp-frame" width="960" height="540" role="img" hidden></canvas>
          <div class="fp-roi" hidden><span aria-hidden="true">Model input region</span></div>
          <div class="fp-marks" aria-hidden="true"></div>
        </div>
        <div class="fp-field" hidden>
          <canvas class="fp-pixels" width="224" height="224" role="img" aria-label="The model’s 224 by 224 RGB input"></canvas>
        </div>
      </div>
      <p class="fp-media-note"></p>
    </figure>
    <figure class="fp-diagram">
      <figcaption class="fp-kicker fp-diagram-label"></figcaption>
      <strong class="fp-grip"></strong>
      <div class="fp-reference"></div>
      <span class="fp-legend" aria-hidden="true">○ Open &nbsp; × Muted</span>
    </figure>
    <div class="fp-copy">
      <p class="fp-kicker fp-step"></p>
      <h3 class="fp-title"></h3>
      <p class="fp-description"></p>
      <p class="fp-call"></p>
      <p class="fp-credit"></p>
    </div>
  </div>
  <div class="fp-tabs" role="group" aria-label="Choose a recognition step"></div>
  <p class="fp-sr" role="status"></p>`;
  root.append(stage);
  const q = selector => stage.querySelector(selector);
  const frame = q('.fp-frame'), poster = q('.fp-poster'), region = q('.fp-roi'), marks = q('.fp-marks');
  const source = q('.fp-source'), field = q('.fp-field'), play = q('.fp-play');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const states = new Map();
  let step = 0, exampleIndex = 0;
  let automatic = !reducedMotion.matches, onScreen = false, hovering = false, focused = false;
  let timer, manifestRequest;

  const activeKey = () => examplesInOrder[exampleIndex];

  const exampleButtons = examplesInOrder.map((key, index) => {
    const button = element('button', 'fp-key', examples[key].name);
    button.type = 'button';
    button.dataset.example = key;
    button.addEventListener('click', () => showManually(index, step));
    q('.fp-picker').append(button);
    return button;
  });
  const stepButtons = steps.map(({label}, index) => {
    const button = element('button', 'fp-tab', label);
    button.type = 'button';
    button.addEventListener('click', () => showManually(exampleIndex, index));
    q('.fp-tabs').append(button);
    return button;
  });

  for (const [group, buttons] of [[q('.fp-picker'), exampleButtons], [q('.fp-tabs'), stepButtons]]) {
    group.addEventListener('keydown', event => {
      const index = buttons.indexOf(event.target);
      const next = {
        ArrowRight: (index + 1) % buttons.length,
        ArrowLeft: (index + buttons.length - 1) % buttons.length,
        Home: 0,
        End: buttons.length - 1
      }[event.key];
      if (index < 0 || next === undefined) return;
      event.preventDefault();
      buttons[next].focus();
      buttons[next].click();
    });
  }

  function showMedia(key, state) {
    const example = examples[key];
    const timestamp = example.time.toFixed(2) + ' s';
    const data = state?.data;
    const showCrop = Boolean(data && step === 1);
    field.hidden = !showCrop;
    source.hidden = showCrop;
    q('.fp-media-label').textContent = showCrop ? '224 × 224 RGB crop' : 'Source frame';
    poster.hidden = Boolean(data);
    frame.hidden = !data;
    region.hidden = !data;
    marks.replaceChildren();
    if (!data) {
      poster.src = '/demo-media/' + example.id + '.jpg';
      poster.alt = 'Recording preview: ' + example.name;
      q('.fp-media-note').textContent = state?.failed
        ? 'Recording preview. The model crop is unavailable.'
        : 'Opening the ' + timestamp + ' frame…';
      return;
    }

    if (showCrop) drawInput(q('.fp-pixels'), data.input);
    else {
      frame.getContext('2d').drawImage(data.full, 0, 0, frame.width, frame.height);
      frame.setAttribute('aria-label', example.name + ' at ' + timestamp + ', with the input region outlined.');
      const [x, y, right, bottom] = data.area;
      Object.assign(region.style, {
        left: x * 100 + '%', top: y * 100 + '%',
        width: (right - x) * 100 + '%', height: (bottom - y) * 100 + '%'
      });
      for (const [px, py, label] of step === 0 ? example.marks || [] : []) {
        const pin = element('i', 'fp-pin');
        pin.style.left = px / 960 * 100 + '%';
        pin.style.top = py / 540 * 100 + '%';
        pin.title = label;
        marks.append(pin);
      }
    }
    q('.fp-media-note').textContent = showCrop
      ? 'Resized and padded to preserve the shape.'
      : step === 0 && example.marks
        ? timestamp + ' · Dots mark hand-reviewed positions.'
        : timestamp + ' · Box shows the selected region.';
  }

  function showExplanation(key, state) {
    const example = examples[key];
    const answer = state?.answer || example.savedCall;
    const diagram = step === 2 ? answer : key;
    q('.fp-step').textContent = steps[step].label;
    q('.fp-title').textContent = steps[step].title;
    q('.fp-diagram-label').textContent = step === 2 ? 'Model’s reference fingering' : 'Played chord reference';
    q('.fp-grip').textContent = names[diagram];
    q('.fp-legend').hidden = diagram === 'unknown';
    drawReference(q('.fp-reference'), diagram);

    const descriptions = [
      example.grip,
      'We crop around the hand and neck, then resize the pixels into a square. MobileNetV2 reads that image.',
      'The model predicts a chord name. The fretboard shows the standard fingering for its answer.'
    ];
    q('.fp-description').textContent = descriptions[step];
    const call = q('.fp-call');
    call.hidden = step !== 2;
    if (step === 2) {
      const label = state?.live ? 'Browser call' : 'Saved call';
      call.replaceChildren(element('strong', '', label + ': ' + names[answer] + '. '),
        document.createTextNode(answer === key ? 'Matches the played ' + example.name + '.'
          : 'The player held ' + example.name + '.'));
    }

  }

  function showCredit(key) {
    const credit = q('.fp-credit');
    if (credit.dataset.example === key) return;
    credit.dataset.example = key;
    const example = examples[key];
    credit.textContent = example.credit;
    if (key === 'E') {
      const link = element('a', '', 'Original clip');
      link.href = 'https://www.youtube.com/watch?v=R_qmvyUDvEc&t=88s';
      const license = element('a', '', 'CC BY');
      license.href = 'https://support.google.com/youtube/answer/2797468?hl=en';
      credit.append(' · ', link, ' · ', license);
    }
  }

  function render() {
    const key = activeKey();
    const state = states.get(key);
    stage.dataset.step = String(step);
    stage.dataset.example = key;
    exampleButtons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === exampleIndex)));
    stepButtons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === step)));
    showMedia(key, state);
    showExplanation(key, state);
    showCredit(key);
  }

  async function loadExample(key) {
    if (states.has(key)) return;

    const example = examples[key];
    const state = {};
    states.set(key, state);
    try {
      manifestRequest ||= fetch('/demo-media/manifest.json').then(response => {
        if (!response.ok) throw new Error('Missing recordings');
        return response.json();
      }).catch(error => { manifestRequest = undefined; throw error; });
      state.data = await readFrame(example, await manifestRequest);
      if (key === activeKey()) showMedia(key, state);
      if (!window.tabAPI?.openLiveClassifier) return;
      const classify = await window.tabAPI.openLiveClassifier('/model.json');
      const { crop } = state.data;
      const answer = await classify(crop.data, crop.width, crop.height);
      if (!Object.hasOwn(names, answer.chord)) return;
      state.answer = answer.chord;
      state.live = true;
      if (key === activeKey() && step === 2) showExplanation(key, state);
    } catch {
      if (!state.data) state.failed = true;
      if (key === activeKey()) showMedia(key, state);
    }
  }

  function schedule() {
    clearTimeout(timer);
    play.textContent = automatic ? 'Pause walkthrough' : 'Play walkthrough';
    if (!automatic || !onScreen || hovering || focused || document.hidden) return;

    timer = setTimeout(() => {
      step = (step + 1) % steps.length;
      if (step === 0) exampleIndex = (exampleIndex + 1) % examplesInOrder.length;
      render();
      loadExample(activeKey());
      schedule();
    }, readingTime);
  }

  function showManually(index, selectedStep) {
    automatic = false;
    exampleIndex = index;
    step = selectedStep;
    const key = activeKey();
    if (states.get(key)?.failed) states.delete(key);
    render();
    loadExample(key);
    q('[role="status"]').textContent = examples[key].name + ' · ' + steps[step].label;
    schedule();
  }

  play.addEventListener('click', () => {
    automatic = !automatic;
    if (automatic) {
      hovering = false;
      focused = false;
    }
    schedule();
  });
  stage.addEventListener('pointerenter', event => {
    if (event.pointerType === 'mouse') { hovering = true; schedule(); }
  });
  stage.addEventListener('pointerleave', event => {
    if (event.pointerType === 'mouse') { hovering = false; schedule(); }
  });
  stage.addEventListener('focusin', () => { focused = true; schedule(); });
  stage.addEventListener('focusout', event => {
    if (!stage.contains(event.relatedTarget)) { focused = false; schedule(); }
  });
  reducedMotion.addEventListener('change', event => {
    if (event.matches) automatic = false;
    schedule();
  });
  document.addEventListener('visibilitychange', schedule);

  render();
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => {
      onScreen = entry.intersectionRatio >= .15;
      if (onScreen) loadExample(activeKey());
      schedule();
    }, { threshold: .15 });
    observer.observe(stage);
  } else {
    onScreen = true;
    loadExample(activeKey());
  }
  schedule();
}

const host = document.querySelector('#how-it-works');
if (host) buildProcess(host);
