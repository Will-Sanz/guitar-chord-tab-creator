import { REFERENCE_FINGERINGS, segmentSamples, tabText } from './browser-core.mjs';

const period = 0.2;
const labels = [...Object.keys(REFERENCE_FINGERINGS), 'unknown'];
const knownName = chord => chord === 'unknown' ? 'Unknown' : chord;
const seconds = time => Number(time).toFixed(2) + ' s';
const bucket = time => Math.floor(time / period + 0.00001);

function staff(events) {
  if (!events.length) return ['e', 'B', 'G', 'D', 'A', 'E'].map(s => s + ' |————|').join('\n');
  const cell = text => String(text).padStart(5).padEnd(7);
  const lines = [
    '   ' + events.map(event => cell(event.start.toFixed(1) + 's')).join(''),
    '   ' + events.map(event => cell(event.chord === 'unknown' ? '?' : event.chord)).join('')
  ];
  ['e', 'B', 'G', 'D', 'A', 'E'].forEach((s, i) => {
    lines.push(s + ' |' + events.map(event => {
      const fret = REFERENCE_FINGERINGS[event.chord]?.[5 - i] ?? '?';
      return '---' + fret + '---';
    }).join('') + '|');
  });
  return lines.join('\n');
}

function setButton(button, text) {
  const label = button.querySelector('[data-label]');
  if (label) label.textContent = text;
  else if (!button.children.length) button.textContent = text;
  else {
    const node = [...button.childNodes].find(n => n.nodeType === 3 && n.textContent.trim());
    if (node) node.textContent = text;
  }
  button.setAttribute('aria-label', text);
}

function waitForMedia(video, name, action) {
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => finish(new Error('The recording took too long to load.')), 20000);
    const done = () => finish();
    const failed = () => finish(new Error('The recording could not be decoded.'));
    function finish(error) {
      clearTimeout(timeout);
      video.removeEventListener(name, done);
      video.removeEventListener('error', failed);
      if (error) reject(error); else resolve();
    }
    video.addEventListener(name, done, { once: true });
    video.addEventListener('error', failed, { once: true });
    try { action(); } catch (error) { finish(error); }
  });
}

function mount(section) {
  const el = key => section.querySelector('#performance-' + key);
  const video = el('video'), play = el('play'), sound = el('sound'), captions = el('captions');
  const status = el('status'), call = el('call'), clock = el('elapsed'), progress = el('progress');
  const liveStaff = el('staff'), changes = el('changes'), sheet = el('sheet'), fullTab = el('full-tab');
  const download = el('download'), hitList = el('hit-list'), overlay = el('roi');
  const canvas = document.createElement('canvas'), context = canvas.getContext('2d', {willReadFrequently:true});
  const modelPath = section.dataset.modelManifest || '/model.json';
  const observations = new Map();
  let state = 'idle', generation = 0, classifier, clip, manifestRequest, region, inFlight, frameCallback, finalText;
  let captionsOn = true;
  const duration = () => Number.isFinite(video.duration) && video.duration > 0 ? video.duration : (clip?.durationSec || 31.8);
  const say = message => { if (status.textContent !== message) status.textContent = message; };

  function setState(next) {
    state = next;
    section.dataset.state = next;
    play.disabled = ['loading', 'finishing'].includes(next);
    setButton(play, { idle:'Play performance', loading:'Preparing…', playing:'Pause', paused:'Resume', finishing:'Finishing…', complete:'Replay', error:'Try again' }[next]);
  }

  function clockAt(t) {
    progress.max = duration();
    progress.value = t;
    const label = Math.max(0, t).toFixed(1) + ' s';
    if (clock.textContent !== label) clock.textContent = label;
  }

  function paintRegion() {
    if (!overlay || !region || !video.videoWidth) return;
    const parent = overlay.offsetParent;
    if (!parent) return;
    const bounds = video.getBoundingClientRect(), origin = parent.getBoundingClientRect();
    const fit = getComputedStyle(video).objectFit;
    let width = bounds.width, height = bounds.height;
    if (fit === 'contain' || fit === 'cover' || fit === 'scale-down') {
      const factor = (fit === 'cover' ? Math.max : Math.min)(width / video.videoWidth, height / video.videoHeight);
      width = video.videoWidth * factor; height = video.videoHeight * factor;
    }
    const dx = bounds.left - origin.left + (bounds.width - width) / 2;
    const dy = bounds.top - origin.top + (bounds.height - height) / 2;
    const [l, t, r, b] = region;
    Object.assign(overlay.style, {left:(dx+l*width)+'px', top:(dy+t*height)+'px', width:((r-l)*width)+'px', height:((b-t)*height)+'px'});
  }

  function syncToggles() {
    sound.setAttribute('aria-pressed', String(!video.muted));
    setButton(sound, video.muted ? 'Sound off' : 'Sound on');
    captions.setAttribute('aria-pressed', String(captionsOn));
    setButton(captions, captionsOn ? 'Captions on' : 'Captions off');
    for (const track of Array.from(video.textTracks || [])) {
      if (track.kind === 'captions') track.mode = captionsOn ? 'showing' : 'disabled';
    }
  }

  async function loadClip() {
    if (clip) return clip;
    if (!manifestRequest) manifestRequest = fetch('/demo-media/performance.json').then(async response => {
      if (!response.ok) throw new Error('The performance details could not be loaded.');
      const data = await response.json();
      const box = data.roi;
      if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite) ||
          !(0 <= box[0] && box[0] < box[2] && box[2] <= 1 && 0 <= box[1] && box[1] < box[3] && box[3] <= 1) ||
          !Number.isFinite(data.durationSec) || data.durationSec <= 0 || data.durationSec > 600) throw new Error('Invalid performance details.');
      clip = data; region = box;
      if (!video.getAttribute('src')) video.src = data.video;
      if (!video.getAttribute('poster')) video.poster = data.poster;
      if (!video.querySelector('track[kind="captions"]') && data.captions) {
        const track = document.createElement('track');
        Object.assign(track, {kind:'captions',label:'English',srclang:'en',src:data.captions,default:captionsOn});
        video.append(track);
      }
      syncToggles(); paintRegion();
      return clip;
    }).catch(error => { manifestRequest = undefined; throw error; });
    return manifestRequest;
  }

  function segmentsUntil(end) {
    if (end <= 0) return [];
    const slots = Math.ceil(end / period - 0.00001), samples = [];
    for (let i=0; i<slots; i++) {
      const measured = observations.get(i);
      samples.push(measured && measured.seconds < end ? measured : {seconds:i*period, chord:'unknown'});
    }
    return segmentSamples(samples, end, labels);
  }

  function summarize(events) {
    liveStaff.textContent = staff(events.slice(-4));
    let previous, count = 0;
    for (const event of events) {
      if (event.chord === 'unknown') continue;
      if (previous && previous !== event.chord) count++;
      previous = event.chord;
    }
    changes.textContent = String(count);
  }

  function showFinal(events) {
    summarize(events);
    const parts = [];
    for (let i=0; i<events.length; i+=6) parts.push(staff(events.slice(i,i+6)));
    fullTab.textContent = parts.join('\n\n');
    const items = events.map(event => {
      const item = document.createElement('li');
      const chord = document.createElement('strong'), range = document.createElement('span');
      chord.textContent = knownName(event.chord);
      range.textContent = seconds(event.start) + ' – ' + seconds(event.end);
      item.append(chord, ' ', range); return item;
    });
    hitList.replaceChildren(...items);
    finalText = tabText(events, duration(), clip.title + ' · estimated from video');
    sheet.hidden = false; download.disabled = false;
  }

  function stopFrames() {
    if (frameCallback == null) return;
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameCallback);
    else cancelAnimationFrame(frameCallback);
    frameCallback = undefined;
  }

  function fail(error) {
    stopFrames(); setState('error'); video.pause();
    say((error?.message || 'Frame inference failed.') + ' Select Try again to continue.');
  }

  function sample(t) {
    if (!classifier || video.seeking || video.readyState < 2 || !Number.isFinite(t) || t < 0 || t >= duration()) return;
    const i = bucket(t), prior = observations.get(i);
    if (prior) { call.textContent = knownName(prior.chord); return; }
    if (inFlight) return inFlight;
    const index = generation, vw = video.videoWidth, vh = video.videoHeight;
    const x = Math.floor(region[0]*vw), y = Math.floor(region[1]*vh);
    const w = Math.floor(region[2]*vw)-x, h = Math.floor(region[3]*vh)-y;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    context.drawImage(video, x, y, w, h, 0, 0, w, h);
    const rgba = context.getImageData(0, 0, w, h).data;
    const work = Promise.resolve().then(() => classifier(rgba,w,h)).then(output => {
      if (index !== generation) return;
      const chord = labels.includes(output.chord) ? output.chord : 'unknown';
      observations.set(i, {seconds:t,chord});
      if (Math.abs(video.currentTime-t) < .5 && !video.seeking) call.textContent = knownName(chord);
      if (state !== 'complete') summarize(segmentsUntil(Math.min(duration(),t+.001)));
    }).finally(() => { if (inFlight === work) inFlight = undefined; });
    inFlight = work;
    return work;
  }

  function frame(t) {
    frameCallback = undefined;
    if (state !== 'playing' || video.paused || video.ended) return;
    clockAt(video.currentTime);
    if (video.seeking || (!observations.has(bucket(t)) && !observations.has(bucket(t)-1))) call.textContent = '…';
    if (!video.seeking && !inFlight) {
      try { sample(t)?.catch(fail); } catch (error) { fail(error); return; }
    }
    queueFrame();
  }
  function queueFrame() {
    if (frameCallback != null || state !== 'playing') return;
    if (video.requestVideoFrameCallback) frameCallback = video.requestVideoFrameCallback((_,meta) => frame(meta.mediaTime));
    else frameCallback = requestAnimationFrame(() => frame(video.currentTime));
  }

  async function start() {
    if (state === 'loading' || state === 'finishing' || state === 'playing') return;
    const replay = state === 'complete' || video.ended;
    if (!replay && classifier && observations.size && video.readyState >= 2 && !video.seeking) {
      setState('playing');
      try { await video.play(); say('Following the fretting hand.'); queueFrame(); } catch (error) { fail(error); }
      return;
    }
    setState('loading'); say(classifier ? 'Preparing playback…' : 'Loading the chord model…');
    try {
      await loadClip();
      if (replay) {
        generation++; observations.clear(); finalText = undefined;
        sheet.hidden = true; download.disabled = true; hitList.replaceChildren();
        summarize([]); call.textContent = '—';
        if (video.currentTime > 0) await waitForMedia(video,'seeked',() => { video.currentTime = 0; });
      }
      if (!window.tabAPI?.openLiveClassifier) throw new Error('The browser classifier is unavailable.');
      const decoded = video.readyState >= 2 ? Promise.resolve() : waitForMedia(video,'loadeddata',() => { video.preload='auto';video.load(); });
      const [opened] = await Promise.all([classifier || window.tabAPI.openLiveClassifier(modelPath), decoded]);
      classifier = opened; paintRegion();
      if (!observations.has(bucket(video.currentTime))) {
        say('Reading the first visible frame…');
        await sample(video.currentTime);
      }
      setState('playing');
      await video.play();
      say('Following the fretting hand.'); queueFrame();
    } catch(error) { fail(error); }
  }

  function pause() {
    if (state !== 'playing') return;
    stopFrames(); setState('paused'); video.pause(); clockAt(video.currentTime); say('Paused. Resume to continue your tab.');
  }
  async function finish() {
    if (state === 'complete' || state === 'finishing' || !classifier) return;
    stopFrames(); setState('finishing'); say('Finishing the last frame…');
    try {
      if (inFlight) await inFlight;
      const events = segmentsUntil(duration());
      showFinal(events); clockAt(duration()); setState('complete');
      call.textContent = knownName(events.at(-1).chord);
      say('Your complete tab is ready.');
    } catch(error) { fail(error); }
  }

  play.addEventListener('click', () => state === 'playing' ? pause() : start());
  sound.addEventListener('click', () => { video.muted = !video.muted; syncToggles(); });
  video.addEventListener('volumechange', syncToggles);
  captions.addEventListener('click', () => { captionsOn = !captionsOn; syncToggles(); });
  video.addEventListener('ended',finish);
  video.addEventListener('pause',() => { if (!video.ended && state === 'playing') pause(); });
  video.addEventListener('play',() => {
    if (state === 'playing') { queueFrame(); return; }
    video.pause();
    if (state !== 'loading' && state !== 'finishing') start();
  });
  video.addEventListener('timeupdate',() => { if (state !== 'idle' && state !== 'loading') clockAt(video.currentTime); });
  video.addEventListener('seeked',() => {
    clockAt(video.currentTime);
    if (!classifier || state === 'complete' || state === 'loading' || state === 'finishing') return;
    call.textContent = '…';
    try { sample(video.currentTime)?.catch(fail); } catch (error) { fail(error); }
    if (state === 'playing') queueFrame();
  });
  video.addEventListener('loadedmetadata',() => { clockAt(video.currentTime); paintRegion(); });
  download.addEventListener('click',() => {
    if (!finalText) return;
    const href = URL.createObjectURL(new Blob([finalText],{type:'text/plain;charset=utf-8'}));
    const anchor = document.createElement('a'); anchor.href=href; anchor.download='fret-performance-tab.txt';
    document.body.append(anchor); anchor.click(); anchor.remove();
    setTimeout(() => URL.revokeObjectURL(href),1000);
  });
  window.addEventListener('resize',paintRegion);
  if (window.ResizeObserver) new ResizeObserver(paintRegion).observe(video);
  video.loop = false; video.playsInline = true;
  sheet.hidden = true; download.disabled = true; setState('idle');
  clockAt(0); syncToggles(); summarize([]);
  loadClip().catch(() => { say('Select Play to load the recording.'); });
}

const performanceSection = document.getElementById('performance');
if (performanceSection) mount(performanceSection);
