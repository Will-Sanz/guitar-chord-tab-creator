'use strict';
(() => {
  if (!document.getElementById('file')) return;
  const $ = id => document.getElementById(id);
  const video = $('video'), canvas = $('crop'), context = canvas.getContext('2d');
  let config, file, objectURL, roi, origin, segments = [], result, jobID;
  const clock = t => `${Math.floor(t / 60).toString().padStart(2, '0')}:${Math.floor(t % 60).toString().padStart(2, '0')}`;
  const stamp = t => { const rounded = Math.round(t * 10) / 10; return `${Math.floor(rounded / 60).toString().padStart(2, '0')}:${(rounded % 60).toFixed(1).padStart(4, '0')}`; };
  function status(message, error = false) { $('status').textContent = message; $('status').classList.toggle('error', error); }
  async function request(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) { let message; try { message = (await response.json()).error; } catch { message = 'Request failed'; } throw new Error(message); }
    return response;
  }
  const api = window.tabAPI || {
    config: async () => (await request('/api/config')).json(),
    async analyze(file, roi, progress) {
      const response = await request(`/api/jobs?roi=${roi.join(',')}`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream', 'X-Tab-Request': '1' }, body: file });
      jobID = (await response.json()).id;
      while (true) {
        const job = await (await request(`/api/jobs/${jobID}`)).json();
        if (job.status === 'failed') throw new Error(job.error);
        if (job.status === 'complete') return job.result;
        progress(job.progress, job.status === 'queued' ? 'Waiting for the model…' : undefined);
        await new Promise(resolve => setTimeout(resolve, 700));
      }
    },
    export: async (segments, duration, title) => (await request(`/api/jobs/${jobID}/export`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Tab-Request': '1' }, body: JSON.stringify({ title, segments }) })).blob()
  };
  function tab(chord) {
    const shape = config.fingerings[chord];
    return ['e', 'B', 'G', 'D', 'A', 'E'].map((s, i) => `${s} |----${shape ? shape[5 - i] : '?'}----|`).join('\n');
  }
  function current() {
    const t = video.currentTime;
    const index = segments.findIndex(s => t + .0001 >= s.start && t + .0001 < s.end);
    const label = index >= 0 ? segments[index].chord : 'unknown';
    $('clock').textContent = clock(t);
    $('chord-name').textContent = label === 'unknown' ? '—' : label;
    $('chord-note').textContent = label === 'unknown' ? 'No stable chord estimate.' : label === 'F' ? 'Reference F barre fingering' : 'Reference chord fingering';
    $('current-tab').textContent = tab(label);
    document.querySelectorAll('.segment').forEach((card, i) => card.classList.toggle('active', i === index));
  }
  function renderSegments() {
    $('segments').replaceChildren();
    segments.forEach((segment, index) => {
      const card = document.createElement('div'); card.className = 'segment'; card.dataset.chord = segment.chord;
      const seek = document.createElement('button'); seek.textContent = `${stamp(segment.start)} → ${stamp(segment.end)}`;
      seek.setAttribute('aria-label', `Seek to ${segment.start.toFixed(2)} seconds`);
      seek.addEventListener('click', () => { video.currentTime = segment.start; current(); });
      const select = document.createElement('select'); select.setAttribute('aria-label', `Chord at ${stamp(segment.start)}`);
      for (const label of Object.keys(config.fingerings)) {
        const title = config.labels.includes(label) ? label : `${label} (manual entry)`;
        select.add(new Option(title, label));
      }
      select.add(new Option('Unrecognized', 'unknown'));
      select.value = segment.chord;
      const hint = document.createElement('small'); hint.textContent = `${(segment.end - segment.start).toFixed(2)} seconds`;
      const notation = document.createElement('pre'); notation.textContent = tab(segment.chord);
      select.addEventListener('change', () => { segment.chord = select.value; segment.manually_edited = true; card.dataset.chord = segment.chord; notation.textContent = tab(segment.chord); current(); });
      card.append(seek, select, hint, notation); $('segments').append(card);
    });
    current();
  }
  function enableROI(value) {
    roi = value; canvas.hidden = true; $('analyze').disabled = false;
    $('crop-note').textContent = value.join(',') === '0,0,1,1' ? 'Full frame selected. A close view of the fretting hand works best.' : 'Hand region selected. This region will be used throughout the clip.';
  }
  $('select-hand').addEventListener('click', () => {
    video.pause(); canvas.hidden = false;
    canvas.focus();
    const rect = video.getBoundingClientRect(), scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
    canvas.width = video.videoWidth * scale; canvas.height = video.videoHeight * scale;
    Object.assign(canvas.style, { width: canvas.width + 'px', height: canvas.height + 'px', left: (rect.width - canvas.width) / 2 + 'px', top: (rect.height - canvas.height) / 2 + 'px' });
    context.clearRect(0, 0, canvas.width, canvas.height);
    $('crop-note').textContent = 'Drag a box around the hand. Press Escape to cancel selection.';
  });
  canvas.addEventListener('keydown', event => { if (event.key === 'Escape') { canvas.hidden = true; origin = null; } });
  function point(event) { const rect = canvas.getBoundingClientRect(); return [Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height))]; }
  canvas.addEventListener('pointerdown', event => { origin = point(event); canvas.setPointerCapture(event.pointerId); });
  canvas.addEventListener('pointermove', event => {
    if (!origin) return; const p = point(event);
    context.clearRect(0, 0, canvas.width, canvas.height); context.strokeStyle = '#b8f08a'; context.lineWidth = 3;
    context.strokeRect(origin[0] * canvas.width, origin[1] * canvas.height, (p[0] - origin[0]) * canvas.width, (p[1] - origin[1]) * canvas.height);
  });
  canvas.addEventListener('pointerup', event => {
    if (!origin) return; const p = point(event), value = [Math.min(origin[0], p[0]), Math.min(origin[1], p[1]), Math.max(origin[0], p[0]), Math.max(origin[1], p[1])]; origin = null;
    if (value[2] - value[0] < .03 || value[3] - value[1] < .03) return status('Select a larger hand region.', true);
    enableROI(value); status('Ready to create your tabs.');
  });
  canvas.addEventListener('pointercancel', () => { origin = null; });
  $('full-frame').addEventListener('click', () => enableROI([0, 0, 1, 1]));
  $('preset-left').addEventListener('click', () => enableROI([0, .1, .6, .95]));
  $('preset-right').addEventListener('click', () => enableROI([.4, .1, 1, .95]));
  $('change-file').addEventListener('click', () => $('file').click());
  $('file').addEventListener('change', () => {
    const chosen = $('file').files[0]; if (!chosen) return;
    if (chosen.size > config.max_bytes || chosen.size === 0) return status('Choose a nonempty video smaller than 256 MB.', true);
    if (objectURL) URL.revokeObjectURL(objectURL);
    file = chosen; roi = null; segments = []; result = null; jobID = null;
    objectURL = URL.createObjectURL(file); video.src = objectURL;
    $('empty').hidden = true; $('video-area').hidden = false; $('results').hidden = true;
    $('analyze').disabled = true; $('progress').hidden = true; canvas.hidden = true;
    $('crop-note').textContent = 'Select a hand region to continue.'; current(); status('Choose a clear frame and select the fretting hand.');
  });
  video.addEventListener('error', () => { $('analyze').disabled = true; status('Your browser cannot play this video. Try an MP4 with H.264 video and AAC audio.', true); });
  video.addEventListener('loadedmetadata', () => {
    if (!Number.isFinite(video.duration) || video.duration > 600) { $('analyze').disabled = true; roi = null; status('Choose a video no longer than 10 minutes.', true); }
  });
  video.addEventListener('timeupdate', current); video.addEventListener('seeked', current);
  $('analyze').addEventListener('click', async () => {
    if (!file || !roi || !Number.isFinite(video.duration) || video.duration > 600 || video.error) return;
    video.pause(); canvas.hidden = true;
    const controls = ['analyze', 'file', 'select-hand', 'full-frame', 'preset-left', 'preset-right', 'change-file'];
    for (const id of controls) $(id).disabled = true;
    $('progress').hidden = false; $('progress').removeAttribute('value'); status('Preparing your video…');
    try {
      result = await api.analyze(file, roi, (value, message) => { $('progress').value = value; status(message || `Finding chord changes… ${Math.round(value * 100)}%`); });
      segments = result.segments.map(s => ({ ...s })); renderSegments(); $('results').hidden = false;
      $('progress').value = 1; status('Tabs are ready. Press play to follow along.'); video.currentTime = 0;
      $('summary').textContent = `${segments.length} sections · ${result.duration.toFixed(1)}s video · ${result.processing_seconds.toFixed(1)}s processing · estimated chord changes, not strum timing`;
    } catch (error) { status(error.message, true); }
    finally { for (const id of controls) $(id).disabled = false; }
  });
  $('download').addEventListener('click', async () => {
    try {
      const blob = await api.export(segments, result.duration, file.name);
      const url = URL.createObjectURL(blob), link = document.createElement('a'); link.href = url; link.download = file.name.replace(/\.[^.]+$/, '') + '-guitar-tabs.txt'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { status(error.message, true); }
  });
  $('print').addEventListener('click', () => window.print());
  $('reset').addEventListener('click', () => { $('file').click(); });
  (async () => { try { config = await api.config(); $('file').disabled = false; } catch (error) { status(error.message, true); } })();

  window.addEventListener('resize', () => { canvas.hidden = true; origin = null; });
})();
