'use strict';
(() => {
  if (!document.getElementById('file')) return;
  const $ = id => document.getElementById(id);
  const video = $('video'), canvas = $('crop'), context = canvas.getContext('2d');
  const fileInput = $('file'), dropZone = $('empty');
  const regionButtons = ['select-hand', 'preset-left', 'preset-right', 'full-frame'];
  let config, file, objectURL, roi, pointer, selectedRegion, segments = [], result, jobID;
  let ready = false, drawing = false, busy = false;
  const clock = t => `${Math.floor(t / 60).toString().padStart(2, '0')}:${Math.floor(t % 60).toString().padStart(2, '0')}`;
  const stamp = t => { const rounded = Math.round(t * 10) / 10; return `${Math.floor(rounded / 60).toString().padStart(2, '0')}:${(rounded % 60).toFixed(1).padStart(4, '0')}`; };
  function status(message, error = false) { $('status').textContent = message; $('status').classList.toggle('error', error); }
  function step(name) {
    document.querySelector('.upload-steps [aria-current]')?.removeAttribute('aria-current');
    $('step-' + name).setAttribute('aria-current', 'step');
  }
  function syncControls() {
    for (const id of regionButtons) {
      $(id).disabled = !ready || busy;
      $(id).setAttribute('aria-pressed', id === (drawing ? 'select-hand' : selectedRegion));
    }
    fileInput.disabled = !config || busy;
    $('change-file').disabled = busy;
    $('analyze').disabled = !ready || !roi || busy || drawing;
    $('reset').disabled = busy;
    $('download').disabled = busy;
    $('print').disabled = busy;
    document.querySelectorAll('#segments :is(button, select)').forEach(control => { control.disabled = busy; });
  }
  async function request(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) { let message; try { message = (await response.json()).error; } catch { message = 'Request failed'; } throw new Error(message); }
    return response;
  }
  const api = window.tabAPI || {
    config: async () => (await request('/api/config')).json(),
    async analyze(file, roi, progress) {
      const response = await request(`/api/jobs?roi=${roi.join(',')}`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream', 'X-Tab-Request': '1' }, body: file });
      const id = (await response.json()).id;
      while (true) {
        const job = await (await request(`/api/jobs/${id}`)).json();
        if (job.status === 'failed') throw new Error(job.error);
        if (job.status === 'complete') {
          jobID = id;
          return job.result;
        }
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
    if (!segments.length) return;
    const t = video.currentTime;
    const index = segments.findIndex(s => t + .0001 >= s.start && t + .0001 < s.end);
    const label = index >= 0 ? segments[index].chord : 'unknown';
    $('clock').textContent = clock(t);
    $('chord-name').textContent = label === 'unknown' ? '—' : label;
    $('chord-note').textContent = label === 'unknown' ? 'No stable chord estimate.' : label === 'F' ? 'Reference F barre fingering' : 'Reference chord fingering';
    $('current-tab').textContent = tab(label);
    document.querySelectorAll('.segment').forEach((card, i) => {
      const active = i === index;
      card.classList.toggle('active', active);
      if (active) card.querySelector('button').setAttribute('aria-current', 'true');
      else card.querySelector('button').removeAttribute('aria-current');
    });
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
      const edited = document.createElement('small');
      edited.className = 'segment-edited'; edited.textContent = 'Edited'; edited.hidden = !segment.manually_edited;
      const notation = document.createElement('pre'); notation.textContent = tab(segment.chord);
      select.addEventListener('change', () => {
        segment.chord = select.value;
        segment.manually_edited = true;
        card.dataset.chord = segment.chord;
        notation.textContent = tab(segment.chord);
        edited.hidden = false;
        current();
        status(`Chord at ${stamp(segment.start)} changed to ${select.selectedOptions[0].textContent}.`);
      });
      card.append(seek, select, edited, notation); $('segments').append(card);
    });
    current();
  }
  function paintRegion(box) {
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (!box) return;
    const [left, top, right, bottom] = box;
    const width = (right - left) * canvas.width, height = (bottom - top) * canvas.height;
    context.lineWidth = 3;
    context.strokeStyle = '#f7b969';
    context.strokeRect(left * canvas.width, top * canvas.height, width, height);
  }
  function showCrop() {
    canvas.hidden = !ready || (!drawing && !roi);
    canvas.classList.toggle('is-drawing', drawing);
    if (canvas.hidden) return;
    const { width, height } = video.getBoundingClientRect();
    const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
    const fitWidth = video.videoWidth * scale, fitHeight = video.videoHeight * scale;
    if (!fitWidth || !fitHeight) return;
    canvas.width = Math.round(fitWidth);
    canvas.height = Math.round(fitHeight);
    Object.assign(canvas.style, {
      width: fitWidth + 'px', height: fitHeight + 'px',
      left: (width - fitWidth) / 2 + 'px', top: (height - fitHeight) / 2 + 'px'
    });
    paintRegion(roi);
  }
  function cropNote() {
    if (!selectedRegion) {
      $('crop-note').textContent = 'Pause on a clear frame and select the fretting hand and nearby frets.';
      return;
    }
    const label = selectedRegion === 'select-hand' ? 'Custom hand region' : $(selectedRegion).textContent;
    $('crop-note').textContent = `${label} selected. This region is used throughout the clip.`;
  }
  function useRegion(value, id) {
    if (!ready || busy) return;
    drawing = false;
    pointer = null;
    roi = value;
    selectedRegion = id;
    cropNote();
    step('create');
    status('Ready to create your tabs.');
    showCrop();
    syncControls();
  }
  $('select-hand').addEventListener('click', () => {
    video.pause();
    drawing = true;
    showCrop();
    syncControls();
    canvas.focus();
    $('crop-note').textContent = 'Drag a box around the hand. Press Escape to cancel selection.';
    status('');
  });
  canvas.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return;
    drawing = false;
    pointer = null;
    cropNote();
    status('');
    showCrop();
    syncControls();
    $('select-hand').focus();
  });
  function point(event) { const rect = canvas.getBoundingClientRect(); return [Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height))]; }
  function pointerBox(event) {
    const [x, y] = point(event), [startX, startY] = pointer.start;
    return [Math.min(startX, x), Math.min(startY, y), Math.max(startX, x), Math.max(startY, y)];
  }
  canvas.addEventListener('pointerdown', event => {
    if (!drawing || pointer || event.button !== 0) return;
    pointer = { id: event.pointerId, start: point(event) };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (pointer?.id !== event.pointerId) return;
    paintRegion(pointerBox(event));
  });
  canvas.addEventListener('pointerup', event => {
    if (pointer?.id !== event.pointerId) return;
    const value = pointerBox(event);
    pointer = null;
    if (value[2] - value[0] < .03 || value[3] - value[1] < .03) {
      paintRegion(roi);
      status('Select a larger hand region.', true);
      return;
    }
    useRegion(value, 'select-hand');
    $('select-hand').focus({ preventScroll: true });
  });
  canvas.addEventListener('lostpointercapture', event => {
    if (pointer?.id !== event.pointerId) return;
    pointer = null;
    paintRegion(roi);
  });
  $('full-frame').addEventListener('click', () => useRegion([0, 0, 1, 1], 'full-frame'));
  $('preset-left').addEventListener('click', () => useRegion([0, .1, .6, .95], 'preset-left'));
  $('preset-right').addEventListener('click', () => useRegion([.4, .1, 1, .95], 'preset-right'));
  $('change-file').addEventListener('click', () => fileInput.click());
  function chooseVideo(chosen) {
    if (!chosen || !config || busy) return;
    if (chosen.size > config.max_bytes || chosen.size === 0) return status('Choose a nonempty video up to 256 MB.', true);
    video.pause();
    if (objectURL) URL.revokeObjectURL(objectURL);
    file = chosen;
    ready = drawing = false;
    roi = selectedRegion = pointer = result = jobID = null;
    segments = [];
    dropZone.hidden = true;
    $('video-area').hidden = false;
    $('results').hidden = true;
    $('upload-guide').hidden = false;
    $('upload-preview').hidden = true;
    step('choose');
    showCrop();
    syncControls();
    $('crop-note').textContent = 'Wait for the video preview to load.';
    status('Opening your video…');
    objectURL = URL.createObjectURL(file);
    video.src = objectURL;
  }
  fileInput.addEventListener('change', () => {
    chooseVideo(fileInput.files[0]);
    fileInput.value = '';
  });
  dropZone.addEventListener('dragover', event => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    if (fileInput.disabled) return;
    event.dataTransfer.dropEffect = 'copy';
    dropZone.classList.add('is-over');
  });
  dropZone.addEventListener('dragleave', event => {
    if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove('is-over');
  });
  dropZone.addEventListener('drop', event => {
    event.preventDefault();
    dropZone.classList.remove('is-over');
    if (event.dataTransfer.files.length > 1) return status('Choose one video at a time.', true);
    chooseVideo(event.dataTransfer.files[0]);
  });
  video.addEventListener('error', () => {
    ready = drawing = false;
    showCrop();
    syncControls();
    status('Your browser cannot play this video. Try an MP4 with H.264 video and AAC audio.', true);
    $('crop-note').textContent = 'Choose a different video to continue.';
  });
  video.addEventListener('loadedmetadata', () => {
    const pixels = video.videoWidth * video.videoHeight;
    ready = Number.isFinite(video.duration) && video.duration > 0 && video.duration <= 600 && pixels > 0 && pixels <= 16777216;
    syncControls();
    if (!ready) {
      status('Choose a video up to 10 minutes and 16 megapixels per frame.', true);
      $('crop-note').textContent = 'Choose a different video to continue.';
      return;
    }
    cropNote();
    step('mark');
    status('');
    if (document.activeElement === document.body) $('select-hand').focus({ preventScroll: true });
  });
  video.addEventListener('timeupdate', current); video.addEventListener('seeked', current);
  $('analyze').addEventListener('click', async () => {
    if (!file || !ready || !roi || drawing || busy) return;
    video.pause();
    busy = true;
    syncControls();
    $('progress').hidden = false;
    $('progress').removeAttribute('value');
    status('Preparing your video…');
    try {
      result = await api.analyze(file, roi, (value, message) => {
        $('progress').value = value;
        const update = message || 'Finding chord changes…';
        if ($('status').textContent !== update) status(update);
      });
      segments = result.segments.map(s => ({ ...s }));
      $('upload-guide').hidden = true;
      $('upload-preview').hidden = false;
      $('results').hidden = false;
      video.currentTime = 0;
      renderSegments();
      step('review');
      status('Tabs are ready. Review the chord sheet below or press play to follow along.');
      $('summary').textContent = `${segments.length} sections · ${result.duration.toFixed(1)}s video · ${result.processing_seconds.toFixed(1)}s processing · estimated chord changes, not strum timing`;
      if (document.activeElement === document.body) $('results-title').focus();
    } catch (error) { status(error.message, true); }
    finally {
      $('progress').hidden = true;
      busy = false;
      syncControls();
    }
  });
  $('download').addEventListener('click', async () => {
    try {
      const blob = await api.export(segments, result.duration, file.name);
      const url = URL.createObjectURL(blob), link = document.createElement('a'); link.href = url; link.download = file.name.replace(/\.[^.]+$/, '') + '-guitar-tabs.txt'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { status(error.message, true); }
  });
  $('print').addEventListener('click', () => window.print());
  $('reset').addEventListener('click', () => fileInput.click());
  (async () => {
    if (!window.tabAPI) $('upload-privacy').textContent = 'Your video is processed by this server.';
    try { config = await api.config(); syncControls(); } catch (error) { status(error.message, true); }
  })();
  const resize = new ResizeObserver(() => { pointer = null; showCrop(); });
  resize.observe(video);
})();
