export const FINGERINGS = { G: '320003', C: 'x32010', D: 'xx0232', A: 'x02220', E: '022100', Em: '022000', Am: 'x02210', Dm: 'xx0231', F: '133211' };
export const LABELS = [...Object.keys(FINGERINGS), 'unknown'];
export const REFERENCE_FINGERINGS = { ...FINGERINGS, Bm: 'x24432' };
const roundEven = x => x % 1 === .5 ? 2 * Math.round(x / 2) : Math.round(x);

// Pillow uses a separable, antialiased bilinear filter with 22-bit coefficients.
function coefficients(input, output) {
  const scale = input / output, support = Math.max(1, scale);
  return Array.from({ length: output }, (_, i) => {
    const center = (i + .5) * scale;
    const start = Math.max(0, Math.trunc(center - support + .5));
    const end = Math.min(input, Math.trunc(center + support + .5));
    const weights = Array.from({ length: end - start }, (_, j) => Math.max(0, 1 - Math.abs((start + j - center + .5) / support)));
    const total = weights.reduce((a, b) => a + b, 0);
    return { start, weights: weights.map(w => Math.floor(w / total * 4194304 + .5)) };
  });
}

export function preparePixels(rgba, width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || width * height > 16777216 || rgba.length !== width * height * 4) throw Error('Unsupported video dimensions');
  const scale = 224 / Math.max(width, height), nw = Math.max(1, roundEven(width * scale)), nh = Math.max(1, roundEven(height * scale));
  const horizontal = new Uint8Array(nw * height * 3), pixels = new Uint8Array(224 * 224 * 3);
  const wx = coefficients(width, nw), wy = coefficients(height, nh);
  for (let y = 0; y < height; y++) for (let x = 0; x < nw; x++) for (let c = 0; c < 3; c++) {
    const { start, weights } = wx[x]; let sum = 2097152;
    for (let j = 0; j < weights.length; j++) sum += rgba[((y * width + start + j) * 4) + c] * weights[j];
    horizontal[(y * nw + x) * 3 + c] = Math.floor(sum / 4194304);
  }
  for (let i = 0; i < 224 * 224; i++) pixels.set([124, 116, 104], i * 3);
  const left = Math.floor((224 - nw) / 2), top = Math.floor((224 - nh) / 2);
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) for (let c = 0; c < 3; c++) {
    const { start, weights } = wy[y]; let sum = 2097152;
    for (let j = 0; j < weights.length; j++) sum += horizontal[((start + j) * nw + x) * 3 + c] * weights[j];
    pixels[((top + y) * 224 + left + x) * 3 + c] = Math.floor(sum / 4194304);
  }
  return pixels;
}

export function normalized(pixels) {
  const tensor = new Float32Array(3 * 224 * 224), mean = [.485, .456, .406], std = [.229, .224, .225];
  for (let c = 0; c < 3; c++) for (let i = 0; i < 224 * 224; i++) tensor[c * 224 * 224 + i] = Math.fround(Math.fround(Math.fround(pixels[3 * i + c] / 255) - Math.fround(mean[c])) / Math.fround(std[c]));
  return tensor;
}

export function prediction(logits, labels = LABELS) {
  if (logits.length !== labels.length || !Array.from(logits).every(Number.isFinite)) throw Error('Invalid model output');
  const maximum = Math.max(...logits), p = Array.from(logits, x => Math.exp(x - maximum)), total = p.reduce((a, b) => a + b, 0);
  const score = Math.max(...p) / total;
  return { chord: score >= .4 ? labels[p.indexOf(Math.max(...p))] : 'unknown', uncalibrated_score: score };
}

export function segmentSamples(samples, duration, labels = LABELS, { confirmKnown = 2, confirmUnknown = 1 } = {}) {
  if (!samples.length || !Number.isFinite(duration) || duration <= 0 || duration > 600) throw Error('Invalid timeline');
  const events = [{ start: 0, end: duration, chord: 'unknown' }];
  let pending, since = 0, count = 0, previous = -1;
  for (const { seconds: t, chord: label } of samples) {
    if (!Number.isFinite(t) || t < 0 || t >= duration || t <= previous || !labels.includes(label)) throw Error('Invalid prediction sample');
    previous = t;
    if (label === events.at(-1).chord) { pending = undefined; count = 0; continue; }
    if (label !== pending) { pending = label; since = t; count = 0; }
    if (++count < (label === 'unknown' ? confirmUnknown : confirmKnown)) continue;
    if (since === events.at(-1).start) events.at(-1).chord = label;
    else { events.at(-1).end = since; events.push({ start: since, end: duration, chord: label }); }
    pending = undefined; count = 0;
  }
  return events;
}

export function tabText(segments, duration, title) {
  if (!Array.isArray(segments) || segments.length < 1 || segments.length > 6000 || !Number.isFinite(duration) || duration <= 0 || duration > 600) throw Error('Invalid timeline');
  let previous = 0;
  for (const s of segments) {
    if (!Number.isFinite(s.start) || !Number.isFinite(s.end) || Math.abs(s.start - previous) > .001 || s.start >= s.end || s.end > duration + .001 || !(s.chord === 'unknown' || Object.hasOwn(REFERENCE_FINGERINGS, s.chord))) throw Error('Invalid chord section');
    previous = s.end;
  }
  if (Math.abs(previous - duration) > .001) throw Error('Incomplete timeline');
  const lines = [String(title).replace(/\s+/g, ' ').trim().slice(0, 160), 'TIMED GUITAR CHORD TAB', 'Standard tuning: E A D G B e (low to high). No capo.', 'Reference chord arrangement; F uses a barre shape. Review the estimates before sharing.', 'Each column is a chord change, not a strum. Follow timestamps for duration.', 'x = do not play; 0 = open string; ? = unrecognized.', ''];
  for (const s of segments) {
    lines.push(`${s.start.toFixed(2)} - ${s.end.toFixed(2)} s | ${s.chord}${s.manually_edited ? ' (reviewed)' : ''}`);
    const shape = REFERENCE_FINGERINGS[s.chord];
    ['e', 'B', 'G', 'D', 'A', 'E'].forEach((name, i) => lines.push(`${name} |----${shape ? shape[5 - i] : '?'}----|`));
    lines.push('');
  }
  return lines.join('\n') + '\n';
}
