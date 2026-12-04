import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { LABELS, FINGERINGS, preparePixels, normalized, prediction, segmentSamples, tabText } from '../web/browser-core.mjs';

test('the public guitarist explorer reproduces all thirty paired hold decisions', () => {
  const load = path => JSON.parse(readFileSync(new URL(path, import.meta.url)));
  const folder = '../results/award_confirmation_2026_12_03';
  const manifest = load(`${folder}/manifest.json`);
  const website = load(`${folder}/website-baseline-score.json`).holds;
  const candidate = load(`${folder}/source-balanced-head-score.json`).holds;
  const publicCalls = load('../web/study.json').confirmationPlayers;
  assert.deepEqual(Object.keys(publicCalls).sort(), Object.values(manifest.players).sort());
  for (const [player, name] of Object.entries(manifest.players)) {
    const expected = manifest.ten_chords.map(chord => {
      const original = website.find(hold => hold.player === player && hold.truth === chord);
      const updated = candidate.find(hold => hold.player === player && hold.hold === original.hold);
      return [chord, original.predicted, updated.predicted];
    });
    assert.deepEqual(publicCalls[name], expected);
  }
});

test('preprocessing matches Pillow fixtures including non-square up/downsampling', () => {
  const fixtures = JSON.parse(readFileSync(new URL('./fixtures/browser-preprocess.json', import.meta.url)));
  for (const f of fixtures) {
    const rgba = Uint8Array.from({ length: f.width * f.height * 4 }, (_, i) => i % 4 === 3 ? 255 : (Math.floor(i / 4) * 37 + i % 4 * 61) % 256);
    const pixels = preparePixels(rgba, f.width, f.height);
    assert.equal(createHash('sha256').update(pixels).digest('hex'), f.pixels_sha256, `${f.width}x${f.height}`);
    assert.equal(createHash('sha256').update(Buffer.from(normalized(pixels).buffer)).digest('hex'), f.tensor_sha256);
  }
  assert.throws(() => preparePixels(new Uint8Array(4), 0, 1));
});

test('prediction handles all model classes, low confidence and bad values', () => {
  LABELS.forEach((label, i) => { const logits = Array(LABELS.length).fill(-3); logits[i] = 3; assert.equal(prediction(logits).chord, label); });
  assert.equal(prediction(Array(LABELS.length).fill(0)).chord, 'unknown');
  assert.throws(() => prediction([NaN]));
});

test('expanded model metadata carries B minor through inference, timeline and tab export', () => {
  const expanded = [...LABELS.slice(0, -1), 'Bm', 'unknown'];
  const logits = expanded.map(label => label === 'Bm' ? 6 : -3);
  assert.throws(() => prediction(logits));
  const { chord } = prediction(logits, expanded);
  assert.equal(chord, 'Bm');
  const samples = [{ seconds: 0, chord }, { seconds: 0.2, chord }];
  const sections = segmentSamples(samples, 0.4, expanded);
  assert.deepEqual(sections, [{ start: 0, end: 0.4, chord: 'Bm' }]);
  assert.match(tabText(sections, 0.4, 'Barre chord'), /Bm\ne \|----2----\|\nB \|----3----\|/);
});

test('B minor can be entered by a reviewer with the nine-chord model loaded', () => {
  assert.equal(LABELS.includes('Bm'), false);
  assert.throws(() => segmentSamples([{ seconds: 0, chord: 'Bm' }], 1));
  const text = tabText([{ start: 0, end: 1, chord: 'Bm', manually_edited: true }], 1, 'Edited chord');
  assert.match(text, /Bm \(reviewed\)\ne \|----2----\|\nB \|----3----\|\nG \|----4----\|\nD \|----4----\|\nA \|----2----\|\nE \|----x----\|/);
});

test('timeline confirms two samples, backdates, clears unknown and covers the video', () => {
  const samples = ['G', 'G', 'C', 'G', 'C', 'C', 'unknown', 'D'].map((chord, i) => ({ chord, seconds: i / 5 }));
  assert.deepEqual(segmentSamples(samples, 1.6), [{ start: 0, end: .8, chord: 'G' }, { start: .8, end: 1.2, chord: 'C' }, { start: 1.2, end: 1.6, chord: 'unknown' }]);
  assert.throws(() => segmentSamples([{ chord: 'Q', seconds: 0 }], 1));
  assert.throws(() => segmentSamples([{ chord: 'G', seconds: 1 }, { chord: 'G', seconds: 0 }], 2));
});

test('performance confirmation skips short chord flashes and preserves a sustained unknown', () => {
  const samples = ['E', 'E', 'E', 'E', 'Am', 'Am', 'Am', 'A', 'A', 'A', 'A',
    'unknown', 'unknown', 'unknown'].map((chord, i) => ({ chord, seconds: i / 5 }));
  assert.deepEqual(segmentSamples(samples, 2.8, LABELS, { confirmKnown: 4, confirmUnknown: 3 }), [
    { start: 0, end: 1.4, chord: 'E' },
    { start: 1.4, end: 2.2, chord: 'A' },
    { start: 2.2, end: 2.8, chord: 'unknown' }
  ]);
});

test('export covers nine shapes including F barre, unknowns and reviewed edits', () => {
  const segments = LABELS.map((chord, i) => ({ chord, start: i, end: i + 1, manually_edited: i === 0 }));
  const text = tabText(segments, LABELS.length, 'test\nvideo');
  assert.ok(text.startsWith('test video\nTIMED GUITAR CHORD TAB\n'));
  assert.ok(text.includes('(reviewed)'));
  assert.equal(FINGERINGS.F, '133211');
  assert.ok(text.includes('F uses a barre shape'));
  for (const [chord, shape] of Object.entries(FINGERINGS)) assert.ok(text.includes(chord) && text.includes(`e |----${shape[5]}----|`));
  assert.ok(text.includes('e |----?----|'));
  assert.throws(() => tabText([{ start: 1, end: 2, chord: 'G' }], 2, 'bad'));
  assert.throws(() => tabText([{ start: 0, end: 1, chord: 'Q' }], 1, 'bad'));
});
