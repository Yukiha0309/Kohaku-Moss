// node --test launcher/test_guidance_ui.js
// Keep UI-only math and navigation testable without a model, GPU or WebView.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const scripts = ['guidance.js', 'gallery.js']
  .map((name) => readFileSync(join(__dirname, 'web', name), 'utf8'))
  .join('\n');
const ui = {
  document: { addEventListener() {} },
  $: () => null,
  esc: String,
  fmt: (n) => Number(n).toFixed(2),
  icon: () => '',
  ib: () => '',
  btn: () => '',
};
vm.runInNewContext(scripts, ui);

function draft(overrides = {}) {
  return {
    steps: '3000',
    sample_every: '500',
    sample_at_start: 'off',
    sample_prompts: JSON.stringify(['one', 'two', 'three', 'four'].map((prompt) => ({ prompt }))),
    ...overrides,
  };
}

test('step zero is optional, an incomplete last interval adds no sample', () => {
  const p = ui.guidePlan(draft());
  assert.equal(p.rounds, 6);
  assert.equal(p.count, 24);
  assert.equal(ui.guidePlan(draft({ steps: '2994' })).count, 20);
  assert.equal(ui.guidePlan(draft({ sample_at_start: 'on' })).count, 28);
  assert.equal(ui.guidePlan(draft({ steps: '200' })).count, 0);
  assert.equal(ui.guidePlan(draft({ steps: '200', sample_at_start: 'on' })).count, 4);
});

test('missing, disabled and incomplete prompts', () => {
  assert.equal(ui.guidePlan(draft({ sample_at_start: 'on', sample_every: '0' })).every, 0);
  for (const sample_prompts of ['', '[]', '[{"prompt":" "}]', 'bad json']) {
    assert.match(ui.guidePlan(draft({ sample_prompts })).error, /提示词/);
  }
  assert.ok(ui.guidePlan(draft({ sample_every: '-1' })).error);
  assert.ok(ui.guidePlan(draft({ steps: '1.5' })).error);
});

test('next sample follows the most recent evidence, even while reviewing old rounds', () => {
  const a = ui.freshAlbum('test');
  a.active = true;
  a.job = { steps: 3000, guide: { sampling: { every: 500, baseline: true, prompts: 4 } } };
  assert.match(ui.sampleTiming(a), /基准图/);
  a.index = { rounds: [{ step: 0 }] };
  a.job.last = { step: 480 };
  assert.match(ui.sampleTiming(a), /还差 20 步/);
  a.job.guide.measuredStep = 500;
  assert.match(ui.sampleTiming(a), /等待第 500 步/);
  a.index.rounds.unshift({ step: 500 });
  assert.match(ui.sampleTiming(a), /第 1,000 步/);
  a.active = false;
  a.job.state = 'paused';
  a.job.resumeStep = 950;
  assert.match(ui.sampleTiming(a), /还差 50 步/);
  a.index.rounds.unshift({ step: 3000 });
  assert.match(ui.sampleTiming(a), /最后一轮/);
  a.job.state = 'completed';
  assert.doesNotMatch(ui.sampleTiming(a), /下一轮|还差/);
});

test('old rounds stay selected until following latest, compare by prompt index', () => {
  const a = ui.freshAlbum('test');
  a.index = {
    rounds: [
      { step: 500, files: [{ index: 0 }, { index: 1 }] },
      { step: 0, files: [{ index: 1 }] },
    ],
  };
  ui.chooseRound(a, 1);
  assert.equal(a.selected, 0);
  assert.equal(a.follow, false);
  a.compare = true;
  a.prompt = 1;
  assert.deepEqual(
    Array.from(ui.albumItems(a), (x) => x.step),
    [500, 0],
  );
  a.prompt = 0;
  assert.equal(ui.albumItems(a).length, 1);
  ui.chooseRound(a, 0);
  assert.equal(a.follow, true);
  assert.equal(a.compare, false);
  assert.equal(a.selected, 500);
});

test('planned exposure, historical average and exact slot segment counts', () => {
  ui.form = { dataset: 'test' };
  const card = vm.runInNewContext(
    scripts +
      '\nguideState.volume={kind:"planned",images:516,method:"tokens",average:3102/516,perStep:3102/3000,total:3102,minBatch:1,maxBatch:2};guideVolumeCard()',
    { ...ui },
  );
  assert.match(card, /6\.01/);
  assert.match(card, /499 步/);
  assert.match(card, /3,102 张次 ÷ 516/);
  const stats = ui.guideRunSummary({
    guide: { source: '检查点', measuredStep: 3000, total: 3102, images: 516 },
  });
  assert.match(stats, /6\.01 次/);
  const html = ui.guideSlots({ slots: 35, depth: 42, kept: 33, rotating: 2, outside: 7 });
  const bar = html.match(/class="kgBar"[^>]*>(.*?)<\/div>/)[1];
  for (const [i, n] of [33, 2, 7].entries()) {
    assert.equal(bar.split('kgSeg' + i).length - 1, n);
  }
});
