// Exercise the shipped WebView scripts in an isolated Chromium profile, with no real bridge.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { spawnSync } = require('node:child_process');
const test = require('node:test');
const browser = [
  process.env.CHROME_BIN,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/chromium',
  '/usr/bin/google-chrome',
].find((p) => p && fs.existsSync(p));

function stub() {
  window.chrome ??= {};
  const hardware = [{ index: '0', name: 'NVIDIA GeForce RTX 4070 SUPER', total: 12282, used: 960 }];
  window.calls = [];
  window.chrome.webview = {
    addEventListener(_, fn) {
      this.receive = fn;
    },
    postMessage(req) {
      const { id, action, command } = req;
      window.calls.push(action + ':' + (command || ''));
      const data = {
        theme: true,
        env: { installed: true, setup: true, root: 'D:\\KohakuMoss', hardware },
        hardware,
        models: ['moss_image_base_bf16.safetensors', 'moss_image_sft_bf16.safetensors'],
        boot: {
          form: {
            ...strategyValues('balanced'),
            stream_resident: '33',
            steps: '1220',
            lr: '0.0001',
            run_name: 'style-study',
            weights: 'D:\\Models',
            variant: 'base',
            optimizer: 'adamw',
            transformer: 'moss_image_base_bf16.safetensors',
            dataset: 'D:\\Datasets\\Illustration',
            output: 'D:\\LoRA',
            dim: '32',
            alpha: '32',
            schedule: 'cosine',
            warmup: '100',
            gpu_index: '0',
            target_area: '1048576',
            sample_every: '300',
            sample_at_start: 'off',
            sample_prompts: JSON.stringify(
              ['a quiet lake', 'a train station', 'a red scarf', 'a city'].map((prompt) => ({
                prompt,
                seed: '42',
              })),
            ),
            save_every: '300',
            save_format: 'both',
            grad_acc: '1',
            resolution: '1024',
            txt_as: 'nl',
            caption: 'nl',
            init_from: '',
          },
          runs: [],
          packages: {},
          optimizers: ['adamw', 'adamw16', 'adamw8bit', 'adamw8bit_kernel', 'muon', 'kohaku_pair'],
          reports: [],
          updates: { version:'2.3.0', repository:'Yukiha0309/Kohaku-Moss', publisher:'Yukiha0309/Kohaku-Moss', previous:'' },
        },
        exposure: { average: 20, images: 61, perStep: 1, minBatch: 1, maxBatch: 1, total: 1220 },
        residency: {
          slots: 33,
          depth: 42,
          kept: 31,
          rotating: 2,
          outside: 9,
          usage: 9.1,
          suggested: 37,
          note: '开训时会按当时的空闲显存重新计算。',
        },
        workbenchNotice: { available:true, version:'2.3.1', notes:'New release', count:3, bytes:3654, ticket:'test' },
        workbenchUpdate: {
          save: { repository: 'alice/moss' },
          check: {
            available: true,
            version: '2.3.1',
            notes: '<img src=x onerror="throw Error()">',
            count: 3,
            bytes: 3654,
            ticket: 'test',
          },
          install: { version: '2.3.1' },
        }[command],
      };
      queueMicrotask(() => this.receive({ data: { id, result: data[action] } }));
    },
  };
}

async function probe() {
  const check = (ok, message) => {
    if (!ok) throw new Error(message);
  };
  const tick = (ms = 15) => new Promise((resolve) => setTimeout(resolve, ms));
  const checkLayout = (stage) => {
    const bad = all(
      '.kgForm > *, .kgAside > *, .workChoice, .sticky, main > article, .workSettings, .workRelease, header',
    ).filter(
      (el) => el.scrollWidth - el.clientWidth > 2 || el.getBoundingClientRect().right > innerWidth + 1,
    );
    check(
      !bad.length,
      stage +
        ' overflow ' +
        bad.map((el) => el.className + '/' + el.scrollWidth + '/' + el.clientWidth).join(','),
    );
  };
  const change = (key, value) => {
    const node = $('[data-k="' + key + '"]');
    check(node && !node.disabled, 'unavailable ' + key);
    node.value = value;
    for (const event of ['input', 'change']) node.dispatchEvent(new Event(event, { bubbles: true }));
  };
  const accept = async (actionName) => {
    const task = action(actionName);
    check($('dialog').open, 'expected confirmation ' + actionName);
    $('dialog').close('yes');
    // Headless virtual time may skip the animation frame delivering "close".
    $('dialog').dispatchEvent(new Event('close'));
    await task;
    await tick();
  };
  const report = {};
  try {
    check(window.ready, 'boot');
    check(!window.calls.some((k) => k.startsWith('workbenchUpdate')), 'update at boot');
    go('train');
    await tick(720);
    check($('.workChoices') && all('.workChoice').length === 4, 'simple mode');
    check(!$('#planView') && $('#kgVolume').textContent.includes('20.00'), 'beginner estimates');
    checkLayout('simple');
    change('run_name', 'custom-test');
    change('steps', '1500');
    await action('guide:sample');
    check(document.activeElement.dataset.k === 'sample_every', 'jump to sampling');
    await accept('strategy:fast');
    check(
      form.opt_fuse === 'verified' && form.int8_compute === 'on' && form.steps === '1500',
      'fast preset',
    );
    await action('strategy:undo');
    check(form.int8_compute === 'off' && form.stream_resident === '33', 'undo');
    await action('work:expert');
    check(form.run_name === 'custom-test' && form.steps === '1500', 'mode lost user values');
    await action('tab:memory');
    checkLayout('expert');
    check($('[data-k="int8_dgrad"]').disabled && $('[data-k="fwd_kernel"]').disabled, 'int8 dependencies');
    change('int8_compute', 'on');
    change('fwd_kernel', 'verified');
    change('opt_fuse', 'verified');
    change('int8_compute', 'off');
    check(form.fwd_kernel === 'off', 'clears fused fwd');
    await action('tab:base');
    change('loraplus_ratio', '2');
    check(form.opt_fuse === 'off', 'LoRA+ disables fusion');
    change('optimizer', 'kohaku_pair');
    check(form.loraplus_ratio === '1' && $('[data-k="loraplus_ratio"]').disabled, 'Pair guard');
    check($('.workOptimizer').textContent.includes('Kohaku Pair · Demo'), 'Pair explanation');
    check(form.lr === '0.0001', 'Pair must not change the learning rate');
    await action('tab:memory');
    check($('[data-k="step_sync"]').disabled && $('[data-k="opt_fuse"]').disabled, 'Pair sync');
    await action('tab:base');
    change('algorithm', 'dora');
    check(form.optimizer === 'adamw' && !$('[data-k="optimizer"] option[value="kohaku_pair"]'), 'Pair only for LoRA');
    change('algorithm', 'lora');
    change('loraplus_ratio', '2');
    change('optimizer', 'muon');
    check(form.loraplus_ratio === '1' && $('[data-k="loraplus_ratio"]').disabled, 'Muon guard');
    await action('work:simple');
    check(form.optimizer === 'muon' && form.run_name === 'custom-test', 'mode changes optimizer');
    await accept('strategy:quality');
    check(form.base_precision === 'compute' && form.int8_compute === 'off', 'quality preset');
    await accept('strategy:low');
    check(form.optimizer === 'adamw8bit' && form.sample_batch === '1', 'low profile');
    await action('color:1');
    checkLayout('dark');
    const t = {
      act: 'train',
      stage: 'train',
      state: 'running',
      steps: 900,
      last: { step: 100 },
      eta: { remaining: 185, samplesLeft: 2, sampleSeconds: 80 },
    };
    const night = new Date(2026, 11, 29, 23, 58);
    check(finishEstimate(t, night).short === '明天 00:01', 'midnight ETA');
    check(
      finishEstimate({ ...t, act: 'sliderTrain' }, night).text.includes('已计入剩余 2 轮'),
      'slider ETA',
    );
    check(!finishEstimate({ ...t, pausing: true }), 'stale ETA on pause');
    go('gear');
    check($('#releaseRepo').value === 'Yukiha0309/Kohaku-Moss' && !$('[data-a="release:check"]').disabled, 'default repository');
    check(!$('#customRelease').open, 'custom repository collapsed');
    if (!releaseState.result) await checkOnLaunch();
    check($('.updateBadge')?.textContent.includes('2.3.1') && $('.workNew'), 'startup update found');
    check(!window.calls.includes('workbenchUpdate:install'), 'no automatic installation');
    await action('release:auto');
    check(!releaseState.auto && localStorage.getItem('kohaku.checkOnLaunch') === 'off', 'opt out');
    const callsBefore = window.calls.length;
    await checkOnLaunch();
    check(callsBefore === window.calls.length, 'no automatic request after opt out');
    await action('release:auto');
    check(!$('.workAbout').textContent.includes('Amber'), 'public intro');
    checkLayout('settings');
    $('#customRelease').open = true;
    $('#releaseRepo').value = 'https://github.com/alice/moss';
    $('#releaseRepo').dispatchEvent(new Event('input', { bubbles: true }));
    await accept('release:save');
    check($('#releaseRepo').value === 'alice/moss', 'repository save');
    job = t;
    draw();
    check($('[data-a="release:check"]').disabled, 'job blocks updates');
    job = null;
    draw();
    await action('release:check');
    check($('.workNotes') && !$('.workNotes img'), 'escaped release notes');
    checkLayout('release');
    await accept('release:install');
    check(
      $('#releaseResult').textContent.includes('重新打开') && $('[data-a="release:check"]').disabled,
      'restart hint',
    );
    report.ok = true;
  } catch (e) {
    report.error = e.message;
    report.trace = e.stack;
  }
  document.body.innerHTML = '';
  document.body.textContent = 'RESULT=' + JSON.stringify(report);
}

function render(size, screenshot, ready) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'kohaku-studio-'));
  try {
    const dir = path.join(tmp, 'web');
    fs.cpSync(path.join(__dirname, 'web'), dir, { recursive: true });
    const app = path.join(dir, 'app.js');
    fs.writeFileSync(
      app,
      "'use strict';\n(" +
        stub +
        ')();\n' +
        fs.readFileSync(app, 'utf8') +
        '\nwindow.addEventListener("load", ' +
        ready +
        ');\n',
    );
    const r = spawnSync(
      browser,
      [
        '--headless=new',
        '--disable-gpu',
        '--no-first-run',
        '--disable-background-networking',
        '--disable-extensions',
        '--disable-sync',
        '--no-default-browser-check',
        '--disable-component-update',
        '--user-data-dir=' + path.join(tmp, 'profile'),
        '--window-size=' + size,
        '--hide-scrollbars',
        '--virtual-time-budget=3400',
        screenshot ? '--screenshot=' + screenshot : '--dump-dom',
        pathToFileURL(path.join(dir, 'index.html')).href,
      ],
      { encoding: 'utf8', timeout: 35000, windowsHide: true },
    );
    if (r.error) throw r.error;
    assert.equal(r.status, 0, r.stderr);
    if (screenshot) return;
    const match = r.stdout.match(/<body[^>]*>RESULT=(.*)<\/body>/);
    assert.ok(match, (r.stderr || r.stdout).slice(-500));
    const report = JSON.parse(match[1]);
    assert.ok(report.ok, JSON.stringify(report));
  } finally {
    assert.equal(path.dirname(tmp), path.resolve(os.tmpdir()));
    assert.ok(path.basename(tmp).startsWith('kohaku-studio-'));
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 4 });
  }
}
if (require.main !== module) module.exports = { render };
else
  for (const size of ['1300,850', '960,680', '1580,900']) {
    test('beginner, expert, ETA and updates at ' + size, { skip: !browser }, () =>
      render(size, null, probe),
    );
  }
