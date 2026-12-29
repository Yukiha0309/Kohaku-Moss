// node --test launcher/test_monitor_ui.js
// Run the real monitor in an isolated Chromium profile. The stub has no trainer or GPU access.
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const test = require('node:test');

const browser = [
  process.env.CHROME_BIN,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/chromium', '/usr/bin/google-chrome',
].find(p => p && fs.existsSync(p));

function stub() {
  window.chrome ??= {};
  window.chrome.webview = {
    addEventListener(_, fn) { this.receive = fn; },
    postMessage({ id, action }) {
      const result = {
        theme: true, env: { installed: true, hardware: [] },
        boot: { form: {}, runs: [], packages: {}, optimizers: [], reports: [] },
        sampleIndex: window.fixtureAlbum || { rounds: [], count: 0 },
      }[action];
      queueMicrotask(() => this.receive({ data: { id, result } }));
    },
  };
}

// Runs in the copied page, with its ordinary scripts and stylesheet.
async function probe() {
  const check = (ok, what) => { if (!ok) throw Error(what); };
  const report = {};
  try {
    check(window.ready, 'boot');
    const log = Array.from({ length: 90 }, (_, n) => 'training line ' + n).join('\n');
    const tick = (elapsed, step = 0, extra = {}) => progress({
      elapsed, progress: '训练', stage: 'train', canPause: true, log,
      eta: step ? { remaining: 1820 - elapsed, samplesLeft: 3, sampleSeconds: 72 } : null,
      runPath: 'sample-run',
      last: step ? { step, loss: 0.42, step_time: 1.73, lr: 0.0001, tokens_per_s: 2250 } : {},
      guide: { images: 61, measuredStep: step, source: '训练日志', total: step,
        residency: { depth: 42, slots: 33, kept: 31, rotating: 2, outside: 9, basis: '训练日志' },
        sampling: { every: 300, prompts: 4 } },
      ...extra,
    });
    job = { act: 'train', state: 'running', name: 'Example', steps: 1220, log: '', curve: [],
      sampling: { every: 300, perRound: 4 } };
    go('screen');
    tick(42);
    check($('#runETA').textContent.includes('预计完成时间'), 'collecting time before the first step');
    await new Promise(resolve => setTimeout(resolve, 20));
    const main = $('main'), article = $('main > article'), spin = $('#work .spin'),
      gallery = $('#kgGallery'), pause = $('#work [data-a="pause"]'), pre = $('main pre'),
      gpu = $('.kgRunRow details');
    article.getAnimations().forEach(a => a.finish());
    gpu.open = true;
    pause.focus({ preventScroll: true });
    main.scrollTop = 120;
    pre.scrollTop = 70;
    const top = main.scrollTop, reading = pre.scrollTop;
    check(reading && top && pause === document.activeElement, 'fixture is not scrollable/focusable');
    const y = gallery.getBoundingClientRect().top;
    tick(44);
    const next = $('main > article');
    report.retained = article === next;
    report.arrivals = next.getAnimations().filter(a => a.animationName === 'arrival').length;
    report.shift = $('#kgGallery').getBoundingClientRect().top - y;
    report.spinner = spin === $('#work .spin');
    report.focus = document.activeElement === pause;
    report.logPosition = $('main pre').scrollTop === reading;
    check(report.retained && !report.arrivals && !report.shift, 'progress restarted page motion');
    check(report.spinner && report.focus, 'status bar replaced');
    check(main.scrollTop === top && report.logPosition, 'lost reading position');
    check(gallery === $('#kgGallery') && gpu.open && gpu.isConnected, 'monitor controls replaced');
    tick(46, 10, { log: log + '\nnew line' });
    check(pre.isConnected && pre.scrollTop === reading && pre.textContent.endsWith('new line'), 'log follow');
    check($('.chart') && article.textContent.includes('Step 10 / 1220') && article.textContent.includes('0.42000'), 'metrics');
    check($('.kgTiming').textContent.includes('290') && $('.kgRunRow details').open, 'guide update');
    pre.scrollTop = pre.scrollHeight;
    tick(48, 20, { log: log + '\nnext line\nfinal line' });
    check(pre.scrollHeight - pre.scrollTop - pre.clientHeight <= 2, 'follow bottom');
    pre.closest('details').open = false;
    const chart = $('.chart');
    for (let i = 0; i < 20; ++i) tick(50 + i, 20);
    check(!pre.closest('details').open && chart === $('.chart'), 'closed logs or idle chart reset');
    check($('#work').textContent.includes('已用 01:09') && article.textContent.includes('1 分 9 秒'), 'timer');
    check($('#work').textContent.includes('预计') && $('#runETA').textContent.includes('剩余 3 轮采样'), 'live estimate');
    check(job.curve.length === 2 && gallery === $('#kgGallery'), 'duplicate steps or lost gallery');
    themeSet('dark');
    const photo = { step: 300, name: 'preview.jpg', index: 0, rev: 1, width: 1, height: 1 };
    const pixel = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==';
    album.cache.set(imageId(photo), pixel);
    album.cache.set(imageId(photo, true), pixel);
    window.fixtureAlbum = { count: 1, rounds: [{ step: 300, files: [photo] }] };
    const run = {
      guide: { ...job.guide, measuredStep: 300, total: 300, stamp: '300', sampling: { every: 300, prompts: 1 } },
      runtime: { step: 300, memory: {
        initial: 33, current: 34, depth: 42, events: [{ step: 300, old: 33, new: 34, reason: 'OK' }],
      } },
    };
    tick(500, 300, run);
    await new Promise(resolve => setTimeout(resolve, 10));
    const thumb = gallery.querySelector('img');
    check(thumb && $('#kgRound').value === '300', 'new samples');
    check(document.documentElement.classList.contains('dark') && $('.kgRunRow details').open, 'GPU disclosure');
    $('.runtimeReport details').open = true;
    await showViewer(album, [photo], 0);
    const preview = $('#kgImage img');
    tick(502, 310, { ...run, runtime: { ...run.runtime, step: 310 } });
    check(thumb.isConnected && preview.isConnected && $('#kgViewer').open, 'sample viewer reset');
    check($('.runtimeReport details').open && !pre.closest('details').open, 'disclosure reset');
    $('#kgViewer').close();
    check(main.scrollWidth <= main.clientWidth + 1, 'horizontal overflow');
    job.pausing = true;
    updateStatus();
    check($('#work [data-a="pause"]').disabled && $('#work [data-a="cancel"]').disabled, 'pause');
    current = { name: 'History', state: 'completed', steps: 50, path: 'history', last: { step: 50 } };
    go('screen');
    const history = $('main > article');
    tick(504, 320);
    check(history.isConnected && history.textContent.includes('History') &&
      history.textContent.includes('Step 50 / 50'), 'live job replaced history');
    job = null;
    updateStatus();
    draw();
    check(!$('#work').children.length && main.textContent.includes('History'), 'history switch');
    current = null;
    draw();
    check(main.textContent.includes('暂无监控任务'), 'empty monitor');
    report.ok = true;
  } catch (e) {
    report.error = String(e);
  }
  document.body.textContent = 'RESULT=' + JSON.stringify(report);
}

for (const size of ['1300,850', '960,680']) test('stable training monitor at ' + size, { skip: !browser }, () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'kohaku-monitor-'));
  try {
    const view = path.join(tmp, 'web');
    fs.cpSync(path.join(__dirname, 'web'), view, { recursive: true });
    const app = path.join(view, 'app.js');
    fs.writeFileSync(app, "'use strict';\n(" + stub + ')();\n' + fs.readFileSync(app, 'utf8')
      + '\nwindow.addEventListener("load", ' + probe + ');\n');
    const r = spawnSync(browser, [
      '--headless=new', '--disable-gpu', '--no-first-run', '--disable-background-networking',
      '--disable-extensions', '--disable-sync', '--no-default-browser-check', '--disable-component-update',
      '--user-data-dir=' + path.join(tmp, 'profile'), '--window-size=' + size,
      '--virtual-time-budget=2000', '--dump-dom', pathToFileURL(path.join(view, 'index.html')).href,
    ], { encoding: 'utf8', timeout: 30000, windowsHide: true });
    if (r.error) throw r.error;
    const match = r.stdout.match(/<body[^>]*>RESULT=(.*)<\/body>/);
    assert.ok(match, (r.stderr || r.stdout).slice(-500));
    const report = JSON.parse(match[1]);
    assert.ok(report.ok, JSON.stringify(report));
  } finally {
    assert.equal(path.dirname(tmp), path.resolve(os.tmpdir()));
    assert.ok(path.basename(tmp).startsWith('kohaku-monitor-'));
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 4 });
  }
});
