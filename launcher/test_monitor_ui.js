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
    postMessage({ id, action, path, watch, inspect }) {
      if (action === 'open') window.openedFolder = path;
      if (action === 'sampleIndex' && watch) window.readGallery = path;
      if (action === 'watchRun' || (action === 'setupInspect' && inspect === 'trainingRun')) {
        window.watchRoute = action;
        const data = { id, result: window.watchData, error: window.watchError };
        if (window.deferRead) window.finishRead = () => this.receive({ data });
        else queueMicrotask(() => this.receive({ data }));
        return;
      }
      const result = {
        browse: window.chosenRun,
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
    // The live banner should not navigate to the page we are already on.
    const banner = key => $('#work [data-a="' + key + '"]');
    check(!banner('nav:screen'), 'duplicate monitor shortcut on live monitor');
    const stay = () => {
      check(article === $('main > article') && thumb.isConnected && pre.isConnected,
        'monitor navigation remounted the gallery or log');
      check(gpu.open && $('.runtimeReport details').open, 'monitor disclosures lost');
    };
    check(!pre.closest('details').open, 'fixture needs a collapsed log');
    main.scrollTop = 0;
    banner('taskLog').click();
    check(pre.closest('details').open && !$('dialog').open, 'log shortcut did not expand live log');
    check(main.scrollTop > 0 && pre.getBoundingClientRect().bottom <= main.getBoundingClientRect().bottom + 1,
      'task log was not brought into view');
    check(pre.scrollHeight - pre.clientHeight - pre.scrollTop <= 2, 'latest lines not shown');
    tick(503, 311, { ...run, log: log + '\ncurrent line' });
    check(pre.textContent.endsWith('current line'), 'task log is a stale snapshot');
    stay();
    $('#runLogPanel [data-a="nav:screen"]').click();
    check(main.scrollTop === 0, 'return to overview');
    stay();
    main.scrollTop = 110;
    $('aside [data-a="nav:screen"]').click();
    check(main.scrollTop === 0, 'sidebar monitor should return to overview');
    stay();
    go('clock');
    check(banner('nav:screen') && banner('taskLog'), 'missing shortcuts on other pages');
    banner('nav:screen').click();
    check(page === 'screen' && !banner('nav:screen') && $('#runStep').textContent.includes('311'),
      'cannot get to active training');
    job.pausing = true;
    updateStatus();
    check($('#work [data-a="pause"]').disabled && $('#work [data-a="cancel"]').disabled, 'pause');
    current = { name: 'History', state: 'completed', steps: 50, path: 'history', last: { step: 50 } };
    go('screen');
    const history = $('main > article');
    tick(504, 320);
    check(history.isConnected && history.textContent.includes('History') &&
      history.textContent.includes('Step 50 / 50'), 'live job replaced history');
    check(banner('nav:screen'), 'no route from history to the active job');
    banner('taskLog').click();
    check(!current && $('#runLog').textContent === job.log && $('main').scrollTop > 0 &&
      $('#runStep').textContent.includes('320'), 'opened history log instead of current job');
    current = { name: 'History', state: 'completed', steps: 50, path: 'history', last: { step: 50 } };
    go('screen');
    job = null;
    updateStatus();
    draw();
    check(!$('#work').children.length && main.textContent.includes('History'), 'history switch');
    current = null;
    draw();
    check(main.textContent.includes('暂无监控任务'), 'empty monitor');
    job = { act: 'train', state: 'running', name: 'Resumed', steps: 1220,
      resumeId: 'saved', resumeStep: 804, progress: '从暂停进度继续训练', curve: [], log: '' };
    go('screen');
    const resumed = $('#runOverview');
    banner('taskLog').click();
    check(!banner('nav:screen') && $('#runLog').textContent.includes('等待') && main.scrollTop > 0 &&
      $('#runStep').textContent.includes('804'), 'resume log before first step');
    check(banner('taskLog').textContent === '查看日志' && $('[data-a="openTaskLog"]').disabled,
      'resume should wait for a valid log folder');
    tick(1, 805, { log, runPath: 'resume', guide: run.guide, runtime: run.runtime });
    await new Promise(resolve => setTimeout(resolve, 70));
    const resumedLog = $('#runLog');
    check(resumed.isConnected && resumedLog.textContent === log && !$('[data-a="openTaskLog"]').disabled,
      'resume log lost output');
    check(resumedLog.getBoundingClientRect().bottom <= main.getBoundingClientRect().bottom + 1,
      'loading metrics pushed the resumed log off screen');
    check(resumedLog.scrollHeight - resumedLog.clientHeight - resumedLog.scrollTop <= 2,
      'resume did not follow the latest lines');
    main.scrollTop = 0;
    await new Promise(resolve => setTimeout(resolve, 40));
    tick(2, 806, { log: 'short line', runPath: 'resume' });
    await new Promise(resolve => setTimeout(resolve, 40));
    check(main.scrollTop === 0, 'follow pulled the reader back to the log');
    $('[data-a="openTaskLog"]').click();
    check(window.openedFolder === 'resume', 'log directory must belong to the active run');
    job = { act: 'smoke', progress: '测试', log: 'non-training log' };
    go('clock');
    banner('taskLog').click();
    check(page === 'clock' && $('dialog').open && $('dialog').textContent.includes('non-training log'),
      'unrelated tasks lost their log dialog');
    $('dialog').close();
    // Read-only records must not borrow the session controls or replace the
    // owner on a late response from a directory that has since been closed.
    job = latest = current = null;
    window.fixtureAlbum = { rounds: [], count: 0 };
    window.watchData = {
      external: true, act: 'train', stage: 'train', state: 'running', path: 'legacy-run',
      name: 'Legacy', step: 804, steps: 1220, last: { step: 804, loss: 0.23 },
      curve: [[800, 0.1], [804, 0.23]], updated: Date.now()/1000, follow: true,
      log: 'from old window', guide: { sampling: { every: 300, prompts: 1 } },
      eta: { remaining: 820 }, canPause: true,
    };
    runs = [{ name: 'Newer', path: 'other', state: 'completed' }, { ...window.watchData }];
    await action('nav:screen');
    const watched = $('#runOverview');
    check(!job && current?.external && current.path === 'legacy-run' && window.readGallery === 'legacy-run',
      'old active run not selected before newer history');
    check($('#runStep').textContent.includes('804') && $('#runETA').textContent.includes('预计') &&
      $('#watchInfo').textContent.includes('原窗口') && !canStopTask(current) && !canPause(current) &&
      !$('[data-a="pause"], [data-a="cancel"], [data-a="inherit"]'), 'observer controls');
    check(!$('main').scrollLeft && $('main').scrollWidth <= $('main').clientWidth, 'watch width');
    $('#runLogPanel').open = false;
    window.watchError = 'fixture busy';
    await refreshWatch();
    check($('#watchInfo').textContent.includes('fixture busy') && $('#runStep').textContent.includes('804') &&
      !$('#runETA').textContent, 'temporary read error lost last good data');
    window.watchError = '';
    window.watchData = { ...window.watchData, step: 814, last: { step: 814, loss: 0.2 },
      curve: [[804, 0.23], [814, 0.2]], log: 'step 814', stale: true };
    await refreshWatch();
    check(watched === $('#runOverview') && !$('#runLogPanel').open && $('#runLog').textContent === 'step 814' &&
      $('#runLoss').textContent.includes('814') && $('#watchState').textContent.includes('等待') &&
      !$('#runETA').textContent, 'poll lost reader state, stalled or fixed-size chart');
    window.watchData = { ...window.watchData, step: 1220, last: { step: 1220 },
      state: 'completed', follow: false, stale: false };
    await refreshWatch();
    check($('#watchState').textContent === '已完成' && !$('#runETA').textContent &&
      runs[1].state === 'completed', 'completion not reflected');
    window.deferRead = true;
    const late = refreshWatch();
    await action('watchClose');
    window.finishRead();
    await late;
    check(current === null && page === 'clock' && !job, 'late read reopened closed monitor');
    window.deferRead = false;
    window.chosenRun = 'legacy-run';
    env = { installed: false, setup: true };
    go('screen');
    check(!!$('aside [data-a="nav:screen"]') && !!$('header [data-a="watchPick"]'), 'no lightweight monitor');
    await action('watchPick');
    check(window.watchRoute === 'setupInspect', '2.3.0 bootstrap must use its read-only inspection endpoint');
    check(current?.path === 'legacy-run' && !$('#kgGallery') && $('#runPhotos').textContent.includes('samples'),
      'view without training environment');
    env.watch = true;
    await refreshWatch();
    check(window.watchRoute === 'watchRun', 'new host read-only route');
    await action('watchClose');
    check(current === null && !job && page === 'screen', 'closing watch changed training');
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
