'use strict';
const $ = (s) => document.querySelector(s),
  all = (s) => [...document.querySelectorAll(s)];
const esc = (s) =>
  String(s ?? '').replace(
    /[<>"'&]/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' })[c],
  );
const icons = {
  slider: 'M3 12h6m6 0h6 M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M3 6h5 M16 6h5m-2.5-2.5v5 M12 18v2',
  search: 'M18 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0M16 15l5 6',
  studio: 'M3 4h18v16H3z M3 16l5-5 4 4 3-3 6 6 M15 8a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0',
  lab: 'M4 19h16M6 15V9h3v6M12 15V4h3v11M18 15v-4h3v4',
  home: 'M3 10 12 3l9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1Z',
  train: 'M3 7h6m6 0h6M3 17h11m5 0h2 M15 7a3 3 0 1 1-6 0 3 3 0 1 1 6 0M19 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  screen: 'M3 5h18v13H3zM8 21h8m-4-3v3M6 13l4-4 3 3 5-5',
  clock: 'M3 12a9 9 0 1 0 3-6.7L3 8m0-5v5h5m4-1v5l3 2',
  gauge: 'M4 19a10 10 0 1 1 16 0zM12 14l5-6M5 13h1m6-8v1M7 8l1 1',
  disk: 'M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0M4 6v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0',
  gear: 'M10 3h4l1 2 2 1 2-.3 2 3-1 2v2l1 2-2 3-2-.2-2 1-1 2h-4l-1-2-2-1-2 .2-2-3 1-2v-2l-1-2 2-3 2 .3 2-1ZM15.5 12a3.5 3.5 0 1 0-7 0 3.5 3.5 0 1 0 7 0',
  gpu: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  activity: 'M2 12h5l3-8 4 16 3-8h5',
  heat: 'M9 14V5a3 3 0 0 1 6 0v9a5 5 0 1 1-6 0M12 10v7m0 0v1',
  mem: 'M2 5h20v12H2zM5 17v3m4-3v3m6-3v3m4-3v3M6 9v4m4-4v4m4-4v4m4-4v4',
  folder: 'M2 6a2 2 0 0 1 2-2h5l3 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2ZM3 10h18',
  cube: 'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5',
  layers: 'M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  sun: 'M16 12a4 4 0 1 0-8 0 4 4 0 1 0 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1',
  moon: 'M21 14a9 9 0 0 1-11-11 9 9 0 1 0 11 11Z',
  check: 'M4 12l5 5L20 6',
  down: 'M3 16v4h18v-4M12 3v12m-5-5 5 5 5-5',
  play: 'M6 4l13 8-13 8Z',
  pause: 'M8 5h2v14H8zM14 5h2v14h-2z',
  stop: 'M5 5h14v14H5z',
  plus: 'M12 4v16M4 12h16',
  next: 'M9 5l7 7-7 7',
  back: 'M15 5l-7 7 7 7',
  arrow: 'M4 12h16m-7-7 7 7-7 7',
  mini: 'M4 12h16',
  max: 'M5 5h14v14H5z',
  exit: 'M5 5l14 14M19 5 5 19',
  info: 'M22 12a10 10 0 1 0-20 0 10 10 0 1 0 20 0M12 11v5m0-9v.5',
  refresh: 'M20 9a8.5 8.5 0 1 0 .1 6M20 4v5h-5',
  shield: 'M12 2l8 3v7q0 6-8 10-8-4-8-10V5ZM8 12l3 3 5-6',
  save: 'M4 3h13l4 4v14H3V3z M8 3v6h8V3M7 21v-7h10v7',
  tools: 'M21 5l-4 4-3-3 4-4a6 6 0 0 0-8 7l-7 8a3 3 0 0 0 4 4l8-8a6 6 0 0 0 6-8Z',
};
const icon = (k) =>
  `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[k]}"/></svg>`;
const logo = `<svg viewBox="0 0 44 44" fill="none"><rect width="44" height="44" rx="14" fill="#087f71"/><circle cx="30.5" cy="12" r="4.2" fill="#ffce79"/><path d="M4 32 17.4 10 26 24l-4 6-4.6-8-6 10z" fill="#fff"/><path d="M17 32 28 15.5 40 32h-8l-4-6.5-4.6 6.5Z" fill="#8de5cb"/></svg>`;
const tile = (k, c = '') => `<span class="tile ${c}">${icon(k)}</span>`;
const btn = (a, t, k = '', cl = 'btn', extra = '') =>
  `<button type="button" class="${cl}" data-a="${a}" ${extra}>${k ? icon(k) : ''}${esc(t)}</button>`;
const ib = (a, k, title) => btn(a, '', k, 'icon', `title="${title}" aria-label="${title}"`);
const note = (s, warn = false) =>
  `<div class="note ${warn ? 'warn' : ''}">${icon('info')}<span>${esc(s)}</span></div>`;
const kv = (k, v) => `<div class="kv"><span>${esc(k)}</span><strong>${esc(v ?? '—')}</strong></div>`;
const pill = (s, c = '') => `<span class="pill ${c}">${esc(s)}</span>`;
const empty = (h, p, a = '') => `<div class="empty">${icon('layers')}<h3>${h}</h3><p>${p}</p>${a}</div>`;
const stat = (k, v, u = '') =>
  `<div class="mini"><small>${esc(k)}</small><div class="stat cut">${esc(v)} <small>${u}</small></div></div>`;
const fmt = (n, p = 2) => (n != null && Number.isFinite(+n) ? (+n).toFixed(p) : '—');
const day = (d) =>
  new Date(d).toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  });
const pct = (a, b) => (b ? Math.max(0, Math.min(100, (100 * a) / b)) : 0);
const track = (n) => `<div class="track"><i style="width:${n}%"></i></div>`;
const stateNames = {
  completed: '已完成',
  failed: '失败',
  draft: '草稿',
  running: '进行中',
  starting: '准备中',
  cancelled: '已停止',
  unknown: '未知',
  stopping: '停止中',
  paused: '已暂停',
};
const stateTag = (s) =>
  pill(
    stateNames[s] || s,
    s === 'completed' ? '' : s === 'failed' ? 'fail' : s === 'running' ? 'warn' : 'gray',
  );
const navs = {
  setup: '安装与修复',
  slider: '滑块训练',
  studio: '数据工坊',
  lab: '硬件测试中心',
  home: '启动台',
  train: '训练配置',
  screen: '实时监控',
  clock: '运行记录',
  gauge: '性能测试',
  disk: '缓存管理',
  shield: '环境诊断',
  gear: '启动器设置',
};
const titles = {
  setup: '安装与修复',
  sliderPlan: '检查滑块方案',
  sliderTrain: '滑块任务',
  inspectData: '扫描素材',
  splitData: '复制图集',
  precision: '内核精度验证',
  formats: '格式快测',
  plan: '分析分层方案',
  gpu: '显卡快测',
  doctor: '环境诊断',
  train: '正式训练',
  audit: '缓存核验',
  migrate: '索引迁移',
  fill: '补全缓存',
  validate: '配置校验',
  smoke: '训练冒烟测试',
  tune: '自动调优',
};
let env = { hardware: [] },
  form = {},
  runs = [],
  pausedItems = [],
  pkg = {},
  optim = [],
  current = null,
  cache = null,
  diag = null,
  job = null,
  latest = null,
  seq = 0;
let page = 'home',
  section = 'base',
  mode = 'gpu',
  theme = localStorage.theme || 'light',
  reports = [],
  test = null,
  toastHandle,
  waiting = new Map(),
  devices = [],
  loading = true;
const bridge = window.chrome.webview;
function rpc(action, data = {}, onUpdate = null) {
  let id = ++seq;
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject, onUpdate });
    bridge.postMessage({ id, action, ...data });
  });
}
bridge.addEventListener('message', ({ data: { id, result, error, update } }) => {
  let q = waiting.get(id);
  if (!q) return;
  if (update) {
    q.onUpdate?.(update);
    return;
  }
  waiting.delete(id);
  if (error) q.reject(Error(error));
  else q.resolve(result);
});
function toast(s) {
  clearTimeout(toastHandle);
  $('#toast').textContent = s;
  $('#toast').style.display = 'block';
  toastHandle = setTimeout(() => ($('#toast').style.display = 'none'), 3200);
}
function ask(title, body, ok = '确定', cancel = true) {
  const d = $('dialog');
  if (d.open) d.close();
  d.innerHTML = `<h2>${esc(title)}</h2><p>${esc(body)}</p><form method="dialog" class="row">${cancel ? '<button class="btn" value="no" autofocus>取消</button>' : ''}<button class="primary" value="yes">${esc(ok)}</button></form>`;
  d.returnValue = '';
  d.showModal();
  return new Promise((r) => (d.onclose = () => r(d.returnValue === 'yes')));
}
function themeSet(next) {
  theme = next;
  localStorage.theme = theme;
  document.documentElement.classList.toggle('dark', theme === 'dark');
  rpc('theme', { path: theme });
  header();
  if ($('#mountains')) landscape($('#mountains'), theme === 'dark');
}
const gpu = () => devices.find((x) => x.index === String(form.gpu_index)) || {};
const model = () => String(gpu().name || '未检测到 NVIDIA 显卡').replace(/^NVIDIA (GeForce )?/, '');
function nav() {
  const item = (k) => btn('nav:' + k, navs[k], k === 'setup' ? 'shield' : k, 'nav ' + (k === page ? 'chosen' : ''));
  $('aside').innerHTML = `<div class="brand">${logo}<div><b>琥珀炉</b><span>KOHAKU MOSS</span></div></div>
 <div class="navlabel">工作空间</div>${item('home')}${env.installed ? item('train') + item('slider') + item('studio') + item('screen') + item('clock') : env.watch || env.setup ? item('screen') : ''}
 <div class="navlabel">工具</div>${item('gauge')}${item('lab')}${env.installed ? item('disk') + item('shield') : ''}
 <div class="grow"></div>${env.setup === true ? item('setup') : ''}${item('gear')}<div class="foot"><div class="row"><i class="dot ${devices.length ? '' : 'dim'}"></i>${env.installed ? '训练环境已就绪' : env.setup ? '待安装环境' : '显卡测试'}<span class="grow"></span>v${esc(workVersion())}</div></div>`;
}
function header() {
  const pick = page === 'screen' || page === 'clock'
    ? btn('watchPick', '选择训练目录', 'folder', 'btn', 'title="只读查看旧版训练，选择含 config.json 的任务输出目录"') : '';
  $('header').innerHTML =
    `<h2 class="grow">${navs[page]}</h2><span id="workbenchBadge">${updateBadge()}</span>${pick}${page === 'train' ? viewSelector() : ''}<div class="tabs theme">${['sun', 'moon'].map((k, i) => btn('color:' + i, '', k, (theme === 'dark') === !!i ? 'active' : '', `title="${i ? '深色' : '浅色'}主题" aria-label="${i ? '深色' : '浅色'}主题"`)).join('')}</div>
 <div class="controls">${ib('mini', 'mini', '最小化')}${ib('max', 'max', '最大化 / 还原')}${ib('exit', 'exit', '关闭')}</div>`;
}
function hardware() {
  const g = gpu(),
    used = fmt(+g.used / 1024, 1),
    total = fmt(+g.total / 1024, 1);
  return `<div class="metric">${tile('gpu')}<div class="grow"><small>计算设备</small><div class="gpuName cut" title="${esc(g.name)}">${esc(model())}</div></div></div>
 <div class="metric">${tile('mem', 'blue')}<div class="grow"><small>显存占用</small><div class="stat">${used} <small>/ ${total} GiB</small></div>${track(pct(+g.used, +g.total) || 0)}</div></div>
 <div class="metric">${tile('activity', 'violet')}<div><small>GPU 利用率</small><div class="stat">${fmt(g.load, 0)} <small>%</small></div></div></div>
 <div class="metric">${tile('heat', 'warm')}<div><small>温度</small><div class="stat">${fmt(g.temp, 0)} <small>°C</small></div></div></div>`;
}
const hw = () => `<div class="hardware box">${hardware()}</div>`;
function record(r, i) {
  return `<button class="records" data-a="detail:${i}"><div class="row cut">${tile('layers', ['', 'blue', 'violet'][i % 3])}<div class="grow"><b class="cut">${esc(r.name)}</b><small>${esc(r.algo)} · Rank ${esc(r.dim ?? '—')}　 ${day(r.updated * 1000)}</small></div></div><span class="nsteps num">${esc(r.step)} 步</span>${stateTag(r.state)}${icon('next')}</button>`;
}
function isTraining(t) {
  return t?.act === 'train' || t?.act === 'sliderTrain';
}
function canPause(t) {
  return isTraining(t) && !t.external && t.state === 'running' && t.stage === 'train' &&
    t.canPause === true && !t.cancel && !t.pausing;
}
function trainingProgress(t) {
  if (t.pausing) return '本步结束后保存进度并释放显存，请先不要关闭窗口';
  if (t.cancel) return '正在停止';
  return t.progress || '正在准备';
}
function finishEstimate(t, now = new Date()) {
  if (!isTraining(t) || t.stage !== 'train' || t.state !== 'running' || t.cancel || t.pausing)
    return null;
  if (+t.last?.step >= +t.steps) return { short: '', text: '正在保存最后的训练结果' };
  const a = t.eta;
  if (!a || !Number.isFinite(a.remaining) || a.remaining <= 0)
    return { short: '', text: '正在统计训练速度，稍后显示预计完成时间' };
  const end = new Date(now.getTime() + a.remaining * 1000);
  const day = end.toDateString() === now.toDateString() ? '' :
    new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1).toDateString() === end.toDateString()
      ? '明天 ' : (end.getMonth() + 1) + ' 月 ' + end.getDate() + ' 日 ';
  const short = day + String(end.getHours()).padStart(2, '0') + ':' + String(end.getMinutes()).padStart(2, '0');
  const minutes = Math.ceil(a.remaining / 60);
  const left = a.remaining < 60 ? a.remaining + ' 秒' : minutes < 60 ? minutes + ' 分钟' :
    Math.floor(minutes / 60) + ' 小时' + (minutes % 60 ? ' ' + minutes % 60 + ' 分钟' : '');
  const previews = !a.samplesLeft ? '' : a.sampleSeconds > 0
    ? ' · 已计入剩余 ' + a.samplesLeft + ' 轮采样' : ' · 首轮采样结束后校正出图耗时';
  return { short, text: (a.sampling ? '正在采样 · ' : '') + '预计 ' + short + ' 完成 · 还需约 ' + left + previews };
}
function estimateLine(t) {
  const e = finishEstimate(t);
  return e ? `<div class="etaLine">${icon('clock')}<span>${esc(e.text)}</span></div>` : '';
}
function pausedPanel(kind = '') {
  const items = pausedItems.filter((p) => (!kind || p.kind === kind) && p.id !== job?.resumeId);
  if (!items.length) return '';
  const off = job ? 'disabled' : '';
  return `<section class="box pausedPanel" aria-label="已暂停的训练">
   <div class="spread wrap"><h2>${icon('pause')}已暂停 <small>${items.length} 项</small></h2>
    <small>${job ? '' : '进度已保存，可以关闭窗口。'}继续时沿用原设置和显卡，不改当前表单。</small></div>
   ${items.map((item) => {
     const id = encodeURIComponent(item.id);
     const updated = Number(item.updated);
     const date = Number.isFinite(updated) && updated > 0 ? day(updated < 1e12 ? updated * 1000 : updated) : '';
     const info = [item.kind === 'slider' ? '滑块训练' : '普通训练', 'GPU ' + item.gpu, date].filter(Boolean);
     return `<div class="pausedRow">
       <div class="grow"><b class="cut" title="${esc(item.path)}">${esc(item.name)}</b>
         <small>${esc(info.join('　·　'))}</small></div>
       <div class="pausedCount">${esc(item.step)} / ${esc(item.steps)} 步${track(pct(item.step, item.steps))}</div>
       <div class="row">
         ${btn('resume:' + id, '继续训练', 'play', 'primary', off)}
         ${btn('forgetPause:' + id, '放弃', '', 'link', off+' title="移除继续入口，保留已有文件"')}
       </div></div>`;
   }).join('')}</section>`;
}

// A late list response must not overwrite a newer pause or resume result.
let pausedRevision = 0;
async function refreshPaused() {
  const rev = ++pausedRevision;
  const items = await rpc('paused');
  if (rev === pausedRevision && Array.isArray(items)) pausedItems = items;
}
function removePaused(id) {
  pausedRevision++;
  pausedItems = pausedItems.filter((p) => p.id !== id);
}
async function pauseTraining() {
  const task = job;
  if (!canPause(task)) return;
  task.pausing = true;
  updateStatus();
  if (page === 'slider') sliderProgress();
  if (page === 'screen') refreshMonitor();
  try {
    // This RPC only requests a pause. The original train/resume response owns
    // the checkpoint and is the only event that can mark the task paused.
    const accepted = await rpc('pause');
    if (accepted === false) throw Error('当前步骤无法暂停，请稍后再试。');
  } catch (e) {
    if (job !== task || task.state !== 'running') return;
    task.pausing = false;
    updateStatus();
    if (page === 'slider') sliderProgress();
    if (page === 'screen') refreshMonitor();
    toast('暂停未生效。' + e.message);
  }
}

async function finishTraining(result) {
  const task = job;
  const paused = result?.type === 'paused';
  if (paused && !result.item?.id) throw Error('未收到可继续的进度记录，请查看本次日志。');
  task.pausing = false;
  task.canPause = false;
  task.state = paused ? 'paused' : 'completed';
  task.progress = stateNames[task.state];
  if (task.resumeId) removePaused(task.resumeId);
  if (paused) {
    const item = result.item;
    removePaused(item.id);
    pausedItems.unshift(item);
    task.resumeId = item.id;
    task.last = { ...task.last, step: item.step };
    task.steps = item.steps;
    toast('已暂停并保存进度，现在可以关闭窗口。');
  }
  updateStatus();
  if (task.act === 'sliderTrain') {
    if (paused) sliderInvalidate();
    else sliderCompleted(result);
    return;
  }
  if (!paused) toast('正式训练完成');
  // A history refresh failure must never turn a saved checkpoint into a
  // reported training failure.
  try {
    runs = await rpc('history');
    // Keep an explicitly opened past record in view if a job completes behind it.
    const path = paused ? result.item.path : result.run.path;
    if (path && !current) {
      const record = await rpc('detail', { path });
      if (paused) {
        record.state = 'paused';
        record.last = { ...record.last, step: result.item.step };
      }
      if (!current) current = record;
    }
  } catch (e) {
    toast('训练状态已更新，读取运行记录失败。' + e.message);
  }
}
async function resumeTraining(item) {
  if (job) return toast('请等待当前任务完成。');
  const slider = item.kind === 'slider';
  if (slider) sliderInvalidate();
  else current = null;
  job = {
    act: slider ? 'sliderTrain' : 'train', state: 'running',
    name: item.name, steps: +item.steps, resumeId: item.id, resumeStep: +item.step,
    progress: '正在恢复训练 · GPU ' + item.gpu, curve: [], log: '',
  };
  updateStatus();
  go(slider ? 'slider' : 'screen');
  try {
    // Resume uses the saved backend snapshot. Never submit or overwrite the
    // ordinary form or the current slider draft.
    const result = await rpc('resume', {resumeId: item.id}, progress);
    await finishTraining(result);
  } catch (e) {
    job.state = job.cancel ? 'cancelled' : 'failed';
    job.pausing = false;
    job.canPause = false;
    updateStatus();
    const message = job.cancel ? '已停止任务。' : e.message;
    if (slider) {
      sliderState.error = message;
      sliderState.logDir = job.folder || '';
    }
    if (job.cancel) removePaused(item.id);
    try {
      await refreshPaused();
      if (!slider) runs = await rpc('history');
    } catch { /* Keep the last known list and the original error. */ }
    if (job.cancel) toast(message);
    else if (!slider || page !== 'slider')
      await ask('继续训练未完成', message + (job.folder ? '\n\n本地日志\n' + job.folder : ''), '关闭', false);
  } finally {
    const paused = job.state === 'paused';
    if (!slider) latest = job;
    job = null;
    updateStatus();
    draw();
    if (paused && page === (slider ? 'slider' : 'screen'))
      $('.pausedPanel')?.scrollIntoView({ block: 'start' });
    else if (slider && page === 'slider')
      $('#slStatus')?.scrollIntoView({ block: 'nearest' });
  }
}
async function forgetPaused(item) {
  if (job) return toast('请等待当前任务完成。');
  if (!(await ask('放弃继续训练', item.name + '　·　' + item.step + ' / ' + item.steps +
    ' 步\n\n将移除这条继续入口，保留现有文件。此操作无法从启动器撤销。', '放弃继续'))) return;
  if (job || !pausedItems.includes(item)) return;
  removePaused(item.id);
  draw();
  try {
    await rpc('forgetPause', {resumeId: item.id});
  } catch (e) {
    pausedRevision++;
    if (!pausedItems.some((p) => p.id === item.id)) pausedItems.unshift(item);
    draw();
    throw e;
  }
  if (latest?.resumeId === item.id && latest.state === 'paused') latest = null;
  if (current?.path === item.path && current.state === 'paused') current = null;
  toast('已移除继续入口，现有文件已保留。');
  if (item.kind === 'train') {
    try { runs = await rpc('history'); } catch { /* Refresh is also available in history. */ }
    if (!job) draw();
  }
}
function home() {
  const full = env.installed;
  return `<div class="hero"><canvas id="mountains"></canvas><div class="eyebrow">${full ? 'TRAINING STUDIO' : 'GPU BENCHMARK'}　/　02</div>
 <h1>Kohaku Moss</h1><p>琥珀炉　·　${full ? 'MOSS-Image 训练工作台' : '显卡性能测试'}</p><div class="row">
 ${full ? btn('nav:train', '新建训练', 'plus', 'primary') + btn('nav:gauge', '性能测试', 'gauge') : btn('start:gpu', '开始快测', 'play', 'primary') + btn('nav:gauge', '查看结果', 'activity')}</div></div>
 ${full ? pausedPanel() : ''}${hw()}${
   !full
     ? portable()
     : `<div class="sides"><div class="grow box listbox">
 <div class="spread" style="margin-bottom:13px"><h2>最近训练</h2>${btn('nav:clock', '全部记录', '', 'link').replace('</button>', icon('next') + '</button>')}</div>
 ${runs.slice(0, 3).map(record).join('') || empty('暂无训练记录', '选择模型和图集，创建第一个训练任务。')}</div>
 <div class="box listbox side"><div class="spread"><h2>训练环境</h2>${pill(pkg.commit || '本地', 'gray')}</div>
 <div class="kvs">${kv('PyTorch', pkg.torch)}${kv('Triton', pkg['triton-windows'])}${kv('TileLang', pkg.tilelang)}${kv('KohakuVault', pkg.kohakuvault)}</div>${btn('nav:shield', '环境诊断', 'shield')}</div></div>`
 }`;
}
function portable() {
  return `<div class="box pad"><div class="spread"><h2>本机测试</h2>${pill('无需模型')}</div><p>使用 CUDA 验证 FP16 计算与显存读写。结果保存在本机，可导出 JSON 与其他设备对照。</p>${test ? reportView(test) : `<div class="grid cols3 top">${stat('测试轮数', '2 + 7', '预热 / 测量')}${stat('测试数据', '256', 'MiB 双缓冲')}${stat('显卡驱动', gpu().driver || '—')}</div>`}</div>`;
}

const sets = { base: '基本设置', memory: '显存与性能', data: '图集与缓存', sample: '采样与导出' };
const choices = {
  loraplus_ratio: { 1: '关闭 · 同一学习率', 2: '2 倍', 4: '4 倍', 8: '8 倍', 16: '16 倍' },
  protect: { off: '按基础精度', auto: '静态 · 保护 Q 或 O', adaptive: '自适应 · 逐层实测', adaptive2: '自适应 2.0 · 逐层分配' },
  residual: { off: '关闭', mse: '逐行残差补偿' },
  refine: { off: '保持当前精度', tail: 'INT8 → 原始 BF16' },
  mlp_kernel: { off: '原生内核', verified: 'MLP 融合 · 校验后择优' },
  lora_kernel: { off: '原生内核', verified: 'LoRA 融合 · 校验后择优' },
  checkpoint_plan: { off: '沿用训练器', selective: '选择性 · 按显存保留' },
  cuda_rows: { off: '原生内核', verified: '自研 CUDA · 校验后择优' },
  fwd_kernel: { off: '原生内核', verified: '融合矩阵前向 · 校验后择优' },
  opt_fuse: { off: '训练器默认', verified: '融合裁剪与更新 · 校验后择优' },
  attn_reuse: { off: '重新计算', adaptive: '按显存余量复用' },
  token_plan: { fixed: '顺序组批', adaptive: '按实际长度自适应' },
  lr_control: { fixed: '沿用学习率计划', feedback: '按损失和梯度反馈' },
  dx_kernel: { off: '原生内核', verified: '融合矩阵反向 · 校验后择优' },
  attn_grad: { off: '原生内核', verified: '分块注意力反向 · 校验后择优' },
  rank_plan: { fixed: '统一 Rank', auto: '按权重谱分配 Rank' },
  slot_plan: { fixed: '使用上方设置', auto: '开训前估算', dynamic: '训练中动态调整', joint: '联合显存调度' },
  compare_formats: { off: '当前格式 + INT8 双反向', on: '跨格式 · BF16 / INT8 / FP8' },
  split_pct: { 5: '5%', 10: '10%', 15: '15%', 20: '20%', 25: '25%', 30: '30%' },
  algorithm: { lora: 'LoRA', dora: 'DoRA', full: '全量微调' },
  precision: ['bf16', 'fp16'],
  variant: ['base', 'sft'],
  memory: {
    balanced: '均衡',
    low: '低显存',
    minimal: '最低占用',
    speed: '速度优先',
    auto: '自动选择',
  },
  base_precision: { int8:'INT8 · 压缩权重', auto:'自动', compute:'跟随训练精度', fp8:'FP8', fp8_compute:'FP8 计算', mxfp8:'MXFP8' },
  stream_override: { balanced_ring: '平衡模式使用环形加载', ring: '环形加载', none: '跟随策略' },
  batching: { tokens: '按 Token 组批', count: '固定张数' },
  int8_compute: { off: '关闭', on: '开启' },
  int8_dgrad: { int8: 'INT8 · 8 位反向', '16bit': '16 位反向' },
  metrics: { debug: '完整显存明细', bench: '记录显存峰值', train: '仅训练指标' },
  kernel: { auto: '自动选择', eager: 'PyTorch SDPA' },
  step_sync: { step: '逐步同步', deferred: '延迟同步' },
  tune: { table: '自动调优', off: '关闭新调优' },
  caption: { nl: '自然语言', tags: '标签', mix_nl: '混合标注' },
  txt_as: { nl: '自然语言', tags: '标签' },
  overlong: ['drop_tokens', 'drop', 'truncate_text'],
  cache: ['offline', 'online', 'off'],
  cache_action: { build: '自动补全缺失项', skip: '跳过构建' },
  schedule: { constant: '恒定', cosine: '余弦衰减' },
  text_precision: ['int8', 'compute', 'auto', 'fp8'],
  text_dtype: ['bf16', 'fp16', 'auto'],
  quant_group: ['0', '64', '128'],
  text_memory: ['auto', 'ring', 'offload', 'resident'],
  vae_dtype: ['bf16', 'fp16', 'fp32', 'auto'],
  train_text_refiner: { False: '关闭', True: '开启' },
  sample_at_start: { off: '关闭', on: '开启' },
  fused_qkv: { off: '分开保存', on: '融合保存', auto: '跟随权重' },
  save_format: { both: 'ComfyUI + HF', comfy: 'ComfyUI', hf: 'HF', none: '不导出' },
  test_steps: ['4', '6', '8', '12', '16', '24', '32'],
};
let models = [];
const directory = {
  dataset: '图集文件夹',
  weights: '权重根目录',
  output: '输出目录',
  cache_dir: '缓存目录',
  init_from: '继承检查点',
};
function field(k, t, wide = false, placeholder = '') {
  let v = form[k] ?? (k === 'loraplus_ratio' ? '1' : ''),
    opts = choices[k];
  if (k === 'optimizer') opts = Object.fromEntries(optim.map(name => [name, optimizerName(name)]));
  if (k === 'gpu_index') opts = Object.fromEntries(devices.map((g) => [g.index, g.index + '  ·  ' + g.name]));
  if (k === 'transformer') opts = { '': '自动选择', ...Object.fromEntries(models.map((m) => [m, m])) };
  if (k === 'target_area')
    opts = {
      '': '跟随分辨率',
      ...Object.fromEntries(
        [512, 640, 768, 896, 1024, 1152, 1280, 1536].map((x) => [
          x * x,
          x + ' × ' + x + '  ·  ' + (x * x).toLocaleString(),
        ]),
      ),
    };
  let node;
  if (opts) {
    const entries = Array.isArray(opts) ? Object.fromEntries(opts.map((x) => [x, x])) : { ...opts };
    if (!(v in entries)) entries[v] = v || '—';
    const reason = inactiveField(k);
    const inactive = reason.length > 13 ? '未启用 · 查看说明' : reason;
    node = `<select data-k="${k}" ${reason ? `disabled title="${esc(reason)}" aria-description="${esc(reason)}"` : ''}>${reason ? '<option selected>' + esc(inactive) + '</option>' : Object.entries(entries)
      .map(
        ([x, label]) =>
          `<option value="${esc(x)}" ${String(x) === String(v) ? 'selected' : ''}>${esc(label)}</option>`,
      )
      .join('')}</select>`;
  } else if (k === 'sample_negative') {
    node = `<textarea data-k="${k}" placeholder="可选">${esc(v)}</textarea>`;
  } else {
    node = `<input data-k="${k}" value="${esc(v)}" placeholder="${esc(placeholder)}" autocomplete="off" spellcheck="false">`;
    if (directory[k]) node = `<div class="row">${node}${ib('browse:' + k, 'folder', '选择文件夹')}</div>`;
  }
  return `<label class="field ${wide ? 'wide' : ''}"><span>${esc(t || directory[k])}</span>${node}</label>`;
}
function fields(h, spec, cols = 3) {
  return `<div class="box pad form"><h2>${h}</h2><div class="grid cols${cols}">${spec.map((args) => field(...args)).join('')}</div></div>`;
}
const promptRows = () => {
  try {
    return JSON.parse(form.sample_prompts) || [];
  } catch {
    return [];
  }
};
function prompts() {
  return `<div class="box pad"><div class="spread"><h2>采样提示词</h2>${btn('addprompt', '添加', 'plus')}</div>
 ${
   promptRows()
     .map(
       (
         r,
         i,
       ) => `<div class="row top"><label class="field grow">提示词 ${i + 1}<textarea data-p="${i}" spellcheck="false">${esc(r.prompt)}</textarea></label>
 <label class="field" style="width:145px">种子<input data-s="${i}" value="${esc(r.seed)}"></label>${ib('delprompt:' + i, 'exit', '移除提示词')}</div>`,
     )
     .join('') || note('开启采样前请至少添加一条提示词。')
 }</div>`;
}
function train() {
  if (skillView === 'simple') return simpleTrain();
  let content = '';
  if (section === 'base')
    content =
      fields(
        '项目与权重',
        [
          ['run_name', '运行名称'],
          ['gpu_index', '训练设备'],
          ['weights', '模型根目录', true, '包含 diffusion_models、text_encoders 和 vae 的文件夹'],
          ['transformer', 'DiT 权重'],
          ['variant', '底模版本'],
          ['dataset', null, true],
          ['output', null, true, '默认保存到 runs / moss'],
        ],
        2,
      ) +
      fields('训练参数', [
        ['algorithm', '训练类型'],
        ['steps', '总步数'],
        ['lr', '学习率'],
        ['dim', 'Rank'],
        ['alpha', 'Alpha'],
        ['precision', '训练精度'],
        ['optimizer', '优化器'],
        ['loraplus_ratio', 'LoRA+ 输出学习率'],
        ['schedule', '学习率策略'],
        ['warmup', '预热步数 / auto'],
        ['grad_acc', '梯度累积'],
        ['seed', '训练种子'],
        ['train_text_refiner', '文本精炼层'],
      ]) + optimizerHelp();
  if (section === 'memory')
    content =
      fields('组批与显存', [
        ['memory', '显存策略'],
        ['base_precision', '基础模型精度'],
        ['batching', '组批方式'],
        ['max_tokens', 'Token 预算'],
        ['batch_size', '固定组批张数'],
        ['stream_override', '权重流式加载'],
        ['stream_resident', ['dynamic', 'joint'].includes(form.slot_plan) ? 'GPU 起始槽位上限' : 'GPU 驻留槽位'],
        ['int8_compute', 'INT8 矩阵计算'],
        ['int8_dgrad', 'INT8 反向计算'],
      ]) +
      planView() +
      fields('内核与监控', [
        ['kernel', '注意力内核'],
        ['tune', '内核调优'],
        ['step_sync', '优化器同步'],
        ['metrics', '显存记录等级'],
        ['log_every', '记录间隔（步）'],
      ]) +
      note('底模精度决定权重怎么存。INT8 矩阵计算关闭时，反向设置不生效。开启后会改变数值精度，建议先做短训对照。');
  if (section === 'data')
    content =
      fields('输入与尺寸', [
        ['dataset', null, true],
        ['resolution', '参考分辨率'],
        ['target_area', '目标面积'],
        ['overlong', '超长样本'],
        ['txt_as', 'TXT 读取方式'],
        ['caption', '提示词模板'],
        ['caption_variants', '标注变体数'],
      ]) +
      fields('缓存与编码器', [
        ['cache_dir', null, true, '默认使用图集下的 cache 文件夹'],
        ['cache', '缓存模式'],
        ['cache_action', '启动时处理'],
        ['vae_dtype', 'VAE 精度'],
        ['text_dtype', '文本计算精度'],
        ['text_precision', '文本权重精度'],
        ['quant_group', '量化分组'],
        ['text_memory', '文本驻留方式'],
        ['text_ahead', '预取批数'],
        ['latent_batch', '图像编码批量'],
        ['text_batch', '文本编码批量'],
      ]) +
      note('在线编码或不使用缓存时，请把启动时处理设为跳过构建。更改尺寸、标注或编码器后可重新核验。');
  if (section === 'sample')
    content =
      fields('保存与继承', [
        ['save_every', '保存间隔（0 关闭）'],
        ['keep_last', '保留数量（0 全部）'],
        ['save_format', '导出格式'],
        ['fused_qkv', 'QKV 保存方式'],
        ['init_from', '初始权重 · 可选', true, '仅继承检查点权重，重新开始优化器和学习率计划'],
      ]) +
      fields('训练中采样', [
        ['sample_every', '每隔几步出图（0 关闭）'],
        ['sample_at_start', '训练前基准图'],
        ['sample_batch', '同时生成张数（0 全部）'],
        ['sample_width', '宽度'],
        ['sample_height', '高度'],
        ['sample_steps', '单张图的推理步数'],
        ['sample_cfg', 'CFG'],
        ['sample_columns', '拼图列数（0 关闭）'],
        ['sample_negative', '负面提示词', true],
      ]) +
      prompts() +
      note(
        '每条提示词每轮出一张图。采样批量只影响同时生成几张，推理步数只影响单张图的生成过程。训练中的图片会自动显示在「实时监控」。',
      );
  return `<div class="spread sticky wrap"><div class="tabs">${Object.entries(sets)
    .map(([k, v]) => btn('tab:' + k, v, '', section === k ? 'active' : ''))
    .join('')}</div>
 <div class="actions">${btn('save', '保存配置', 'save', 'ghost')}${btn('start:validate', '校验', 'check')}${btn('start:train', '开始训练', 'play', 'primary')}</div></div>
 <div class="kgTrain" data-section="${section}"><div class="kgForm vstack">${content}${section === 'base' ? '<section id="kgCurve" class="box kgCard">' + guideCurve() + '</section>' : ''}</div>${guideSidebar()}</div>`;
}
function reportName(r) {
  const name = titles[r.type];
  if (r.type !== 'smoke') return name;
  const f = r.results?.[0]?.form;
  if (!f) return name;
  if (f.slot_plan === 'dynamic' && f.checkpoint_plan === 'off' && f.protect === 'off' &&
    f.refine === 'off' && f.residual === 'off' && f.token_plan === 'fixed' && f.lr_control === 'fixed' &&
    f.attn_reuse === 'adaptive' && ['mlp_kernel', 'lora_kernel', 'fwd_kernel', 'opt_fuse'].every(k => f[k] === 'verified'))
    return name + ' · 四项＋融合';
  const enhanced = f.slot_plan === 'joint' && f.checkpoint_plan === 'selective' &&
    f.mlp_kernel === 'verified' && f.lora_kernel === 'verified' && f.attn_reuse === 'adaptive';
  if (enhanced && f.protect === 'adaptive2' && f.residual === 'mse' && f.refine === 'tail')
    return name + ' · 精度与加速七项';
  if (enhanced && f.base_precision === 'compute' && r.precision === 'bf16')
    return name + ' · BF16 加速';
  if (enhanced && f.protect === 'off' && f.refine === 'off' && f.residual === 'off' &&
    f.fwd_kernel === 'verified' && f.opt_fuse === 'verified' && f.token_plan === 'fixed' && f.lr_control === 'fixed')
    return name + ' · 性能增强';
  return name;
}
function reportView(r) {
  if (!r) return '';
  let tools = `<div class="spread top"><small>${esc(r.model || r.gpu)}　·　${day(r.date)}</small>${btn('export', '导出 JSON', 'down')}</div>`;
  if (r.type === 'gpu')
    return `<div class="grid top">${[
      ['FP16 矩阵运算', r.tf, 'TFLOPS'],
      ['显存读写', r.gb, 'GB/s'],
    ]
      .map(
        ([s, v, u]) =>
          `<div class="mini"><small>${s} · 中位数</small><div class="testVal">${fmt(v[0])} <small>${u}</small></div><small>${fmt(v[1])} – ${fmt(v[2])} ${u}</small></div>`,
      )
      .join('')}</div>
 <p>两项计算结果校验通过。数据仅代表本测试内核的表现。</p>${tools}`;
  let out = `<table class="top"><thead><tr><th>组别</th><th>Token / 槽位</th><th>秒 / 步</th><th>Token/s</th><th>设备占用¹</th><th>分配峰值</th></tr></thead><tbody>`;
  for (let x of r.results) {
    let o = x.form;
    out += `<tr><td>${esc(x.label)}</td><td>${r.batching === 'tokens' ? esc(o.max_tokens) : esc(r.batch_size) + ' 张'} / ${o.stream_override === 'none' || (o.stream_override === 'balanced_ring' && o.memory !== 'balanced') ? '自动' : esc(o.stream_resident)}</td>${x.ok ? `<td>${fmt(x.step_time)}</td><td><b>${fmt(x.tokens_per_s, 0)}</b></td><td>${fmt(x.devicePeak)} GiB</td><td>${fmt(x.peak)} GiB</td>` : `<td colspan="4" class="bad">${esc(x.reason)}</td>`}</tr>`;
  }
  out +=
    '</tbody></table><small>¹ 全卡占用为日志中的最大采样值，包含其他进程。分配峰值仅计训练进程。步时和吞吐取跳过首步后的中位数。</small>';
  if (r.type === 'smoke' && r.results.length === 1) {
    const x = r.results[0];
    if (x.ok && x.totalSec > 0) {
      out += `<div class="labStat top">
        ${stat('累计步时', fmt(x.totalSec, 2), '秒')}${stat('总量吞吐', fmt(x.overallTokensPerSec, 0), 'Token/s')}
        ${stat('图像 Token 总数', fmt(x.totalTokens, 0), '')}${stat('步时 P95', fmt(x.stepP95, 3), '秒')}
      </div>`;
      out += lack(`计入预热后的 ${x.steps} 步，共 ${x.totalSamples} 个样本。总量吞吐按图像 Token 总数除以累计步时计算，${x.runtime?.precision?.switchedAt ? '包含切换到 BF16 的耗时，' : ''}不含开训前加载和校验。`);
    }
  }
  if (r.protocol === 'KM-TRAIN-1') out += accelerationView(r) + metricsTable(r);
  if (r.type === 'tune' && Object.keys(r.picks).length)
    out += `<div class="grid cols3 top">${Object.entries({ eco: '省显存', balanced: '均衡', speed: '极速' })
      .map(([k, v]) => {
        let pick = r.results.find((x) => x.id === r.picks[k]);
        return pick
          ? `<button class="cardbtn" data-a="apply:${pick.id}"><b>${v === pick.label ? v : v + ' · ' + esc(pick.label)}</b><small>${fmt(pick.tokens_per_s, 0)} tok/s　${fmt(pick.devicePeak)} GiB</small><span class="ok">应用到表单 →</span></button>`
          : note('没有满足显存余量的均衡方案。');
      })
      .join('')}</div>`;
  return out + tools;
}
function gauge() {
  const info = {
    gpu: [
      '显卡快测',
      'gpu',
      '无需模型',
      '测量 FP16 矩阵运算和显存读写，预热 2 轮后取 7 轮中位数。仅测试显卡，不代表训练速度。',
    ],
    smoke: [
      '训练冒烟',
      'activity',
      '当前配置',
      '使用当前模型与最多 16 张图的缓存副本运行真实前向、反向和优化器更新。预热 1 步，不采样、不保存模型。',
    ],
    tune: [
      '自动调优',
      'gauge',
      '多组短训',
      '用相同数据对照 Token 预算、驻留槽位与注意力内核。INT8 底模另测矩阵计算开关。省显存按占用排序，均衡优先保留 6% 显存，极速按吞吐排序。',
    ],
  };
  const desc = info[mode][3];
  const available = reports.map((r, i) => ({ r, i })).filter(({ r }) => r.type === mode);
  return (
    hw() +
    `<div class="box pad vstack"><div class="spread"><h2>选择测试</h2>${pill(env.installed ? '本地训练版' : '无需安装环境')}</div>
 ${
   env.installed
     ? `<div class="grid cols3">${Object.entries(info)
         .map(
           ([k, [t, i, d]]) =>
             `<button class="cardbtn ${mode === k ? 'active' : ''}" data-a="mode:${k}"><div class="spread" style="width:100%"><div class="row">${icon(i)}<b>${t}</b></div>${k === mode ? icon('check') : ''}</div><small>${d}</small></button>`,
         )
         .join('')}</div>`
     : ''
 }
 <div class="spread wrap"><div class="benchlead grow">${desc}</div>${btn('start:' + mode, '开始' + (mode === 'gpu' ? '快测' : mode === 'smoke' ? '短训' : '调优'), 'play', 'primary')}</div>
 <div class="grid ${mode === 'gpu' ? '' : 'cols3'}">${field('gpu_index', '测试设备')}
 ${mode === 'gpu' ? stat('驱动', gpu().driver || '—') : field('test_steps', '每组总步数') + `<div class="field">训练配置${btn('nav:train', (form.algorithm || '').toUpperCase() + ' · ' + form.base_precision + ' · ' + form.max_tokens + ' tokens', 'train')}</div>`}</div>
 ${mode === 'gpu' ? '' : note('短训需要已匹配的离线缓存。测试目录独立，调优结果需手动应用。短测受预热和数据差异影响。')}</div>
 ${mode === 'tune' ? `<div class="box pad vstack"><div class="spread"><h2>搜索范围</h2>${btn('nav:lab', '内核精度参考', 'lab')}</div><div class="grid">${field('compare_formats', '对照组')}${field('error_limit', '输出、梯度与损失误差上限（%）')}</div><small>采用固定矩阵对照 FP32。误差超限或缺少对照的格式不参与排名。跨格式需选择 BF16 文件。正式训练前请复测。</small></div>` : ''}
 <div class="box pad"><div class="spread"><h2>测试报告</h2>${available.length ? `<select id="reports" style="width:auto;max-width:56%">${available.map(({ r: x, i }) => `<option value="${i}" ${test === x ? 'selected' : ''}>${esc(reportName(x))} · ${day(x.date)}</option>`).join('')}</select>` : ''}</div><div id="result">${test ? reportView(test) : empty('暂无测试结果', '运行后可导出不含本机路径、图片和提示词的 JSON 报告。')}</div></div>`
  );
}
function disk() {
  return `<div class="box pad"><div class="spread wrap"><h2>离线缓存</h2><div class="row">${btn('nav:train', '训练配置', 'train') + btn('start:audit', '逐条核验', 'check', 'primary')}</div></div><div class="grid top">${field('dataset') + field('cache_dir', null, false, '默认使用图集下的 cache')}</div><p>沿用当前训练配置，根据图像尺寸、裁剪、标注变体和编码精度重新计算键并解码核验。</p></div>
 ${
   cache
     ? `<div class="grid">${['latents', 'text']
         .map((k, i) => {
           let c = cache[k],
             value = pct(c.hits, c.total);
           return `<div class="box pad vstack"><div class="spread"><div class="row">${tile(i ? 'layers' : 'cube', i ? 'blue' : '')}<h2>${i ? '文本' : '图像'}缓存</h2></div>${pill(fmt(value, 1) + '%', value === 100 ? '' : 'warn')}</div>
   <div><div class="spread"><div class="stat">${c.hits} <small>/ ${c.total} 项命中</small></div><small>${fmt(c.size / 1048576, 1)} MiB</small></div><div class="top">${track(value)}</div></div>
   <div>${kv('缺失 / 损坏', c.missing + ' / ' + c.bad)}${kv('编码规格', cache.specs[i])}</div></div>`;
         })
         .join('')}</div>`
     : ''
 }
 <div class="box pad vstack"><div class="spread"><h2>图集索引</h2>${cache ? pill({ legacy: '旧版索引', current: '当前格式', absent: '尚未创建' }[cache.index] + ' · ' + cache.images + ' 张', cache.index === 'current' ? '' : 'warn') : pill('等待核验', 'gray')}</div>
 <div class="benchlead">补全仅处理未命中的编码，损坏项需更换缓存目录。迁移会先备份旧索引并用新格式重建目录，不修改源图和标注。</div>
 <div class="row wrap">${btn('start:fill', '补全缺失缓存', 'refresh') + btn('start:migrate', '备份并迁移索引', 'disk') + btn('openCache', '打开缓存目录', 'folder', 'ghost')}</div></div>`;
}

function chart(curve) {
  const arr = (curve || []).filter((r) => r[1] != null);
  if (!arr.length) return empty('等待训练指标', '收到 metrics.jsonl 后显示损失曲线。');
  let vals = arr.map((x) => x[1]),
    lo = Math.min(...vals),
    hi = Math.max(...vals);
  let pts = vals
    .map((v, i) =>
      [(i * 1000) / Math.max(1, vals.length - 1), 130 - ((v - lo) / (hi - lo || 1)) * 120].join(','),
    )
    .join(' ');
  return `<svg class="chart" viewBox="0 0 1000 140" preserveAspectRatio="none"><defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="var(--teal)" stop-opacity=".24"/><stop offset="1" stop-color="var(--teal)" stop-opacity="0"/></linearGradient></defs>
 ${[10, 50, 90, 130].map((y) => `<path d="M0 ${y} H1000" stroke="var(--line)" stroke-dasharray="4 6"/>`).join('')}
 <polygon points="0,140 ${pts} 1000,140" fill="url(#area)"/><polyline points="${pts}" fill="none" stroke="var(--teal)" stroke-width="1.7" vector-effect="non-scaling-stroke"/></svg><div class="spread"><small>Step ${arr[0][0]}</small><small>Loss　${fmt(lo, 4)} – ${fmt(hi, 4)}</small><small>Step ${arr.at(-1)[0]}</small></div>`;
}
function vram(m) {
  if (!Number.isFinite(m.vram_device))
    return note('本记录没有显存分布。新训练可在「显存与性能」里选择完整显存明细。');
  const parts = [
    ['已分配', m.vram_allocated, '#108a78'],
    ['缓存', m.vram_cached, '#5abfb4'],
    ['碎片', m.vram_fragmented, '#efa954'],
    ['上下文', m.vram_context, '#6c98d8'],
    ['其他进程', m.vram_other, '#966ccf'],
    ['其他开销', m.vram_non_torch, '#97aab3'],
  ].filter((x) => x[1] != null);
  return `<div class="spread"><h3>最近一次显存分布</h3><b>${fmt(m.vram_device)} GiB</b></div><div class="bar top">${parts.map(([, v, c]) => `<i style="background:${c};width:${pct(v, m.vram_device)}%"></i>`).join('')}</div>
 <div class="legend">${parts.map(([k, v, c]) => `<span><i style="background:${c}"></i>${k} ${fmt(v)} GiB</span>`).join('')}</div>`;
}

function stageTimes(r, active) {
  const names = {
    validate: '校验',
    cache_latents: '图像编码',
    cache_text: '文本编码',
    train: '训练阶段（含采样）',
    sampling: '其中 · 采样生成',
  };
  let values = { ...r.durations };
  if (active && r.stage && r.elapsed) values[r.stage] = r.elapsed;
  const show = (n) =>
    n >= 60 ? Math.floor(n / 60) + ' 分 ' + Math.floor(n % 60) + ' 秒' : fmt(n, 1) + ' 秒';
  let rows = Object.entries(values)
    .filter(([k, v]) => k in names && Number.isFinite(v))
    .map(([k, v]) => stat(names[k], show(v)));
  if (!rows.length) return '';
  return `<div class="box pad"><h2>阶段耗时</h2><div class="grid cols3 top">${rows.join('')}</div></div>`;
}
function monitorRecord() {
  const live = (job || latest)?.act === 'train' ? job || latest : null;
  return current || live;
}
// A second window can observe a run, but never owns its process or controls.
const liveRecord = r => ['running', 'starting', 'stopping'].includes(r?.state);
function readExternalRun(path) {
  // The original 2.3.0 host exposes the embedded interpreter through setupInspect
  // before installation. A workbench update does not replace that executable.
  if (!env.installed && !env.watch && env.setup)
    return rpc('setupInspect', { inspect: 'trainingRun', path });
  return rpc('watchRun', { path });
}
let watchTimer, watchRevision = 0;
function scheduleWatch() {
  clearTimeout(watchTimer);
  if (page === 'screen' && current?.external && current.follow && !document.hidden)
    watchTimer = setTimeout(refreshWatch, 3000);
}
function rememberWatch(r) {
  const known = runs.find(item => item.path === r.path);
  if (known) Object.assign(known, { state: r.state, step: r.step, updated: r.updated });
}
async function refreshWatch() {
  const record = current;
  if (page !== 'screen' || !record?.external || releaseState.installed) return;
  clearTimeout(watchTimer);
  const revision = ++watchRevision;
  const refresh = $('#watchControls [data-a="watchRefresh"]');
  if (refresh) refresh.disabled = true;
  try {
    const data = await readExternalRun(record.path);
    if (revision !== watchRevision || record !== current || page !== 'screen') return;
    current = data;
    rememberWatch(data);
    refreshMonitor();
  } catch (e) {
    if (revision !== watchRevision || record !== current || page !== 'screen') return;
    // A temporarily locked log must not discard the last good progress or jump the page.
    setLabel($('#watchInfo'), '暂时无法读取，保留上次进度。' + e.message);
    updatePanel($('#watchState'), pill('等待重试', 'warn'));
    updatePanel($('#runETA'), '');
  } finally {
    if (revision === watchRevision) {
      if (refresh) refresh.disabled = false;
      scheduleWatch();
    }
  }
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) clearTimeout(watchTimer);
  else if (page === 'screen' && current?.external && current.follow) refreshWatch();
});
async function openRecord(item, manual = false) {
  const path = item.path;
  if (job?.act === 'train' && path === job.path) {
    current = null;
  } else {
    const revision = ++watchRevision;
    clearTimeout(watchTimer);
    try {
      const data = manual || liveRecord(item) ? await readExternalRun(path) : await rpc('detail', { path });
      if (revision !== watchRevision) return false;
      current = data;
      if (data.external) rememberWatch(data);
    } catch (e) {
      if (revision !== watchRevision) return false;
      scheduleWatch();
      throw e;
    }
  }
  if (album?.path === path) {
    album.follow = true;
    album.compare = false;
    album.offset = 0;
    album.selected = album.index?.rounds?.[0]?.step ?? null;
  }
  return true;
}
function watchControls() {
  return `<div id="watchControls" class="spread wrap">
    <div class="grow"><b>只读监控</b><small id="watchInfo"></small></div>
    <div class="row">${ib('watchRefresh', 'refresh', '立即刷新')}${btn('openRun', '输出目录', 'folder', 'link')}${btn('watchClose', '结束查看')}</div></div>`;
}
function watchStatus(r) {
  const stage = { validate: '校验', cache_latents: '缓存图像', cache_text: '缓存文本', train: '训练', export: '导出' }[r.stage];
  const state = r.stale ? '等待新记录' : r.state === 'unknown' ? '状态未上报' :
    r.state === 'running' && stage ? stage + '中' : stateNames[r.state];
  updatePanel($('#watchState'), pill(state, r.stale ? 'warn' : r.state === 'failed' ? 'fail' : ''));
  const label = r.follow ? '每 3 秒刷新，暂停和停止请回原窗口。' : '已停止自动刷新。';
  setLabel($('#watchInfo'), '记录更新于 ' + day(r.updated * 1000) + ' · ' + label);
}
function onLiveMonitor() {
  return page === 'screen' && job?.act === 'train' && !current;
}
let releaseLogAnchor;
function showTrainingLog() {
  // The banner always refers to the running job, even over a history record.
  if (!onLiveMonitor()) {
    current = null;
    go('screen');
  }
  releaseLogAnchor?.();
  const main = $('main'), article = $('main > article');
  const panel = $('#runLogPanel'), log = $('#runLog');
  panel.open = true;
  log.scrollTop = log.scrollHeight;
  log.focus({ preventScroll: true });
  // A resumed job can receive its first gallery, charts and log together.
  // Follow layout changes only until the reader scrolls away or leaves the log.
  const previousAnchor = main.style.overflowAnchor;
  main.style.overflowAnchor = 'none';
  let top = 0;
  const align = () => {
    const end = main.scrollHeight - main.clientHeight;
    // A smaller page clamps scrollTop. Anything higher is the reader leaving.
    if (main.scrollTop < Math.min(top, end) - 2) return unpin();
    main.scrollTop = end;
    top = main.scrollTop;
  };
  const observer = new ResizeObserver(align);
  const unpin = () => {
    observer.disconnect();
    main.style.overflowAnchor = previousAnchor;
    log.removeEventListener('blur', unpin);
    releaseLogAnchor = null;
  };
  releaseLogAnchor = unpin;
  align();
  observer.observe(article);
  observer.observe(main);
  log.addEventListener('blur', unpin);
}
function monitor() {
  const r = monitorRecord();
  const paused = r?.external || (r && r === job) ? '' : pausedPanel('train');
  if (!r)
    return (
      paused + hw() +
      (paused ? '' : `<div class="box">${empty('暂无监控任务', '旧版训练可以直接选择任务输出目录，里面应有 config.json。', env.installed ? btn('nav:clock', '运行记录', 'clock') : '')}</div>`)
    );
  const active = r === job;
  const past = !active && job?.act === 'train';
  return (
    paused +
    `<div id="runOverview" class="box pad vstack"><div class="spread wrap"><h2 class="cut" tabindex="-1">${past && !r.external ? '历史记录 · ' : ''}${esc(r.name)}</h2>${active ? pill(trainingProgress(r)) : r.external ? '<span id="watchState"></span>' : stateTag(r.state)}</div>
 ${r.external ? watchControls() : ''}
 <div><div class="spread"><small id="runStep"></small><b id="runPercent"></b></div>${track(0)}</div>
 <div id="runStats" class="grid cols4"></div><div id="runETA" class="monitorSlot"></div></div>
 <div id="runPhotos" class="monitorSlot"></div>
 <div id="runUsage" class="monitorSlot"></div>
 <div id="runMemory" class="box pad"></div>
 <div class="box pad"><h2>训练损失</h2><div class="monitorSlot" id="runLoss"></div></div>
 <div id="runRuntime" class="monitorSlot"></div>
 <div id="runTimes" class="monitorSlot"></div>${
   !active && !r.external && r.path
     ? `<div class="box pad"><div class="spread"><h2>产物与检查点</h2>${btn('openRun', '输出目录', 'folder')}</div>
 <p>${esc(r.exports?.join('　') || '暂无最终导出文件')}</p>
 <div class="row top wrap">${r.samples?.length || r.guide?.stamp ? btn('guide:photos', '查看采样图', 'studio') : ''}
 ${r.checkpoints?.length ? `<select class="grow" id="ckpt">${r.checkpoints.map((p, i) => `<option value="${i}">${esc(p.split(/[\\/]/).at(-1))}</option>`).join('')}</select>${btn('inherit', '继承权重到新任务', 'plus')}` : ''}</div></div>`
     : ''
 }
 <details id="runLogPanel" class="box pad" ${active || r.external ? 'open' : ''}><summary>任务日志</summary>
   <pre id="runLog" tabindex="0" aria-label="任务日志"></pre>
   ${active ? `<div class="row top">${btn('openTaskLog', '打开日志目录', 'folder', 'link')}<span class="grow"></span>${btn('nav:screen', '返回概览', 'screen', 'link')}</div>` : ''}
 </details>`
  );
}

// Cache what the renderer wrote, not live innerHTML. The gallery updates its
// own contents asynchronously and the reader controls the open disclosures.
const renderedPanels = new WeakMap();
function updatePanel(panel, html) {
  if (renderedPanels.get(panel) === html) return;
  const open = panel.querySelector('details')?.open;
  const focused = panel.querySelector('summary:focus');
  panel.innerHTML = html;
  renderedPanels.set(panel, html);
  const details = panel.querySelector('details');
  if (open && details) details.open = true;
  if (focused) panel.querySelector('summary')?.focus({ preventScroll: true });
}

function setLabel(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

function refreshMonitor(reset = false) {
  const r = monitorRecord(), overview = $('#runOverview');
  if (!r || !overview) return;
  const active = r === job, m = r.last || {}, step = m.step ?? r.resumeStep ?? 0;
  const percent = pct(step, r.steps);
  const following = active || (r.external && r.follow && !r.stale);
  if (r.external) {
    watchStatus(r);
    $('#runMemory').hidden = ![m.vram_device, r.devicePeak, r.peak, r.reserved].some(Number.isFinite);
  }
  if (active) setLabel(overview.querySelector('.pill'), trainingProgress(r));
  setLabel($('#runStep'), `Step ${step} / ${r.steps}`);
  setLabel($('#runPercent'), fmt(percent, 1) + '%');
  overview.querySelector('.track i').style.width = percent + '%';
  updatePanel($('#runStats'),
    stat('最新 Loss', fmt(m.loss, 5)) + stat('训练吞吐', fmt(m.tokens_per_s, 0), 'tok/s') +
    stat('单步用时', fmt(m.step_time), '秒') + stat('学习率', m.lr == null ? '—' : m.lr.toExponential(2)));
  const gallery = r.external && !env.installed ? note('当前仅查看训练记录。采样图可在输出目录的 samples 文件夹查看。') : sampleHost(r, following);
  updatePanel($('#runPhotos'), gallery);
  updatePanel($('#runETA'), following ? estimateLine(r) : '');
  sampleMount(r, following, reset);
  updatePanel($('#runUsage'), guideRunSummary(r, active));
  updatePanel($('#runMemory'), vram(m) + (r.external ? '<small>显存峰值按最近最多 800 条指标统计</small>' : '') + `<div class="grid cols3 top">${
    stat('全卡最高采样占用', fmt(r.devicePeak), 'GiB') + stat('训练进程分配峰值', fmt(r.peak), 'GiB') +
    stat('训练进程预留峰值', fmt(r.reserved), 'GiB')}</div>`);
  // Curve points are appended only once per reported step.
  const plot = $('#runLoss'), count = [r.curve?.length || 0, step, m.loss].join('/');
  if (plot.dataset.points !== count) {
    updatePanel(plot, chart(r.curve));
    plot.dataset.points = count;
  }
  updatePanel($('#runRuntime'), r.runtime ? `<div class="box pad">${runtimeView(r.runtime)}</div>` : '');
  updatePanel($('#runTimes'), stageTimes(r, active));

  if (active) $('#runLogPanel [data-a="openTaskLog"]').disabled = !(r.path || r.folder);
  const pre = $('#runLog'), log = r.log || (active ? '等待训练器输出日志…' : '暂无日志');
  if (pre.textContent !== log) {
    const y = pre.scrollTop;
    const follow = pre.scrollHeight - pre.clientHeight - y <= 2;
    pre.textContent = log;
    pre.scrollTop = follow ? pre.scrollHeight : y;
  }
}
function historyPage() {
  return pausedPanel() + `<div class="box pad"><div class="spread"><h2>训练记录　<small>${runs.length} 项</small></h2>${btn('refresh', '刷新', 'refresh')}</div>
 <input id="search" class="top" placeholder="搜索运行名称…" aria-label="搜索运行名称">
 <div id="records" class="top">${runs.map(record).join('') || empty('尚无训练记录', '新任务完成后会出现在这里。')}</div></div>`;
}
function diagnostic() {
  return (
    hw() +
    `<div class="box pad"><div class="spread"><div class="row">${tile('shield')}<h2>训练环境诊断</h2></div>${btn('start:doctor', '运行诊断', 'play', 'primary')}</div>
 <p>调用 KohakuMoss Doctor 实际编译并运行可用内核。首次编译可能需要几分钟。</p><div class="grid cols3 top">${Object.entries(
   diag?.packages || pkg,
 )
   .filter(([k, v]) => v)
   .map(([k, v]) => stat(k, v))
   .join('')}</div></div>
 ${
   diag
     ? `<div class="box pad vstack"><div class="spread"><h2>编译与运行</h2>${pill(diag.missing.length ? diag.missing.length + ' 项需处理' : '全部通过', diag.missing.length ? 'warn' : '')}</div><div>${Object.entries(
         diag.backend_status,
       )
         .map(([k, v]) => kv(k, v || '通过'))
         .join('')}</div>${diag.missing.map((x) => note(x.what + '　' + x.fix, true)).join('')}</div>`
     : ''
 }`
  );
}
function settings() {
  return `<section class="box pad workAbout"><div class="workMark">${logo}</div><div>
    <div class="row wrap"><h2>琥珀炉 <span>· Kohaku Moss</span></h2>${pill('v' + workVersion())}</div>
    <p>为 MOSS-Image 创作者打造的本地训练工作台。从整理图集、训练 LoRA 和概念滑块，到查看采样图与导出权重，都能在这里完成。</p>
    <small>训练核心　KohakuMossTrainer　·　KohakuBlueleaf</small></div></section>
    ${releaseCard()}
    <div class="box pad vstack workSettings"><div class="spread wrap"><h2>外观</h2>
      <div class="tabs">${['浅色 · 晨雾', '深色 · 月夜'].map((s,i) => btn('color:' + i, s, i ? 'moon' : 'sun', i === +(theme === 'dark') ? 'active' : '')).join('')}</div></div>
      <div class="spread wrap"><h2>本地环境</h2><div class="row">${env.setup === true ? btn('nav:setup', '安装与修复', 'shield', 'ghost') : ''}${btn('openRoot', '打开目录', 'folder')}</div></div>
      <span class="path small">${esc(env.root)}</span>
      <div class="row">${field('gpu_index', '计算设备')}${env.installed ? btn('save', '保存当前配置', 'save') : ''}</div>
      <small>训练日志保存在本机。最多保留 12 份性能报告，可手动导出。检查更新只访问你设置的 GitHub 仓库及其文件。</small>
    </div>`;
}
const views = {
  setup: () => typeof setupView === 'function' ? setupView() :
    empty('安装页面未能加载', '请检查启动器文件是否完整。', btn('nav:home', '返回启动台', 'home')),
  slider: sliderView,
  studio: dataView,
  lab: hardwareView,
  home,
  train,
  screen: monitor,
  clock: historyPage,
  gauge,
  disk,
  shield: diagnostic,
  gear: settings,
};
function draw(reset = false) {
  releaseLogAnchor?.();
  const main = $('main'), y = main.scrollTop;
  const keepHistory = !reset && page === 'screen' && $('.runtimeReport details')?.open;
  const keepSlots = !reset && page === 'screen' && $('.kgRunRow details')?.open;
  main.innerHTML = `<article class="vstack${reset ? ' enter' : ''}">${views[page]()}</article>`;
  guideMount();
  if (page === 'screen') {
    refreshMonitor(reset);
    if (keepSlots && $('.kgRunRow details')) $('.kgRunRow details').open = true;
    if (keepHistory && $('.runtimeReport details')) $('.runtimeReport details').open = true;
  }
  if ($('#mountains')) landscape($('#mountains'), theme === 'dark');
  main.scrollTop = reset ? 0 : y;
  all('[data-a^="start:"]').forEach((b) => (b.disabled = !!job));
  if (page === 'setup' && typeof setupMount === 'function') setupMount(reset);
}
function go(k) {
  watchRevision++;
  clearTimeout(watchTimer);
  if (k === 'setup' && env.setup !== true) k = 'home';
  if (k === 'studio') loadScan();
  page = k;
  nav();
  header();
  updateStatus();
  draw(true);
  scheduleWatch();
  if (k === 'train') loadModels();
  if (k === 'slider') sliderLoad();
}
function canStopTask(t) {
  return !!t && !t.cancel && !t.pausing && !t.external &&
    (!(isTraining(t) || t.act === 'setup') || !t.state || t.state === 'running');
}
function updateStatus() {
  const work = $('#work');
  if (!job) { updatePanel(work, ''); return; }
  const status = trainingProgress(job);
  // Keep the spinner and controls mounted across timer ticks, even during
  // a press. Only the navigation link and the task type change the layout.
  const link = job.act === 'train' && !onLiveMonitor() ? btn('nav:screen', '返回监控', '', 'link')
    : job.act === 'sliderTrain' && page !== 'slider' ? btn('nav:slider', '查看进度', '', 'link')
    : job.act === 'setup' && page !== 'setup' ? btn('nav:setup', '查看进度', '', 'link') : '';
  updatePanel(work, `<div class="spread job">
    <div class="row grow"><div class="spin"></div><b class="cut"></b><span class="cut"></span></div>
    ${link}${btn('taskLog', '查看日志', '', 'link')}
    ${isTraining(job) ? btn('pause', '暂停', 'pause') : ''}
    ${btn('cancel', job.act === 'setup' ? '取消' : '停止', 'stop', 'danger')}</div>`);
  const bar = work.firstElementChild, label = bar.querySelector('b.cut'), timer = bar.querySelector('span.cut');
  bar.classList.toggle('pausing', !!job.pausing);
  setLabel(label, `${titles[job.act]}　·　${status}`);
  label.title = status;
  timer.hidden = !job.elapsed || !!job.pausing;
  const eta = finishEstimate(job);
  const elapsed = job.elapsed || 0;
  const clock = [Math.floor(elapsed / 3600), Math.floor(elapsed / 60) % 60, elapsed % 60]
    .slice(elapsed >= 3600 ? 0 : 1).map(n => String(n).padStart(2, '0')).join(':');
  setLabel(timer, timer.hidden ? '' : '已用 ' + clock + (eta?.short ? ' · 预计 ' + eta.short + ' 完成' : ''));
  timer.title = eta?.text || '';
  const pause = bar.querySelector('[data-a="pause"]');
  if (pause) {
    pause.disabled = !canPause(job);
    pause.title = job.pausing ? '正在等待保存进度' :
      canPause(job) ? '本步结束后保存进度并释放显存，可稍后继续' : '训练器进入可保存的步骤后才能暂停';
    pause.lastChild.textContent = job.pausing ? '暂停中' : '暂停';
  }
  bar.querySelector('[data-a="cancel"]').disabled = !canStopTask(job);
  if (job.act === 'setup' && page === 'setup' && typeof setupUpdate === 'function') setupUpdate();
}
async function loadModels() {
  let path = form.weights;
  if (!env.installed) return;
  models = await rpc('models', { path });
  let input = $('[data-k="transformer"]');
  if (input && path === form.weights) input.closest('label').outerHTML = field('transformer', skillView === 'simple' ? '底模文件' : 'DiT 权重');
}
function reportWithUnits(result) {
  if (['formats', 'precision'].includes(result.type)) return result;
  const mode = result.type;
  const units =
    mode === 'gpu'
      ? { tf: 'TFLOPS', gb: 'GB/s', order: ['median', 'min', 'max'] }
      : {
          step_time: 's',
          tokens_per_s: 'tokens/s',
          samples_per_s: 'images/s',
          capacity: 'GiB',
          peak: 'GiB',
          reserved: 'GiB',
          devicePeak: 'GiB',
        };
  return { ...result, units };
}
function storeTest(result) {
  mode = result.type;
  test = { date: Date.now(), version: workVersion(), ...result };
  reports = [test, ...reports].slice(0, 12);
  localStorage['reports-' + env.installed] = JSON.stringify(reports.filter((r) => r.type === 'gpu'));
}
function progress(data) {
  if (!job) return;
  let m = data.last;
  if (data.partial && page === 'gauge' && $('#result'))
    $('#result').innerHTML = reportView({ ...data.partial, date: Date.now() })
      .split('<div class="grid cols3 top">')[0]
      .split('<div class="spread top">')[0];
  if (data.log) job.log = data.log;
  if (data.folder) job.folder = data.folder;
  if (job.act === 'train') {
    if (data.runPath) job.path = data.runPath;
    if (data.guide) job.guide = data.guide;
  }
  if (data.cache?.latents && !job.resumeId && !['smoke', 'tune'].includes(job.act)) cache = data.cache;
  job.elapsed = data.elapsed;
  job.eta = data.eta || null;
  job.progress = data.progress;
  job.stage = data.stage;
  job.canPause = data.canPause === true;
  if (data.durations) job.durations = data.durations;
  if (data.runtime) job.runtime = data.runtime;
  if (m && m.step) {
    job.last = m;
    for (const k of ['devicePeak', 'peak', 'reserved']) if (data[k] != null) job[k] = data[k];
    for (let [k, f] of [
      ['peak', 'vram_peak_alloc'],
      ['reserved', 'vram_peak_reserved'],
      ['devicePeak', 'vram_device'],
    ])
      if (m[f] != null) job[k] = Math.max(job[k] || 0, m[f]);
    if (job.curve.at(-1)?.[0] !== m.step) job.curve.push([m.step, m.loss]);
  }
  updateStatus();
  if (page === 'screen' && job.act === 'train' && !current) refreshMonitor();
  if (page === 'slider' && job.act.startsWith('slider')) sliderProgress();
}
async function start(act, extra = {}) {
  if (job) return toast('请等待当前任务完成。');
  if (
    act === 'plan' &&
    ['adaptive', 'adaptive2'].includes(form.protect) &&
    !(await ask(
      '逐层精度校准',
      (form.cache_action === 'build' ? '先补全缺失的图像和文本缓存。' : '已跳过缓存构建，请确保缓存齐全。') +
      '选取最多 16 张图进行两步试算，只保存误差统计。' +
        (extra.refresh ? '本次会重新测量。' : '已有匹配记录时直接复用。'),
      '继续',
    ))
  )
    return;
  if (act === 'gpu' && mode !== 'gpu') {
    mode = 'gpu';
    test = reports.find((r) => r.type === mode);
  }
  if (
    ['gpu', 'formats', 'precision'].includes(act) &&
    runs.some((x) => ['running', 'starting'].includes(x.state))
  )
    return toast('请等待当前训练任务结束。');
  if (['train', 'fill', 'migrate', 'tune', 'smoke'].includes(act)) {
    const body = {
      train: (['adaptive', 'adaptive2'].includes(form.protect)
        ? (form.cache_action === 'build' ? '先自动补全离线缓存，' : '使用已有缓存，') +
          '没有匹配的校准记录时先做两步精度校准。\n\n' : '') +
        '正式训练写入新目录。暂停会保存进度，停止会取消本次训练。',
      fill: '按当前表单补全离线缓存。这会使用 GPU，并写入所选缓存目录。',
      migrate: '先在 catalog 目录备份原索引，再切换到新索引。请先关闭其他使用该图集的程序。',
      tune: '将运行多组真实短训，期间独占训练任务。不会保存模型或自动更改配置。',
      smoke: '将运行一次真实短训，不写入原始权重、正式任务和原缓存。',
    }[act];
    if (
      !(await ask(
        titles[act],
        body +
          '\n\n' +
          form.run_name +
          '　·　' +
          form.algorithm.toUpperCase() +
          '　·　' +
          model() +
          '\n' +
          form.dataset,
        '开始',
      ))
    )
      return;
  }
  if (job) return toast('请等待当前任务完成。');
  const snap = { ...form };
  job = {
    act,
    name: snap.run_name,
    steps: +snap.steps,
    state: 'running',
    progress: '正在准备',
    curve: [],
    log: '',
  };
  if (act === 'train') {
    current = null;
    job.sampling = guidePlan(snap);
  }
  updateStatus();
  go(
    {
      inspectData: 'studio',
      splitData: 'studio',
      plan: 'train',
      precision: 'lab',
      formats: 'lab',
      train: 'screen',
      audit: 'disk',
      fill: 'disk',
      migrate: 'disk',
      doctor: 'shield',
      validate: 'train',
    }[act] || 'gauge',
  );
  try {
    const r = await rpc(act, { ...extra, form: snap, gpu: +snap.gpu_index }, progress);
    if (act === 'train') return await finishTraining(r);
    job.state = 'completed';
    if (['inspectData', 'splitData', 'plan', 'precision', 'formats'].includes(act)) {
      await labDone(act, r, snap);
    } else if (['gpu', 'smoke', 'tune'].includes(act)) {
      storeTest(r);
      if (r.results && !r.results.some((x) => x.ok)) throw Error('没有通过的短训组。请查看本地日志。');
    } else if (act === 'doctor') diag = r;
    else if (act === 'validate') {
      await ask(
        '配置校验通过',
        '通过训练器参数检查。' +
          (r.exists ? ' 当前名称已存在，请更换运行名称。' : '') +
          (r.calibration ? '\n\n' + (snap.cache_action === 'build' ? '开训时将自动补全缓存，再按需校准精度。' :
            '已跳过构建，请先到「缓存管理」补全缓存。开训时按需校准精度。') :
            '\n\n实际显存占用和缓存命中率需另行测试。'),
        '知道了',
        false,
      );
    } else if (act === 'migrate') {
      cache = null;
      await ask('索引已重建', r.images + ' 张图像。备份目录\n' + r.backup, '完成', false);
    } else if (act === 'audit' || act === 'fill') cache = r;
    toast(titles[act] + '完成');
  } catch (e) {
    job.state = job.cancel ? 'cancelled' : 'failed';
    job.pausing = false;
    if (job.cancel) toast('已停止任务');
    else
      await ask(
        titles[act] + '未完成',
        e.message + (job.folder ? '\n\n本地日志\n' + job.folder : ''),
        '关闭',
        false,
      );
  } finally {
    latest = job;
    job = null;
    updateStatus();
    draw();
    if (page === 'screen' && latest.state === 'paused')
      $('.pausedPanel')?.scrollIntoView({ block: 'start' });
    if (page === 'gauge' && test) $('#result')?.scrollIntoView({ block: 'nearest' });
    if (act === 'plan' && labs.plan) $('#planView')?.scrollIntoView({ block: 'start' });
  }
}
async function action(a, el) {
  let [k, v] = a.split(':');
  if (releaseState.busy && !['mini','max'].includes(k))
    return toast('正在处理版本更新，请稍候。');
  if (releaseState.installed && !['exit','mini','max'].includes(k))
    return toast('工作台文件已更换，请关闭后重新打开启动器。');
  if (releaseState.interrupted && !['exit','mini','max','release','color'].includes(k)) {
    go('gear');
    return toast('上次更新未完成，请先恢复工作台文件。');
  }
  if (k === 'work' || k === 'strategy') return workAction(k, v);
  if (k === 'release') return releaseAction(v);
  if (k === 'setup' && typeof setupAction === 'function') return setupAction(v);
  if (k === 'slider') return sliderAction(v, el);
  if (k === 'guide' && v === 'photos') return $('#kgGallery')?.scrollIntoView({ block: 'start' });
  if (k === 'guide') return guideAction(v);
  if (k === 'photo') return sampleAction(a);
  if (k.startsWith('lab')) return labAction(k, v, el);
  switch (k) {
    case 'exit':
    case 'max':
    case 'mini':
      bridge.postMessage({ action: k });
      break;
    case 'nav':
      if (v === 'screen' && (onLiveMonitor() ||
          (page === 'screen' && current?.external && job?.act !== 'train'))) {
        $('main').scrollTop = 0;
        $('#runOverview h2').focus({ preventScroll: true });
        return;
      }
      if (v === 'screen' && job?.act === 'train') current = null;
      if (v === 'screen' && !current && !job && runs[0] &&
          !await openRecord(runs.find(liveRecord) || runs[0])) return;
      go(v);
      break;
    case 'color':
      themeSet(+v ? 'dark' : 'light');
      if (page === 'gear') draw();
      break;
    case 'tab':
      section = v;
      draw(true);
      if (v === 'base') loadModels();
      break;
    case 'mode':
      mode = v;
      test = reports.find((x) => x.type === mode);
      draw();
      break;
    case 'start':
      await start(v);
      break;
    case 'openTaskLog':
      if (onLiveMonitor() && (job.path || job.folder)) await rpc('open', { path: job.path || job.folder });
      break;
    case 'taskLog':
      if (!job) return;
      if (job.act === 'train') return showTrainingLog();
      await ask(
        trainingProgress(job),
        (job.log || '等待日志输出') + (job.folder ? '\n\n' + job.folder : ''),
        '关闭',
        false,
      );
      break;
    case 'pause':
      return pauseTraining();
    case 'resume':
    case 'forgetPause': {
      const item = pausedItems.find((p) => encodeURIComponent(p.id) === v);
      if (!item) return toast('该暂停记录已变化，请刷新运行记录。');
      return k === 'resume' ? resumeTraining(item) : forgetPaused(item);
    }
    case 'cancel': {
      const task = job;
      if (!canStopTask(task)) return;
      const message = isTraining(task)
        ? '停止会取消本次训练，已有文件会保留。若想稍后接着训练，请取消此操作，在可暂停时选择「暂停」。'
        : task.act === 'setup' ? '将取消当前检查或安装。已打开的系统安装向导需在向导中自行取消。'
        : '将停止当前任务及其子进程，已经完成的文件会保留。';
      if (!(await ask('停止任务', message, '停止')) || job !== task || !canStopTask(task)) return;
      task.cancel = true;
      updateStatus();
      try {
        await rpc('cancel');
        if (job === task) toast('正在停止…');
      } catch (e) {
        if (job === task) { task.cancel = false; updateStatus(); throw e; }
      }
      break;
    }
    case 'save':
      await rpc('save', { form });
      toast('已保存当前训练配置');
      break;
    case 'browse': {
      let value = await rpc('browse', { path: form[v] });
      if (!value) break;
      form[v] = value;
      if (v === 'dataset') {
        clearScan();
        if (page === 'studio') loadScan();
      }
      labs.plan = null;
      cache = null;
      if (v === 'weights') {
        form.transformer = '';
        models = [];
      }
      draw();
      if (v === 'weights') loadModels();
      break;
    }
    case 'addprompt':
      form.sample_prompts = JSON.stringify([...promptRows(), { prompt: '', seed: '0' }]);
      draw();
      all('[data-p]').at(-1)?.focus();
      break;
    case 'delprompt':
      form.sample_prompts = JSON.stringify(promptRows().filter((_, i) => i !== +v));
      draw();
      break;
    case 'openRoot':
    case 'openCache':
    case 'openRun':
      await rpc('open', {
        path: {
          openRoot: env.root,
          openCache: form.cache_dir || form.dataset + '\\cache',
          openRun: monitorRecord()?.path,
        }[k],
      });
      break;
    case 'watchPick': {
      const path = await rpc('browse', { path: form.output || '' });
      if (path && await openRecord({ path }, true)) go('screen');
      break;
    }
    case 'watchRefresh':
      return refreshWatch();
    case 'watchClose':
      current = null;
      go(job?.act === 'train' || !env.installed ? 'screen' : 'clock');
      break;
    case 'detail':
      if (await openRecord(runs[+v])) go('screen');
      break;
    case 'refresh':
      runs = await rpc('history');
      try { await refreshPaused(); } catch (e) { toast('读取暂停记录失败。' + e.message); }
      draw();
      break;
    case 'inherit':
      form.init_from = current.checkpoints[+$('#ckpt').value];
      form.run_name = current.name.slice(0, 60) + '_next_' + Date.now().toString().slice(-6);
      section = 'sample';
      selectView('expert', false);
      go('train');
      toast('已选择初始权重，请核对模型和 Rank');
      break;
    case 'export':
      if (test && (await rpc('export', { report: reportWithUnits(test) }))) toast('报告已导出');
      break;
    case 'apply': {
      let pick = test?.results?.find((x) => x.id === +v && x.ok);
      if (!pick) break;
      let o = pick.form;
      if (
        (test.protocol === 'KM-TRAIN-1' &&
          (form.rank_plan !== test.rank_plan ||
            form.protect !== test.protect ||
            form.optimizer !== test.optimizer ||
            +form.grad_acc !== test.grad_acc)) ||
        form.algorithm !== test.algorithm ||
        form.base_precision !== test.base_precision ||
        form.precision !== test.precision ||
        +form.dim !== test.rank ||
        +(form.target_area || form.resolution ** 2) !== test.target ||
        gpu().name !== test.gpu ||
        form.variant !== test.variant
      )
        return toast('设备、底模或主要参数已变化，请按当前配置重新调优。');
      if (
        !(await ask(
          '应用实测配置',
          `${pick.label} · ${test.gpu}\nToken 预算 ${o.max_tokens}　驻留槽位 ${o.stream_resident}\n底模 ${o.base_precision || test.base_precision}　INT8 计算 ${o.int8_compute}　反向 ${o.int8_dgrad || '默认'}\n注意力 ${o.kernel}\n\n仅更新表单。更换设备、权重或数据后应重新测试。`,
          '应用',
        ))
      )
        break;
      Object.assign(form, o);
      if (!o.cuda_rows) form.cuda_rows = 'off';
      if (!o.dx_kernel) form.dx_kernel = 'off';
      if (!o.attn_grad) form.attn_grad = 'off';
      for (const [k, v] of Object.entries({
        fwd_kernel: 'off',
        opt_fuse: 'off',
        lr_control: 'fixed',
        token_plan: 'fixed',
        attn_reuse: 'off',
        residual: 'off',
        refine: 'off',
        checkpoint_plan: 'off',
        mlp_kernel: 'off',
        lora_kernel: 'off',
      }))
        if (!o[k]) form[k] = v;
      labs.plan = null;
      form.batching = 'tokens';
      section = 'memory';
      selectView('expert', false);
      cache = null;
      go('train');
      break;
    }
  }
}
document.addEventListener('click', (e) => {
  let b = e.target.closest('[data-a]');
  if (b) action(b.dataset.a, b).catch((e) => ask('无法执行', e.message, '知道了', false));
});
document.addEventListener('input', (e) => {
  let x = e.target,
    k = x.dataset.k;
  if (k) {
    form[k] = x.value;
    if (k === 'lr' && $('.workOptimizer')) $('.workOptimizer').outerHTML = optimizerHelp();
    const hadPlan = Boolean(labs.plan);
    if (hadPlan) {
      labs.plan = null;
      $('#precisionResult')?.remove();
      $('[data-a="labRemeasure"]')?.remove();
    }
    if ((k === 'refine_pct' || hadPlan) && form.refine === 'tail' && $('#refineInfo'))
      $('#refineInfo').innerHTML = refineInfo();
    if (['dataset', 'trigger', 'split_pct', 'txt_as', 'caption'].includes(k)) clearScan();
    cache = null;
    if (k === 'transformer') {
      let m = [
        ...new Set(
          x.value
            .toLowerCase()
            .split(/[^a-z0-9]/)
            .filter((t) => ['base', 'sft'].includes(t)),
        ),
      ];
      if (m.length === 1) {
        form.variant = m[0];
        const variant = $('[data-k="variant"]');
        if (variant) variant.value = m[0];
      }
    }
    if (k === 'gpu_index') {
      localStorage.gpu = x.value;
      if (['gauge', 'lab'].includes(page)) draw();
    }
    if (k === 'cache') {
      form.cache_action = x.value === 'offline' ? 'build' : 'skip';
      $('[data-k="cache_action"]').value = form.cache_action;
    }
  }
  if (x.dataset.p != null || x.dataset.s != null) {
    let rows = promptRows();
    rows[+(x.dataset.p ?? x.dataset.s)][x.dataset.p != null ? 'prompt' : 'seed'] = x.value;
    form.sample_prompts = JSON.stringify(rows);
  }
  if (page === 'train' && (k || x.dataset.p != null || x.dataset.s != null)) guideRequest();
  if (x.id === 'search')
    $('#records').innerHTML =
      runs
        .map((r, i) => (r.name.toLowerCase().includes(x.value.toLowerCase()) ? record(r, i) : ''))
        .join('') || empty('无匹配任务', '请尝试其他运行名称。');
});
document.addEventListener('change', (e) => {
  if (
    page === 'train' &&
    [
      'protect',
      'residual',
      'refine',
      'checkpoint_plan',
      'mlp_kernel',
      'lora_kernel',
      'algorithm',
      'optimizer',
      'loraplus_ratio',
      'train_text_refiner',
      'transformer',
      'cache',
      'cuda_rows',
      'dx_kernel',
      'fwd_kernel',
      'opt_fuse',
      'lr_control',
      'slot_plan',
      'token_plan',
      'attn_reuse',
      'batching',
      'step_sync',
      'attn_grad',
      'int8_dgrad',
      'kernel',
      'int8_compute',
      'base_precision',
      'precision',
    ].includes(e.target.dataset.k)
  ) {
    const key = e.target.dataset.k;
    alignOptions(form);
    previousStrategy = null;
    draw();
    document.querySelector('[data-k="' + key + '"]')?.scrollIntoView({ block: 'nearest' });
  }
  if (e.target.dataset.k === 'weights') {
    form.transformer = '';
    loadModels();
    guideRequest();
  }
  if (e.target.id === 'reports') {
    test = reports[+e.target.value];
    mode = test.type;
    draw();
  }
});
// A setup refresh can discover a new environment while an edited training
// form is in memory. Only the initial boot should replace those values.
function applyBoot(data, keepForm = false) {
  if (!keepForm) {
    form = data.form;
    form.loraplus_ratio ??= '1';
    alignOptions(form);
  }
  releaseBoot(data.updates);
  runs = data.runs;
  pausedRevision++;
  pausedItems = Array.isArray(data.paused) ? data.paused : [];
  pkg = data.packages;
  optim = data.optimizers;
  labs.precision = data.reports.find((r) => r.type === 'precision');
  reports = [
    ...data.reports.filter((r) => r.type !== 'precision'),
    ...reports.filter((r) => r.type === 'gpu'),
  ]
    .sort((a, b) => b.date - a.date)
    .slice(0, 12);
  test = reports[0];
  mode = test?.type || 'gpu';
}
async function init() {
  themeSet(theme);
  nav();
  $('main').innerHTML = '<div class="empty">正在读取本机环境…</div>';
  env = await rpc('env');
  devices = env.hardware || [];
  if (env.broken) env.installed = false;
  try {
    reports = JSON.parse(localStorage['reports-' + env.installed] || '[]');
    loadBoard();
  } catch {}
  test = reports[0];
  if (env.installed && !env.broken) {
    try {
      applyBoot(await rpc('boot'));
    } catch (e) {
      env.installed = false;
      if (env.setup === true) {
        env.broken = true;
        env.setupError = e.message;
      }
      toast('训练环境不可用。' + e.message);
    }
  }
  if (!devices.some((d) => d.index === form.gpu_index))
    form.gpu_index = devices.find((d) => d.index === localStorage.gpu)?.index || devices[0]?.index || '0';
  go(env.setup === true && (!env.installed || env.broken) ? 'setup' : 'home');
  window.ready = true;
  loading = false;
  if (!releaseState.supported && env.setup) {
    rpc('workbenchInfo').then(info => {
      releaseBoot(info);
      refreshRelease();
      if (info?.version) nav();
      checkOnLaunch();
    }).catch(() => {});
  } else if (releaseState.supported) {
    setTimeout(checkOnLaunch, 1100);
  }
  setInterval(async () => {
    if (document.hidden || !$('.hardware')) return;
    try {
      devices = await rpc('hardware');
      if ($('.hardware')) $('.hardware').innerHTML = hardware();
    } catch {}
  }, 3500);
}
init().catch((e) => ask('启动失败', e.message, '关闭', false));
