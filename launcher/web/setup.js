'use strict';

// The installation choices are independent of the current trainer and slider
// drafts. Only an explicit "带入训练配置" copies the three model fields.
const setupState = {
  path: null, model: 'base-int8', mirror: 'auto', info: null,
  checked: false, pending: false, error: '', notice: null, toolsOpen: false,
};
const setupModels = {
  'base-int8': 'Base · INT8',
  'base-bf16': 'Base · BF16',
  'sft-int8': 'SFT · INT8',
  'sft-bf16': 'SFT · BF16',
};
const setupMirrors = { auto: '自动回退', official: '官方源', mirror: '国内镜像' };
const setupTasks = {
  all: '安装环境和模型', environment: '安装或修复训练环境', models: '校验并补齐模型',
  verify: '校验本机文件', repair: '离线修复程序',
  nvcc: '安装 CUDA 编译器', vs: '打开 C++ 安装向导', vc: '打开 VC 运行库安装向导',
};
const setupTools = [
  ['nvcc', 'nvcc', 'CUDA 13.0 编译器', '编译 CUDA 内核，安装在程序目录内。'],
  ['vs', 'msvc', 'MSVC 2022', '通过微软安装向导添加 C++ 编译工具。'],
  ['vc', 'vc', 'Visual C++ 运行库', '为 Windows 原生组件提供运行依赖。'],
];
function setupSize(value) {
  if (value == null || !Number.isFinite(+value) || +value < 0) return '未知';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let n = +value, i = 0;
  while (n >= 1024 && i + 1 < units.length) { n /= 1024; i++; }
  return (i ? Number(n.toFixed(n < 10 ? 2 : 1)) : n) + ' ' + units[i];
}
function setupFacts(info) {
  const {runtime, components} = info;
  const conflict = components.some((x) => x.status === 'conflict');
  const found = components.filter((x) => x.status === 'ready').length;
  const complete = found >= 3 && found === components.length && !!info.transformer;
  const ready = runtime.ready && env.installed && !env.broken;
  return { ready, complete, found, conflict };
}
function setupSource(what) {
  const mirror = setupState.mirror;
  if (what === 'models') {
    const host = { auto: 'Hugging Face 与 hf-mirror.com 自动回退', official: 'Hugging Face', mirror: 'hf-mirror.com' };
    return host[mirror] + ' · Comfy-Org/MOSS-Image';
  }
  const host = { auto: 'PyPI 与清华镜像自动回退', official: 'PyPI', mirror: '清华 PyPI 镜像' };
  return host[mirror] + '，PyTorch 使用官方 CUDA 源';
}
function setupButton(key, label, glyph = '', style = 'btn', disabled = false) {
  return btn('setup:' + key, label, glyph, style,
    job || setupState.pending || disabled ? 'disabled' : '');
}
function setupSelect(id, caption, options, current) {
  return `<label class="field"><span>${caption}</span>
    <select id="${id}" ${job || setupState.pending ? 'disabled' : ''}>
      ${Object.entries(options).map(([key, name]) =>
        `<option value="${key}" ${current === key ? 'selected' : ''}>${esc(name)}</option>`).join('')}
    </select></label>`;
}
function setupHero(info) {
  const {runtime} = info;
  const { ready, complete, conflict } = setupFacts(info);
  const available = ready || runtime.available;
  const missing = Number(info.modelBytes) + (ready ? 0 : Number(runtime.missingBytes));
  let title, help, primary;
  if (!available) {
    title = '训练环境暂不可用';
    help = '请先查看下方环境检测结果。你仍可以检查程序文件或准备模型。';
    primary = setupButton('refresh', '重新检测', 'refresh', 'primary');
  } else if (conflict) {
    title = '有同名模型文件需要检查';
    help = '已有文件会保留。可先离线校验，或选择另一个模型目录。';
    primary = setupButton('verify', '校验本机文件', 'shield', 'primary');
  } else if (ready && complete) {
    title = '已找到训练环境和模型';
    help = '可将所选模型带入训练配置，继续准备图集与参数。';
    primary = setupButton('apply', '带入训练配置', 'arrow', 'primary');
  } else {
    title = ready ? '补齐训练模型' : env.broken ? '恢复训练环境' : '为首次训练做准备';
    help = ready ? '将检查已有文件，只下载缺少的模型。' :
      '自动准备独立的 Python 环境，优先使用本地安装包。已有环境和模型会保留。';
    primary = setupButton('all', ready ? '补齐模型' : complete ? '准备训练环境' : '一键安装', 'down', 'primary');
  }
  const estimate = !available || (ready && complete) ? setupModels[info.model] :
    (conflict ? '缺少文件 ' : '预计下载 ') + setupSize(missing);
  const secondary = !env.installed ? btn('nav:gauge', '只测显卡', 'gauge', 'link') :
    btn('nav:train', '返回训练配置', 'train', 'link');
  return `<section class="box suHero">
    <div class="grow"><div class="suKicker">${icon(ready && complete ? 'check' : 'cube')}Kohaku Moss　/　${esc(estimate)}</div>
      <h1>${title}</h1><p>${help}</p></div>
    <div class="suHeroActions">${primary}${secondary}</div>
  </section>`;
}
function setupFiles(info) {
  const { components, free, modelBytes, path } = info;
  const { found, conflict, complete } = setupFacts(info);
  const status = { ready: '已有', missing: '缺少', conflict: '冲突' };
  const low = free != null && free >= 0 && free < modelBytes;
  const rows = components.map((f) => `<div class="suFile">
    <div class="grow"><b>${esc(f.kind)}</b>
      <span class="suFileName" title="${esc(f.file)}">${esc(f.file)}</span></div>
    <span class="suSize">${setupSize(f.size)}</span>
    <span class="suMark ${f.status === 'ready' ? 'isReady' : 'needsWork'}">${status[f.status] || '待检查'}</span>
  </div>`).join('');
  return `<section class="box suCard suModels">
    <div class="spread wrap"><h2>${icon('layers')}训练模型</h2><small>已找到 ${found} / ${components.length} 项</small></div>
    <div class="suOptions">${setupSelect('setupModel', '底模版本', setupModels, setupState.model)}
      ${setupSelect('setupMirror', '下载来源', setupMirrors, setupState.mirror)}</div>
    <p>INT8 底模占用更小，BF16 保留较高精度。Base 和 SFT 对应不同底模版本。</p>
    <div class="suLocation"><div class="spread wrap"><b>模型目录</b>
      <div class="row">${setupButton('default','默认目录','','link')}${setupButton('browse','选择目录','folder','btn')}</div></div>
      <code id="setupPath">${esc(path)}</code>
      <p>已有 ComfyUI 模型时，选择包含 diffusion_models、text_encoders 和 vae 的 models 文件夹。</p></div>
    <div>${rows}</div>
    ${conflict ? `<p class="suWarning">同名文件与预期不符。补齐操作会保留冲突文件，请校验或更换目录。</p>` : ''}
    ${low ? '<p class="suWarning">当前模型盘空间不足，请释放空间或更换目录。</p>' : ''}
    <div class="spread wrap suFooter">
      <small>需补齐 ${setupSize(modelBytes)}　·　剩余 ${setupSize(free)}</small>
      ${setupButton('models',complete?'校验模型':'校验并补齐','shield')}
    </div>
    <p class="suSource">${esc(setupSource('models'))}</p>
  </section>`;
}
function setupRuntime(info) {
  const r = info.runtime, { ready } = setupFacts(info);
  const status = ready ? (r.managed ? '独立环境' : '已有环境') : r.available ? '待安装' : '不可用';
  const issue = env.setupError || r.reason;
  const data = [['Python',r.python], ['PyTorch',r.torch], ['CUDA',r.cuda]];
  const local = `${Number(r.local)} / ${Number(r.wheels)} 个安装包在本地`;
  return `<section class="box suCard suRuntime">
    <div class="spread wrap"><h2>${icon('gpu')}训练环境</h2>
      ${pill(status,ready?'':'warn')}</div>
    ${issue ? `<p class="suWarning">${esc(issue)}</p>` : ''}
    <div class="suVersions">${data.map(([label,value]) =>
      `<div class="spread"><small>${label}</small><b>${esc(value || '未检测到')}</b></div>`).join('')}</div>
    <div class="suLocation"><b>程序目录</b>
      <code>${esc(env.root || '由启动器管理')}</code><p>可用空间 ${setupSize(info.envFree)}</p></div>
    <div class="suCache">
      <div class="spread wrap"><b>${local}</b><small>共 ${setupSize(r.bytes)}</small></div>
      ${r.wheels > 0 ? track(pct(r.local,r.wheels)) : ''}
      <p>${ready ? '重新安装时' : '安装时'}需下载 ${setupSize(r.missingBytes)}。已有 Python 环境保持原样。</p>
    </div>
    <div class="spread wrap suFooter">
      ${ready || r.available ? setupButton('refresh','重新检测','refresh','link') : ''}
      ${setupButton('environment',ready?'重建独立环境':'仅安装环境','tools','btn',!r.available)}
    </div>
    <p class="suSource">${esc(setupSource('environment'))}</p>
  </section>`;
}
function setupMaintenance(info) {
  const facts = info && setupFacts(info);
  const verifyInHero = facts?.conflict && (facts.ready || info.runtime.available);
  return `<section class="box suCard suMaintenance">
    <div class="suMaintenanceRow">
      <div class="grow"><h2>${icon('shield')}本地检查与修复</h2>
        <p>校验环境、模型与安装包，或离线修复程序缺件。这两项都不会下载文件。</p></div>
      <div class="row wrap">${verifyInHero?'':setupButton('verify','校验本机文件','shield','btn',!info)}
        ${setupButton('repair','离线修复程序','tools')}</div>
    </div>
    <details id="setupTools" ${setupState.toolsOpen ? 'open' : ''}>
      <summary>编译工具与运行库　<small>按需安装，不包含在一键安装中</small></summary>
      ${setupTools.map(([key,field,title,hint])=>{
        const flag = info?.toolchain?.[field];
        return `<div class="suTool"><div class="grow"><b>${title}</b><p>${hint}</p></div>
          <span class="suMark ${flag?'isReady':''}">${flag==null?'待检查':flag?'已检测到':'未检测到'}</span>
          ${setupButton(key,key==='nvcc'?(flag?'重新安装':'安装编译器'):'打开向导','down','btn',!info)}
        </div>`;
      }).join('')}
    </details>
  </section>`;
}
function setupLive() {
  if (job?.act === 'setup') {
    const { total, done, detail, external } = job;
    const known = total > 0 && Number.isFinite(done);
    const size = total >= 1024;
    const progress = known ? (size ?
      setupSize(done) + ' / ' + setupSize(total) : done + ' / ' + total) : '';
    const controls = external ? pill('请在系统向导内操作') : canStopTask(job) ?
      btn('cancel','取消任务','stop','danger') : '';
    return `<section class="box suCard suLive" role="status">
      <div class="spread wrap"><h2>${esc(trainingProgress(job))}</h2>${controls}</div>
      ${known ? `<div class="spread"><small>${progress}</small><b>${fmt(pct(done,total),1)}%</b></div>
        ${track(pct(done,total))}` : '<div class="track suPending"><i></i></div>'}
      ${detail ? `<code>${esc(detail)}</code>` : ''}
    </section>`;
  }
  const notice = setupState.notice;
  if (!notice) return '';
  return `<section class="box suCard suNotice ${notice.ok ? '' : 'hasError'}" role="status">
    <div class="grow"><h3>${icon(notice.ok ? 'check' : 'info')}${esc(notice.title)}</h3>
      <p>${esc(notice.message)}</p></div>
    ${notice.ok ? setupButton('dismiss','知道了','','link') : setupButton('retry','重试','refresh')}
  </section>`;
}
function setupView() {
  const {info, error, pending} = setupState;
  const waiting = !info && !error;
  const inspection = error ? `<section class="box suCard">
      <h2>${icon('info')}未能读取安装状态</h2><p class="suWarning">${esc(error)}</p>
      <div class="row wrap">${setupButton('refresh','重新检测','refresh','primary')}
        ${setupButton('browse','选择模型目录','folder')}${setupButton('default','使用默认目录','','link')}
        ${btn('nav:gauge','只测显卡','gauge','link')}</div>
    </section>` :
    pending || waiting ? `<section class="box suCard"><div class="row">
      <div class="spin"></div><h2>${job && job.act !== 'setup' ? '当前任务完成后检测安装状态' : '正在检查本机环境和模型'}</h2>
    </div><p>检测不会下载文件。${!env.installed ? '首次安装无需预先配置 Python。' : ''}</p></section>` :
    `${setupHero(info)}<div class="suColumns">${setupFiles(info)}${setupRuntime(info)}</div>`;
  return `<div class="suPage">
    <div id="setupLive">${setupLive()}</div>${inspection}${setupMaintenance(info)}
  </div>`;
}
function setupUpdate() {
  const target = $('#setupLive');
  if (target) target.innerHTML = setupLive();
}
function setupMount(entering = false) {
  const s = setupState;
  if (s.path == null) {
    s.path = form.weights || '';
    const match = /^moss_image_(base|sft)_(int8_convrot|bf16)\.safetensors$/i.exec(form.transformer || '');
    if (match) s.model = match[1].toLowerCase() + (match[2].toLowerCase() === 'bf16' ? '-bf16' : '-int8');
  }
  const tools = $('#setupTools');
  if (tools) tools.ontoggle = () => { if (tools.isConnected) s.toolsOpen = tools.open; };
  const model = $('#setupModel'), mirror = $('#setupMirror');
  if (model) model.onchange = () => {
    if (job || s.pending || !Object.hasOwn(setupModels, model.value)) return;
    s.model = model.value;
    setupInspect();
  };
  if (mirror) mirror.onchange = () => {
    if (job || s.pending || !Object.hasOwn(setupMirrors, mirror.value)) return;
    s.mirror = mirror.value;
    draw();
  };
  if (entering && job?.act !== 'setup') s.checked = false;
  if (!s.checked && !s.pending && !job) setupInspect(false, true);
}
async function setupInspect(afterTask = false, retainNotice = false) {
  const s = setupState;
  if (s.pending || (job && !afterTask)) return;
  s.pending = true;
  s.checked = true;
  s.error = '';
  if (!afterTask) {
    if (!retainNotice) s.notice = null;
    if (page === 'setup') draw();
  }
  try {
    const info = await rpc('setupInspect', {path: s.path || '', model: s.model});
    if (!info?.runtime || !Array.isArray(info.components) || !info.path || !Object.hasOwn(setupModels, info.model))
      throw Error('未能读取安装清单，请检查程序文件。');
    s.info = info;
    s.path = info.path;
    s.model = info.model;
  } catch (error) {
    s.info = null;
    s.error = error.message;
  } finally {
    s.pending = false;
    if (!afterTask && page === 'setup') draw();
  }
}
function setupConfirmText(task, info) {
  const root = env.root || '启动器所在目录';
  const lines = [];
  if (task === 'repair') {
    return '在程序目录检查并修复缺少的核心文件，使用本地副本，不联网下载。\n\n' + root;
  }
  if (task === 'nvcc') {
    return '从 NVIDIA 官方下载 CUDA 13.0.2 编译组件，安装在程序目录内。系统 CUDA 保持原样。\n\n' +
      root + '\n\n下载量以实时进度为准。';
  }
  if (task === 'vs' || task === 'vc') {
    const name = task === 'vs' ? 'Visual Studio 2022 Build Tools 安装程序' : 'Visual C++ 运行库安装程序';
    return '从微软下载并验证签名后打开 ' + name + '。' +
      (task === 'vs' ? '请在向导中安装 C++ 编译工具。' : '') +
      '\n\n下载量和安装位置以系统安装向导为准，可能需要管理员权限。打开后请在向导中完成或取消安装。';
  }
  if (task === 'all' || task === 'environment') {
    if (task === 'all' && setupFacts(info).ready) lines.push('训练环境已就绪，将跳过环境安装。');
    else {
      const n = info.runtime.missingBytes;
      lines.push('独立训练环境　·　需下载 ' + setupSize(n) + '\n' + root +
        '\n优先使用本地安装包，保留现有环境。' +
        (n > 0 ? '\n' + setupSource('environment') : ''));
    }
  }
  if (task === 'all' || task === 'models') {
    lines.push(setupModels[info.model] + '　·　需补齐 ' + setupSize(info.modelBytes) +
      '\n' + info.path + '\n' + setupSource('models') + '\n校验已有文件，保留冲突文件。');
  }
  lines.push('按安装清单核对 SHA-256。编译工具和系统运行库需单独安装。');
  return lines.join('\n\n');
}
function setupProgress(task, event) {
  if (job !== task || task.state !== 'running') return;
  if (event.stage === 'external') task.external = true;
  task.stage = event.stage;
  task.progress = event.progress || setupTasks[task.task];
  task.detail = String(event.detail || '');
  task.done = event.done == null ? null : Number(event.done);
  task.total = Number(event.total);
  const line = [task.progress, task.detail].filter(Boolean).join('　·　');
  if (line !== task.lastLine) {
    task.log = (task.log + line + '\n').slice(-10000);
    task.lastLine = line;
  }
  updateStatus();
}
async function setupRefreshEnvironment() {
  const next = await rpc('env');
  if (next.broken) next.installed = false;
  env = next;
  devices = env.hardware || [];
  if (!env.installed) return;
  try {
    const data = await rpc('boot');
    const keepForm = Object.keys(form).some((k) => k !== 'gpu_index');
    const selected = form.gpu_index;
    applyBoot(data, keepForm);
    if (!keepForm) {
      if (localStorage.gpu === selected && devices.some((d) => d.index === selected))
        form.gpu_index = selected;
      if (!devices.some((d) => d.index === form.gpu_index))
        form.gpu_index = devices[0]?.index || '0';
    }
  } catch (error) {
    env.installed = false;
    env.broken = true;
    env.setupError = error.message;
    throw Error('训练环境初始化失败。' + error.message);
  }
}
async function setupRun(task) {
  const s = setupState, info = s.info;
  if (job || s.pending || !Object.hasOwn(setupTasks, task)) return;
  if (!info && task !== 'repair') return;
  if (task === 'environment' && !info.runtime.available) return;
  if (task === 'all' && !info.runtime.available && !setupFacts(info).ready) return;
  const params = {task, path:s.path || '', model:s.model, mirror:s.mirror, broken:!!env.broken};
  if (task !== 'verify') {
    const label = task === 'vs' || task === 'vc' ? '下载并打开' : task === 'repair' ? '开始修复' : '开始';
    if (!await ask(setupTasks[task], setupConfirmText(task, info), label)) return;
  }
  if (page !== 'setup' || job || s.pending || s.info !== info || params.mirror !== s.mirror) return;
  s.notice = null;
  const active = {act:'setup', task, state:'running', progress:setupTasks[task], log:''};
  job = active;
  updateStatus();
  draw();
  $('#setupLive')?.scrollIntoView({block:'start'});
  let notice;
  try {
    const result = await rpc('setup', params, (event) => setupProgress(active, event));
    const ok = result?.ok === true;
    const external = active.external || (ok && (task === 'vs' || task === 'vc'));
    const title = ok ? (external ? '已打开系统安装向导' : setupTasks[task] + '完成') :
      task === 'verify' ? '校验发现问题' : setupTasks[task] + '未完成';
    notice = { task, ok, title, message: String(result?.message || (ok ? '操作已完成。' : '请检查本机状态后重试。')) };
    if (external) notice.message += '\n完成向导后，点击「重新检测」更新工具状态。';
  } catch (error) {
    notice = { task, ok:false, title:active.cancel ? '任务已取消' : setupTasks[task] + '未完成',
      message:error.message || '可以重新检查并重试。' };
  }
  // A late cancel must not affect the environment probe or another task.
  active.state = 'finishing';
  active.cancel = false;
  active.progress = '正在刷新安装状态';
  active.total = 0;
  active.detail = '';
  updateStatus();
  try {
    await setupRefreshEnvironment();
  } catch (error) {
    notice.message += '\n' + error.message;
    if (notice.ok) {
      notice.ok = false;
      notice.title = '操作已完成，环境刷新失败';
      notice.task = 'reload';
    }
  }
  await setupInspect(true);
  s.notice = notice;
  job = null;
  updateStatus();
  nav();
  if (!env.installed && !['home','gauge','lab','gear','setup'].includes(page)) go('setup');
  else draw();
  if (page === 'setup') $('#setupLive')?.scrollIntoView({block:'start'});
  else toast(notice.title + '。可在安装与修复中查看结果。');
}
async function setupApply() {
  const info = setupState.info;
  if (!info) return;
  const {ready, complete} = setupFacts(info);
  if (!ready || !complete) return;
  const variant = info.model.split('-')[0];
  const text = '仅更改模型根目录、DiT 权重和底模版本。其他参数及滑块草稿保持原样，不自动保存或开始训练。' +
    '\n\n' + info.path + '\n' + info.transformer + '\n' + variant;
  if (!await ask('带入训练配置', text, '带入配置')) return;
  if (job || setupState.pending || setupState.info !== info || !env.installed || page !== 'setup') return;
  Object.assign(form, {weights:info.path, transformer:info.transformer, variant});
  models = [info.transformer];
  labs.plan = null;
  cache = null;
  section = 'base';
  go('train');
}
async function setupAction(key) {
  const s = setupState;
  if (env.setup !== true || page !== 'setup' || job || s.pending) return;
  if (key === 'retry') {
    key = s.notice?.task;
    if (!s.info && key !== 'repair' && key !== 'reload') return setupInspect();
  }
  if (Object.hasOwn(setupTasks, key)) return setupRun(key);
  if (key === 'apply') return setupApply();
  if (key === 'dismiss') {
    s.notice = null;
    return setupUpdate();
  }
  if (key === 'browse') {
    const next = await rpc('browse', {path:s.path || ''});
    if (!next || job || page !== 'setup' || s.pending) return;
    s.path = next;
  } else if (key === 'default') s.path = '';
  else if (key === 'reload') {
    s.pending = true;
    draw();
    try { await setupRefreshEnvironment(); }
    catch (error) {
      s.notice.message = error.message;
      return;
    } finally {
      s.pending = false;
      nav();
      if (page === 'setup') draw();
    }
  } else if (key !== 'refresh') return;
  return setupInspect();
}
