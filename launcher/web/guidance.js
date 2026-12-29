'use strict';

// The configuration is a draft. Monitoring always uses the run's own snapshot.
const guideState = {
  volume: null,
  volumeKey: '',
  previous: null,
  volumeSerial: 0,
  gpu: null,
  gpuKey: '',
  gpuSerial: 0,
  volumeTimer: 0,
  gpuTimer: 0,
  readAt: 0,
  checking: false,
  inverse: 0,
};
const guideFields = [
  'dataset',
  'cache_dir',
  'cache',
  'txt_as',
  'caption',
  'caption_variants',
  'target_area',
  'resolution',
  'batching',
  'max_tokens',
  'batch_size',
  'overlong',
  'seed',
  'token_plan',
  'pack_window',
  'steps',
  'grad_acc',
  'text_dtype',
  'text_precision',
  'quant_group',
];
const guideGPUFields = [
  'weights',
  'variant',
  'transformer',
  'algorithm',
  'dim',
  'base_precision',
  'optimizer',
  'train_text_refiner',
  'memory',
  'cache',
  'batching',
  'max_tokens',
  'batch_size',
  'target_area',
  'resolution',
  'slot_plan',
  'stream_resident',
  'stream_override',
  'reserve_mib',
  'protect',
  'bf16_mib',
  'gpu_index',
];
const guideCount = (n) =>
  Number.isFinite(n) ? n.toLocaleString('zh-CN', { maximumFractionDigits: 0 }) : '—';
const guideAverage = (n) => (n > 0 && n < 0.005 ? '<0.01' : fmt(n));
const guideInt = (n) =>
  /^\d+$/.test(String(n ?? '').trim()) && Number.isSafeInteger(+n) ? +n : NaN;
const guideKey = (fields) => JSON.stringify(fields.map((key) => form[key]));
function guideMetric(label, value) {
  return `<div><small>${esc(label)}</small><b>${esc(value)}</b></div>`;
}
function guideHead(symbol, title, tools = '') {
  return `<div class="kgHead"><h2>${icon(symbol)}${esc(title)}</h2>${tools}</div>`;
}
function guideTimeline(steps, every, baseline, perRound) {
  const events = every > 0 && steps > 0 ? Math.floor(steps / every) : 0;
  const rounds = events + (every > 0 && baseline ? 1 : 0);
  return {
    steps,
    every,
    baseline: baseline && every > 0,
    perRound,
    rounds,
    count: rounds * perRound,
  };
}
function guidePlan(v = form) {
  const steps = guideInt(v.steps),
    every = guideInt(v.sample_every),
    start = v.sample_at_start === 'on';
  let prompts = [];
  try {
    prompts = JSON.parse(v.sample_prompts || '[]');
  } catch {}
  if (!Number.isFinite(every) || !(steps > 0))
    return { error: '总步数需大于 0，采样间隔需为非负整数。' };
  if (!every) return { every: 0 };
  if (
    !Array.isArray(prompts) ||
    !prompts.length ||
    prompts.some((x) => !String(x?.prompt ?? '').trim())
  )
    return { error: '请补全采样提示词，或删除空白条目。' };
  return guideTimeline(steps, every, start, prompts.length);
}
function guideSampleCard() {
  const p = guidePlan();
  const title = guideHead(
    'studio',
    '采样预览',
    section === 'sample' && skillView === 'expert' ? '' : btn('guide:sample', '设置', 'arrow', 'link'),
  );
  if (p.error) return title + `<p class="kgHint caution">${esc(p.error)}</p>`;
  if (!p.every)
    return (
      title +
      `<div class="kgOff">未开启自动出图</div><p class="kgHint">填写出图间隔和提示词，训练时就能看图。</p>`
    );
  if (!p.rounds)
    return (
      title +
      `<p class="kgHint caution">间隔 ${guideCount(p.every)} 步，超过总步数。请缩短间隔或开启训练前基准图。</p>`
    );
  const period = Math.floor(p.steps / p.every);
  const start = p.baseline ? '训练前先出基准图' : '第 ' + guideCount(p.every) + ' 步首次出图';
  let subtitle = `${start}，共 ${guideCount(p.rounds)} 轮 · ${guideCount(p.count)} 张`;
  if (p.baseline && !period)
    subtitle = '仅生成训练前基准图，共 ' + guideCount(p.count) + ' 张。间隔超过总步数。';
  return (
    title +
    `<div class="kgSampleRate">${period ? '每 <b>' + guideCount(p.every) + '</b> 步' : '训练前'}出 <b>${guideCount(p.perRound)}</b> 张</div>
    <p class="kgHint">${subtitle}</p>${period && p.steps % p.every ? '<small>最后一轮在第 ' + guideCount(period * p.every) + ' 步，结束时不会另出一轮。</small>' : ''}`
  );
}
function guideCurve() {
  const total = guideInt(form.steps),
    auto = form.warmup === 'auto',
    cosine = form.schedule === 'cosine';
  // Match desktop_presets.apply_advanced including Python's ties-to-even rounding.
  const nearest =
    total % 10 === 5 && Math.floor(total / 10) % 2 === 0
      ? Math.floor(total / 10)
      : Math.round(total / 10);
  const warm = auto ? Math.min(total - 1, 20, Math.max(1, nearest)) : guideInt(form.warmup);
  const lr = Number(form.lr);
  const title = guideHead(
    'activity',
    '学习率预览',
    `<small>${cosine ? '余弦衰减' : '恒定'} · ${esc(form.lr)}</small>`,
  );
  if (!(total > 0 && warm >= 0 && warm < total && lr > 0 && Number.isFinite(lr)))
    return title + `<p class="kgHint caution">学习率应为正数，预热步数应小于总步数。</p>`;
  const x = (warm / total) * 600,
    points = warm ? ['0,57'] : ['0,5'];
  for (let i = 0; i <= 100; i++) {
    const k = i / 100;
    const h = cosine ? (1 - Math.cos(Math.PI * k)) * 0.5 : 0;
    points.push((x + (600 - x) * k).toFixed(2) + ',' + (5 + 52 * h).toFixed(2));
  }
  const caption =
    form.lr_control === 'feedback' ? '已开启自适应学习率，图中仅显示调整前的计划。' : '';
  return (
    title +
    `<svg class="kgCurve" viewBox="0 0 600 64" preserveAspectRatio="none" aria-label="基础学习率计划，预热 ${warm} 步，总计 ${total} 步">
  <defs><linearGradient id="kgArea" x1="0" y1="0" x2="0" y2="1"><stop stop-color="currentColor" stop-opacity=".19"/><stop offset="1" stop-color="currentColor" stop-opacity=".015"/></linearGradient></defs>
  <path d="M0 57H600 M0 31H600 M0 5H600" stroke="var(--line)" stroke-dasharray="3 4" vector-effect="non-scaling-stroke"/>
  <polygon points="0,59 ${points.join(' ')} 600,59" fill="url(#kgArea)"/>
  ${warm ? `<path d="M${x} 5V58" stroke="var(--warm)" stroke-dasharray="3 3" vector-effect="non-scaling-stroke"/>` : ''}
  <polyline points="${points.join(' ')}" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-width="2.2" vector-effect="non-scaling-stroke"/></svg>
  <div class="spread"><small>${warm ? '预热 ' + guideCount(warm) + ' 步' + (auto ? ' · 自动' : '') : '不预热'}</small><small>共 ${guideCount(total)} 步</small></div>
  ${caption ? `<p class="kgHint">${caption}</p>` : ''}`
  );
}

function guideSlots(g) {
  if (!g?.slots) return '';
  const sections = [
    ['常驻', g.kept],
    ['轮换', g.rotating],
    ['未驻留', g.outside],
  ];
  const cells = sections
    .map(([, n], i) => `<i class="kgSeg${i}"></i>`.repeat(Math.max(0, Math.min(1024, n))))
    .join('');
  const message =
    g.mode === 'swap'
      ? '全量微调时，槽位用于换入换出，不固定保留冻结层。'
      : g.kept === g.depth
        ? '所有层都能留在显卡上，无需轮换。'
        : `${g.kept} 层一直留在显卡上，其余 ${g.depth - g.kept} 层共用 ${g.rotating} 个轮换槽。未驻留的层仍会参与计算。`;
  return `<div class="kgSlotLine"><span>GPU 槽位</span><strong>${g.slots} <small>/ ${g.depth}</small></strong></div>
  <div class="kgBar" title="${esc(message)}" role="img" aria-label="共 ${g.depth} 层，常驻 ${g.kept}，轮换 ${g.rotating}，未驻留 ${g.outside}">${cells}</div>
  <div class="kgLegend">${sections.map(([label, n], i) => `<span><i class="kgSeg${i}"></i>${label} <b>${n}</b></span>`).join('')}</div>
  <details class="kgAbout"><summary>这些槽位怎么算？</summary><p>${esc(message)} 增加槽位会多用显存，通常能减少数据搬运。</p></details>`;
}
function guideGPUCard() {
  const g = guideState.gpu,
    device = gpu();
  const title = guideHead(
    'gpu',
    'GPU 驻留规划',
    ib('guide:gpu', 'refresh', '重新读取显卡和权重信息'),
  );
  const name = `<div class="kgDevice"><span class="cut" title="${esc(device.name)}">${esc(model())}</span><small>${+device.total ? fmt(+device.total / 1024, 1) + ' GiB' : ''}</small></div>`;
  if (!g) return title + name + `<p class="kgHint">正在读取模型层数…</p>`;
  const warning = g.risk === 'tight' ? '余量偏低' : g.risk === 'over' ? '可能超出可用显存' : '';
  const suggestion = g.suggested >= 2 ? '建议从 ' + g.suggested + ' 槽起步' : '建议先降低每步负载';
  const explain =
    g.usage != null
      ? `<div class="kgEstimate" title="只估算训练阶段，未计入采样峰值。建议槽数按总显存预留约 20%，未扣除其他进程。">
   训练预估 <b>${fmt(g.usage)} GiB</b>${warning ? `<span class="caution"> · ${warning}</span>` : ''}
   <div class="spread"><span>${suggestion}</span>${g.canApply && g.suggested !== g.slots ? btn('guide:slots', '采用建议', '', 'link') : ''}</div></div>`
      : '';
  return (
    title +
    name +
    guideSlots(g) +
    explain +
    `<p class="kgHint">${esc(g.note || (g.basis ? g.basis + ' · 不含采样及其他程序占用。' : ''))}</p>`
  );
}

function guideVolumeCard() {
  const a = guideState.volume;
  const title = guideHead('lab', '训练估算', ib('guide:volume', 'refresh', '重新读取图集并估算'));
  if (!form.dataset?.trim())
    return title + `<p class="kgEmpty">选择训练图集后，自动估算每张图会练几次。</p>`;
  if (!a) return title + `<p class="kgEmpty">正在读取图集和组批设置…</p>`;
  if (a.average == null)
    return title + `<p class="kgHint caution">${esc(a.note || '请检查图集和训练参数。')}</p>`;
  const label = a.kind === 'planned' ? '按组批计划' : '估算';
  // With dynamic packing the effective epoch length uses this run's actual
  // planned rate, including its last partial epoch. Fixed batches drop tails.
  const epoch = a.method === 'count' ? a.epochSteps : a.images / a.perStep;
  const steps = epoch < 1 ? guideAverage(epoch) : guideCount(epoch);
  const average = guideAverage(a.average);
  return (
    title +
    `<div class="kgNumber"><span><small>每张图平均训练</small><strong>${esc(average)} <small>次</small></strong></span>
    ${btn('guide:inverse', '反推步数', 'train', 'btn')}</div>
    <div class="kgCounts">${guideMetric('可用图片', guideCount(a.images)) + guideMetric('平均张数 / 步', fmt(a.perStep)) + guideMetric('每轮约需', steps + ' 步')}</div>
    <p class="kgHint" title="${esc(a.note)}">${a.minBatch === a.maxBatch ? guideCount(a.minBatch) : guideCount(a.minBatch) + '–' + guideCount(a.maxBatch)} 张 / 步 · 预计 ${guideCount(a.total)} 张次</p>
    ${a.dropped ? `<small class="caution">超出预算的 ${guideCount(a.dropped)} 张已排除</small>` : ''}
    <details class="kgAbout"><summary>${label} · 怎样计算</summary>
    <p>${guideCount(a.total)} 张次 ÷ ${guideCount(a.images)} 张可用图，平均每张约 ${esc(average)} 次。图片每参与一次训练就计一次，采样图不计入。</p>
    <p>${a.method === 'count' ? '固定批次按每轮完整批数计算。' : '每轮步数按可用图数除以平均每步张数估算。'}${a.gradAcc > 1 ? '每步已包含 ' + guideCount(a.gradAcc) + ' 次梯度累积。' : ''}${esc(a.note)} 学习率不改变使用次数。</p></details>`
  );
}
function guideSidebar() {
  return `<div class="kgAside">
    <section class="box kgCard" id="kgVolume">${guideVolumeCard()}</section>
    <section class="box kgCard" id="kgGPU">${guideGPUCard()}</section>
    <section class="box kgCard" id="kgSample">${guideSampleCard()}</section>
  </div>`;
}

function guidePatch(id, render) {
  const host = $('#' + id);
  if (!host) return;
  const open = host.querySelector('details')?.open;
  const html = render();
  if (host._lastHTML === html) return;
  host.innerHTML = html;
  host._lastHTML = html;
  if (open && host.querySelector('details')) host.querySelector('details').open = true;
}
function guideGPURequest(force = false) {
  if (page !== 'train') return;
  const s = guideState;
  const caption = s.volume?.captionTokens || null;
  const device = gpu();
  const key = JSON.stringify([guideKey(guideGPUFields), device.total, device.used, caption]);
  if (!force && s.gpuKey === key) return;
  s.gpuKey = key;
  const seq = ++s.gpuSerial;
  clearTimeout(s.gpuTimer);
  const snap = { ...form };
  s.gpuTimer = setTimeout(
    async () => {
      if (page !== 'train') {
        if (seq === s.gpuSerial) s.gpuKey = '';
        return;
      }
      let data;
      try {
        data = await rpc('residency', { form: snap, hardware: device, caption });
      } catch (e) {
        data = { note: e.message };
      }
      if (seq !== s.gpuSerial) return;
      s.gpu = data;
      guidePatch('kgGPU', guideGPUCard);
    },
    force ? 0 : 260,
  );
}
async function guideHardware(force = false) {
  const s = guideState;
  if (s.checking || (!force && Date.now() - s.readAt < 30000)) return;
  s.checking = true;
  try {
    devices = await rpc('hardware');
    s.readAt = Date.now();
  } catch {
  } finally {
    s.checking = false;
    guideGPURequest(force);
  }
}
function guideRequest(force = false) {
  if (page !== 'train') return;
  const s = guideState;
  const key = guideKey(guideFields);
  if (force || key !== s.volumeKey) {
    const snap = { ...form };
    const serial = ++s.volumeSerial;
    s.volumeKey = key;
    s.volume = null;
    clearTimeout(s.volumeTimer);
    guidePatch('kgVolume', guideVolumeCard);
    if (snap.dataset?.trim())
      s.volumeTimer = setTimeout(
        async () => {
          if (page !== 'train') {
            if (serial === s.volumeSerial) s.volumeKey = '';
            return;
          }
          let data;
          try {
            data = await rpc('exposure', {
              form: snap,
              refresh: force,
              previous: force ? null : s.previous,
            });
          } catch (e) {
            data = { note: e.message };
          }
          if (serial !== s.volumeSerial) return;
          s.volume = data;
          s.previous = data.plan ?? null;
          guidePatch('kgVolume', guideVolumeCard);
          guideGPURequest();
        },
        force ? 0 : 360,
      );
  }
  guideGPURequest();
  guidePatch('kgCurve', guideCurve);
  guidePatch('kgSample', guideSampleCard);
}
function guideMount() {
  guideState.layout?.disconnect();
  if (page === 'train') {
    guideRequest();
    guideHardware();
    // Pin only when all three cards fit. An expanded explanation must still
    // scroll with the document, including when the training banner appears.
    const side = $('.kgAside'),
      main = $('main');
    if (!side || !main) return;
    const fit = () =>
      side.style.setProperty(
        '--kgTop',
        Math.min(66, main.clientHeight - side.offsetHeight - 14) + 'px',
      );
    const observer = (guideState.layout = new ResizeObserver(fit));
    observer.observe(main);
    observer.observe(side);
    fit();
  }
}
function guideDialog() {
  let d = $('#kgDialog');
  if (!d) {
    d = document.createElement('dialog');
    d.id = 'kgDialog';
    document.body.append(d);
  }
  return d;
}
function guideInverse() {
  const s = guideState,
    a = s.volume;
  if (!a || !a.images) return toast(!form.dataset?.trim() ? '请先选择图集文件夹。' :
    a?.note || '正在估算图集，请稍候再试。');
  const d = guideDialog();
  const snap = { ...form },
    key = s.volumeKey;
  d.innerHTML = `${guideHead('train', '按平均次数反推训练步数', ib('guide:close', 'exit', '关闭'))}
  <p>当前 ${guideCount(a.images)} 张可用图，${guideCount(+form.steps)} 步，预计每张平均练 ${esc(guideAverage(a.average))} 次。目标次数可自行填写。</p>
  <label class="field">希望每张图平均训练几次<input id="kgTarget" type="number" min="0.01" step="any" value="${Math.max(1, Math.round(a.average))}"></label>
  <div id="kgSuggestion" aria-live="polite"></div>
  <div class="kgButtons">${btn('guide:close', '取消') + btn('guide:steps', '使用这个步数', 'check', 'primary', 'disabled')}</div>`;
  const input = d.querySelector('input'),
    preview = $('#kgSuggestion'),
    apply = d.querySelector('.primary');
  let timer;
  const change = () => {
    clearTimeout(timer);
    const token = ++s.inverse;
    const target = Number(input.value);
    apply.disabled = true;
    if (!(Number.isFinite(target) && target > 0)) {
      preview.textContent = '请输入大于 0 的目标次数。';
      return;
    }
    preview.textContent = '正在按当前组批方式计算…';
    timer = setTimeout(async () => {
      try {
        const data = await rpc('exposure', { form: snap, target, previous: a.plan || null });
        if (token !== s.inverse || !d.open) return;
        if (!data.targetSteps || data.targetAverage == null) {
          preview.textContent = data.note || '未能计算，请检查目标次数。';
          return;
        }
        if (key !== guideKey(guideFields)) {
          preview.textContent = '图集或训练参数已变化，请关闭后重新计算。';
          return;
        }
        preview.innerHTML = `<b>${guideCount(data.targetSteps)} 步</b> · 预计平均 ${esc(guideAverage(data.targetAverage))} 次 / 张
          <p>只修改总步数，采样轮次随之更新。实际训练次数可能因组批和最后一轮而略有差异。</p>`;
        s.suggestSteps = data.targetSteps;
        apply.disabled = false;
      } catch (e) {
        if (token === s.inverse) preview.textContent = e.message;
      }
    }, 230);
  };
  d.onclose = () => {
    s.inverse++;
    clearTimeout(timer);
  };
  input.oninput = change;
  d.showModal();
  input.focus();
  input.select();
  change();
}
async function guideAction(key) {
  const s = guideState;
  if (key === 'volume') return guideRequest(true);
  if (key === 'gpu') return guideHardware(true);
  if (key === 'close') return guideDialog().close();
  if (key === 'inverse') return guideInverse();
  if (key === 'sample') {
    if (skillView === 'simple') {
      const every = $('[data-k="sample_every"]');
      every?.scrollIntoView({ block: 'center' });
      every?.focus();
      return;
    }
    section = 'sample';
    draw(true);
    $('[data-k="sample_every"]')?.focus();
    return;
  }
  if (key === 'steps') {
    if (
      !guideDialog().open ||
      guideDialog().querySelector('.primary')?.disabled ||
      !(s.suggestSteps > 0)
    )
      return;
    guideDialog().close();
    form.steps = String(s.suggestSteps);
    labs.plan = null;
    section = 'base';
    draw(true);
    loadModels();
    $('[data-k="steps"]')?.focus();
    toast('已将总步数改为 ' + guideCount(s.suggestSteps) + ' 步，尚未保存。');
    return;
  }
  if (key === 'slots' && s.gpu?.canApply) {
    const amount = s.gpu.suggested;
    if (
      !(await ask(
        '采用建议槽位',
        `将 GPU 驻留槽位从 ${form.stream_resident} 调整为 ${amount}。建议值预留约 20% 显存，未计入采样和其他程序。只更改当前表单。`,
        '使用 ' + amount + ' 槽',
      ))
    )
      return;
    if (s.gpu?.suggested !== amount || page !== 'train') return;
    form.stream_resident = String(amount);
    labs.plan = null;
    draw();
    toast('已采用建议，尚未保存。');
  }
}

function guideRunSummary(r, active) {
  const g = r.guide;
  if (!g) return '';
  const n = g.measuredStep,
    volume = g.total;
  const actual = n > 0 && volume > 0,
    average = actual && g.images ? volume / g.images : null;
  const source = actual
    ? `${g.source} · 截至第 ${guideCount(n)} 步`
    : active
      ? '等待训练计数'
      : '缺少训练计数';
  const m = g.residency;
  if (!actual && !m?.slots) return '';
  const first = `<div class="box kgCard kgRunStats">${guideHead('lab', '训练用量', `<small>${esc(source)}</small>`)}
    <div class="kgCounts">${guideMetric('图集图片', g.images ? guideCount(g.images) : '—') + guideMetric('累计张次', actual ? guideCount(volume) : '—') + guideMetric('平均每张', average != null ? guideAverage(average) + ' 次' : '—')}</div>
    <p class="kgHint">${actual ? '平均每步 ' + fmt(volume / n) + ' 张' : active ? '训练器记录步数后更新' : '找不到当时的累计张次'}${average != null ? ' · 按当时的图集索引计算，各图次数可能不同。' : !g.images ? ' · 缺少当时的图集数量。' : ''}</p></div>`;
  if (!m?.slots) return first;
  return `<div class="kgRunRow">${first}<div class="box kgCard">${guideHead('gpu', 'GPU 驻留', `<small>${esc(m.basis)}${m.depthSource === 'MOSS 默认层数' ? ' · 默认层数' : ''}</small>`)}${guideSlots(m)}</div></div>`;
}
