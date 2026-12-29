'use strict';

// Changing views only changes the controls. Presets are explicit edits to the same draft.
let skillView = localStorage.getItem('kohaku.trainingView') === 'expert' ? 'expert' : 'simple';
let previousStrategy = null;
const strategyLabels = {
  balanced: [
    '均衡',
    '第一次训练推荐',
    'layers',
    '用 INT8 存放底模，矩阵用 BF16 计算。自动调整显存，保留少量中间结果。',
  ],
  quality: [
    '画质优先',
    '减少量化影响',
    'studio',
    '请选原始 BF16 底模。用 BF16 加载和计算，内存和传输开销更高。已量化的权重无法恢复原始精度。',
  ],
  fast: [
    '速度优先',
    '启用 INT8 计算',
    'gauge',
    '开启 INT8 矩阵计算和反向计算，尝试融合前向与优化器更新。数值会变化，速度取决于显卡和图集，建议先短训对比。',
  ],
  low: [
    '低显存',
    '显存吃紧时选',
    'gpu',
    '用 8 位 AdamW 节省优化器显存，减少常驻层，关闭中间结果复用。每次只生成一张预览图。',
  ],
};
const optimizerGuide = {
  adamw: '第一次训练建议用 AdamW。先用它跑一轮，之后更容易比较其他设置的效果。',
  adamw16: '用 16 位保存优化器状态。比普通 AdamW 少占显存，更新精度也会改变。',
  adamw8bit: '通过 bitsandbytes 压缩优化器状态。显存紧张时可以试，不会自动打开 INT8 矩阵计算。',
  adamw8bit_kernel: '训练器内置的 8 位更新内核。更换显卡或训练尺寸后，建议先做短训测试。',
  muon: '让适合的矩阵使用 Muon，其余参数走 AdamW。更新方式不同，需要单独试学习率。',
  kohaku_pair: 'Demo 0.1.0 把 LoRA 的两个矩阵放在一起更新。还没证实优于 AdamW，少训时可能出现画风偏移和细节丢失。',
};
function optimizerName(key) {
  return (
    {
      adamw: 'AdamW',
      adamw16: 'AdamW · 16 位',
      adamw8bit: 'AdamW · 8 位',
      adamw8bit_kernel: 'AdamW · 8 位内核',
      muon: 'Muon',
      kohaku_pair: 'Kohaku Pair · Demo',
    }[key] || key
  );
}
function viewSelector() {
  return `<div class="tabs workModes" role="group" aria-label="配置模式">${[
    ['simple', '新手模式'],
    ['expert', '专家模式'],
  ]
    .map(([key, label]) =>
      btn(
        'work:' + key,
        label,
        '',
        key === skillView ? 'active' : '',
        `aria-pressed="${key === skillView}"`,
      ),
    )
    .join('')}</div>`;
}
function selectView(key, remember = true) {
  skillView = key;
  if (remember) localStorage.setItem('kohaku.trainingView', key);
}
function strategyValues(key) {
  const low = key === 'low',
    fast = key === 'fast',
    quality = key === 'quality';
  return {
    algorithm: 'lora',
    precision: 'bf16',
    base_precision: quality ? 'compute' : 'int8',
    int8_compute: fast ? 'on' : 'off',
    int8_dgrad: 'int8',
    kernel: 'auto',
    optimizer: low ? 'adamw8bit' : 'adamw',
    step_sync: 'step',
    loraplus_ratio: '1',
    memory: low ? 'low' : 'balanced',
    cache: 'offline',
    cache_action: 'build',
    batching: 'tokens',
    max_tokens: '5000',
    stream_override: 'ring',
    slot_plan: 'dynamic',
    stream_resident: low ? '8' : '42',
    reserve_mib: '1024',
    reuse_mib: '1024',
    attn_reuse: low || quality ? 'off' : 'adaptive',
    fwd_kernel: fast ? 'verified' : 'off',
    opt_fuse: fast ? 'verified' : 'off',
    train_text_refiner: 'False',
    rank_plan: 'fixed',
    lr_control: 'fixed',
    token_plan: 'fixed',
    protect: 'off',
    residual: 'off',
    refine: 'off',
    checkpoint_plan: 'off',
    cuda_rows: 'off',
    dx_kernel: 'off',
    attn_grad: 'off',
    mlp_kernel: 'off',
    lora_kernel: 'off',
    sample_batch: low ? '1' : '2',
  };
}
function activeStrategy() {
  return Object.keys(strategyLabels).find((k) =>
    Object.entries(strategyValues(k)).every(([name, v]) => String(form[name]) === v),
  );
}
function simpleToolbar() {
  return `<div class="spread sticky wrap workBar"><span class="row"><b>${esc(choices.algorithm[form.algorithm] || 'LoRA')} 训练</b>
    ${pill(activeStrategy() ? strategyLabels[activeStrategy()][0] : '当前配置', 'gray')}</span>
    <div class="actions">${btn('save', '保存配置', 'save', 'ghost')}${btn('start:validate', '校验', 'check')}${btn('start:train', '开始训练', 'play', 'primary')}</div></div>`;
}
function strategyCard() {
  const picked = activeStrategy();
  const tiles = Object.entries(strategyLabels)
    .map(
      ([k, [title, caption, symbol]]) =>
        `<button class="cardbtn workChoice ${picked === k ? 'active' : ''}" type="button" data-a="strategy:${k}" aria-pressed="${k === picked}">
    <span class="row">${icon(symbol)}<b>${title}</b></span><small>${caption}</small></button>`,
    )
    .join('');
  const summary = picked
    ? strategyLabels[picked][3]
    : '沿用已有参数。选一个方案可以快速设置 LoRA 训练，切换模式会保留已填内容。';
  return `<section class="box pad workStrategy"><div class="spread"><h2>训练方案</h2>
    ${previousStrategy ? btn('strategy:undo', '撤销方案', 'back', 'link') : btn('work:expert', '查看全部参数', 'arrow', 'link')}</div>
    <div class="workChoices">${tiles}</div><p>${esc(summary)}</p>
    <div class="workSummary">${pill(optimizerName(form.optimizer || 'adamw'))}
    ${pill(form.int8_compute === 'on' ? 'INT8 计算' : String(form.precision || 'bf16').toUpperCase() + ' 训练')}
    ${pill(form.cache === 'offline' && form.cache_action === 'build' ? '自动补缓存' : form.cache === 'offline' ? '仅用已有缓存' : '在线处理')}
    ${form.loraplus_ratio > 1 ? pill('LoRA+ × ' + form.loraplus_ratio) : ''}</div>
    ${form.init_from ? note('当前会继承已有权重。可在专家模式的「采样与导出」里检查或清空路径。', true) : ''}
    ${picked === 'quality' && /(?:int8|fp8|mxfp8)/i.test(form.transformer || '') ? note('当前底模文件名含有量化标记。建议在「底模文件」里选择 BF16 原始权重。', true) : ''}
    </section>`;
}
function simpleTrain() {
  return (
    simpleToolbar() +
    `<div class="kgTrain" data-section="simple"><div class="kgForm vstack">
    ${strategyCard()}
    <section class="box pad form workForm"><h2>模型与图集</h2><div class="grid">
      ${field('run_name', '给这次训练取个名字')}${field('gpu_index', '训练用的显卡')}
      ${field('weights', '模型根目录', true, '选择含 diffusion_models、text_encoders 和 vae 的文件夹')}
      ${field('transformer', '底模文件')}${field('variant', '底模版本')}
      ${field('dataset', '图集文件夹', true, '选择图片和同名标注所在的文件夹')}
      ${field('output', '保存位置', true, '留空时保存在 runs / moss')}
      ${field('txt_as', 'TXT 文件里写的是')}${field('caption', '训练使用的标注')}
    </div><p>整句描述选「自然语言」，逗号分隔的词选「标签」。图集准备好后，右侧会估算每张图平均训练几次。</p></section>
    <section class="box pad form workForm"><div class="spread"><h2>训练量与出图</h2>${btn('guide:inverse', '按次数算步数', 'train', 'link')}</div>
      <div class="grid">${field('steps', '总训练步数')}${field('target_area', '训练尺寸 · 保持图片比例')}
        ${field('sample_every', '每隔几步出图（0 关闭）')}${field('save_every', '每隔几步存档（0 关闭）')}</div>
      <p>出图方便你看效果，存档方便你选中途的版本。每条提示词每轮出一张图，在「实时监控」查看。</p>
      <details class="workExtra"><summary>更多参数　·　学习率、容量与保存</summary>
        <div class="grid">${field('lr', '学习率')}${field('schedule', '学习率策略')}
          ${field('dim', 'LoRA 容量（Rank）')}${field('alpha', 'LoRA 缩放（Alpha）')}
          ${field('save_format', '导出格式')}${field('sample_at_start', '训练前出对照图')}</div>
        <p>学习率控制每步修改的幅度。第一次训练 LoRA 可从 0.0001、Rank 和 Alpha 都为 32 开始。</p></details>
    </section>${prompts()}</div>${guideSidebar()}</div>`
  );
}
function optimizerHelp() {
  if (form.optimizer === 'kohaku_pair') {
    return `<section class="box pad workOptimizer"><div class="row">${icon('info')}<h2>Kohaku Pair · Demo</h2></div>
      <p>${esc(optimizerGuide.kohaku_pair)}</p>
      <p>仅支持标准 LoRA，使用逐步同步，优化器状态占用显存。请用新任务名，固定步数、学习率和采样种子，与 AdamW 对照。</p></section>`;
  }
  const ratio = Number(form.loraplus_ratio || 1);
  const up = +form.lr * ratio;
  return `<section class="box pad workOptimizer"><div class="row">${icon('info')}<h2>优化器怎么选</h2></div>
    <p>${esc(optimizerGuide[form.optimizer] || '请先选择训练器支持的优化器。')}</p>
    <p>LoRA+ 让输出矩阵用更高的学习率。1 倍保持原设置，尝试更高倍率时会关闭单组融合更新。${ratio > 1 && Number.isFinite(up) ? '按基础值计算，输入矩阵为 ' + esc(form.lr) + '，输出矩阵为 ' + +up.toPrecision(6) + '。' : ''}</p></section>`;
}
function inactiveField(k) {
  const int8 = form.int8_compute === 'on',
    base = ['int8', 'auto'].includes(form.base_precision) && form.algorithm !== 'full';
  const adam = form.optimizer === 'adamw' && form.step_sync === 'step' && form.algorithm !== 'full';
  if (k === 'step_sync' && form.optimizer === 'kohaku_pair') return '仅限逐步同步';
  if (k === 'int8_compute' && !base) return '需要 INT8 底模和适配器训练';
  if (k === 'int8_dgrad' && !int8) return 'INT8 矩阵计算已关闭';
  if (['cuda_rows', 'dx_kernel', 'fwd_kernel'].includes(k)) {
    if (!int8) return 'INT8 计算已关闭';
    if (form.base_precision !== 'int8') return '需要 INT8 底模';
    if (form.precision !== 'bf16') return '需要 BF16 训练';
  }
  if (k === 'dx_kernel' && form.int8_dgrad !== 'int8') return '需要 INT8 反向计算';
  if (k === 'opt_fuse' && Number(form.loraplus_ratio) > 1) return 'LoRA+ 已启用';
  if (['lr_control', 'opt_fuse'].includes(k) && !adam) return '需要 AdamW 逐步同步和适配器训练';
  if (k === 'loraplus_ratio' && form.algorithm !== 'lora') return '仅限 LoRA';
  if (k === 'loraplus_ratio' && !/^adamw/.test(form.optimizer)) return '仅限 AdamW 系列';
  return '';
}
function alignOptions(values) {
  const changed = [];
  if (values.optimizer === 'kohaku_pair' && values.algorithm !== 'lora') {
    values.optimizer = 'adamw';
    changed.push('Kohaku Pair（改用 AdamW）');
  }
  // Apply in dependency order. Do not silently modify the on-disk profile.
  for (const [k, v] of Object.entries({
    step_sync: 'step',
    int8_compute: 'off',
    cuda_rows: 'off',
    dx_kernel: 'off',
    fwd_kernel: 'off',
    loraplus_ratio: '1',
    opt_fuse: 'off',
    lr_control: 'fixed',
  })) {
    if (values[k] != null && values[k] !== v && inactiveField(k)) {
      values[k] = v;
      changed.push(
        {
          step_sync: '延迟同步',
          int8_compute: 'INT8 计算',
          cuda_rows: '行量化',
          dx_kernel: '融合反向',
          fwd_kernel: '融合前向',
          loraplus_ratio: 'LoRA+',
          opt_fuse: '融合更新',
          lr_control: '自适应学习率',
        }[k],
      );
    }
  }
  if (changed.length) toast('已关闭不兼容的选项 · ' + changed.join('、'));
}
async function workAction(k, value) {
  if (k === 'work') {
    selectView(value);
    section = 'base';
    header();
    draw(true);
    loadModels();
    return;
  }
  if (job) return toast('当前任务完成后再切换训练方案。');
  if (value === 'undo' && previousStrategy) {
    Object.assign(form, previousStrategy);
    previousStrategy = null;
  } else if (Object.hasOwn(strategyLabels, value) && value !== activeStrategy()) {
    const [title, , , description] = strategyLabels[value];
    const next = strategyValues(value);
    if (
      !(await ask(
        '切换到「' + title + '」',
        description +
          '\n\n采用 LoRA、离线缓存和动态显存调度，重设优化器、精度、组批及自定义内核。保留路径、学习率、训练步数和采样提示词。仅更改当前表单。',
        '应用方案',
      ))
    )
      return;
    previousStrategy = Object.fromEntries(Object.keys(next).map((name) => [name, form[name]]));
    Object.assign(form, next);
  } else return;
  labs.plan = cache = null;
  draw();
  toast(previousStrategy ? '已应用到表单，可撤销或保存配置。' : '已还原之前的训练方案。');
}
