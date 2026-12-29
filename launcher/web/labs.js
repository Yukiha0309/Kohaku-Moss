'use strict';
const labs = {
  tab: 'overview',
  scan: null,
  material: null,
  query: '',
  filter: '',
  offset: 0,
  group: null,
  plan: null,
  board: [],
  boardKey: '',
  ticket: 0,
  precision: null,
  formats: null,
  view: 'formats',
  fresh: false,
};
const tabset = (name, state, labels) =>
  `<div class="tabs labTabs">${Object.entries(labels)
    .map(([key, title]) => btn(name + ':' + key, title, '', state === key ? 'active' : ''))
    .join('')}</div>`;
const lack = (text) => `<small class="labHint">${esc(text)}</small>`;
function runtimeControls() {
  const dynamic = ['dynamic', 'joint'].includes(form.slot_plan),
    joint = form.slot_plan === 'joint',
    selective = form.checkpoint_plan === 'selective',
    pack = form.token_plan === 'adaptive',
    feedback = form.lr_control === 'feedback',
    reuse = form.attn_reuse === 'adaptive';
  const opts = [
    (dynamic || reuse || selective || form.refine === 'tail') && field('reserve_mib', '显存预留目标（MiB）'),
    reuse && field('reuse_mib', '复用上限（MiB）'),
    selective && field('retain_mib', '保留激活上限（MiB）'),
    pack && field('pack_window', '每个组批窗口的样本数'),
    feedback && field('lr_window', '学习率观察窗口（步）'),
    feedback && field('lr_floor', '学习率下限占原计划（%）'),
  ].filter(Boolean);
  const hints = [];
  if (joint)
    hints.push('按实际 Token 数和显存余量统一分配驻留、Attention 复用与保留激活的预算。采样前归还额外槽位。');
  else if (dynamic)
    hints.push('按上方槽位上限和可用显存起步，自动使用环形加载。每步之间按需增减，采样前释放新增槽位。');
  if (reuse)
    hints.push('只在当前训练块内保留 Attention 输出与归一化统计。按剩余显存分配，空间不足的层仍重算。');
  if (selective)
    hints.push('优先保留末段整层或 Attention 子层的激活。其余层沿用训练器的梯度检查点。显存不足时自动缩减。');
  if (pack)
    hints.push('用离线缓存的实际长度组合样本。遵守 Token 上限和超长处理规则，每步的样本和顺序可能改变。');
  if (feedback)
    hints.push('预热后，按损失与梯度中位数调整原计划的倍率，最高 100%。观察窗口越短越容易受波动影响。');
  const issues = [];
  if ((dynamic || reuse || pack || selective || form.refine === 'tail') && (form.cache !== 'offline' || form.batching !== 'tokens'))
    issues.push('请使用离线缓存和按 Token 组批。');
  if (dynamic && form.protect === 'adaptive')
    issues.push('原版逐层校准固定了槽位。可切换至自适应 2.0 与联合调度。');
  if (dynamic && !joint && form.protect === 'adaptive2')
    issues.push('自适应 2.0 的动态驻留请选择联合显存调度。');
  if ((feedback || form.opt_fuse === 'verified') && (form.optimizer !== 'adamw' || form.step_sync !== 'step'))
    issues.push('融合更新与反馈学习率需要 AdamW 和逐步同步。');
  if ((reuse || dynamic || feedback || form.opt_fuse === 'verified') && form.algorithm === 'full')
    issues.push('这些训练优化适用于 LoRA 或 DoRA。');
  return `<div id="runtimeControls" class="engineGroup vstack">
    <h3>训练策略</h3>
    <div class="grid cols3">${field('slot_plan', '驻留策略') + field('token_plan', 'Token 组批') + field('lr_control', '自适应学习率')}</div>
    ${opts.length ? `<div class="grid cols3">${opts.join('')}</div>` : ''}
    ${hints.length ? `<div class="engineNotes">${hints.map(lack).join('')}</div>` : ''}
    ${issues.length ? note(issues.join(' '), true) : ''}
  </div>`;
}
function planView() {
  const p = labs.plan,
    adaptive = ['adaptive', 'adaptive2'].includes(form.protect),
    refine = form.refine === 'tail',
    advanced = refine || form.protect === 'adaptive2' || form.residual === 'mse';
  const wants = form.protect === 'adaptive' || [form.cuda_rows, form.dx_kernel, form.fwd_kernel].includes('verified');
  const ready = form.int8_compute === 'on' && form.base_precision === 'int8' && form.precision === 'bf16';
  return `<div id="planView" class="box pad vstack"><div class="spread wrap"><div class="row"><h2>训练优化</h2>${pill('实验')}</div>
  <div class="row wrap">${adaptive && p?.adaptive ? btn('labRemeasure', '重新测量', '', 'ghost') : ''}${btn('labPreset:speed', '性能四项', '', 'ghost')}${btn('labPreset:fused', '四项＋融合', '', 'ghost')}${btn('labPreset:all', '开启六项', '', 'ghost')}${btn('labPreset:boost', '性能增强', '', 'ghost')}${btn('labPreset:precision', '精度与加速七项', '', 'ghost')}${btn('start:plan', adaptive ? '校准并预览' : '预览方案', 'layers')}</div></div>
  <div class="grid cols3">${
    field('cuda_rows', 'INT8 行量化') +
    field('fwd_kernel', 'INT8 矩阵前向') +
    field('dx_kernel', 'INT8 矩阵反向') +
    field('attn_grad', 'Attention 反向') +
    field('attn_reuse', 'Attention 前向复用') +
    field('opt_fuse', 'AdamW 融合更新') +
    field('mlp_kernel', 'MLP 融合内核') +
    field('lora_kernel', 'LoRA 专用内核') +
    field('checkpoint_plan', '梯度检查点')
  }</div>
  ${wants && !ready ? `<div class="row wrap">${btn('labUseInt8', '启用 INT8 矩阵计算', 'check')}${lack('同时将训练精度设为 BF16、基础精度设为 INT8。')}</div>` : ''}
  ${form.dx_kernel === 'verified' && form.int8_dgrad !== 'int8' ? note('请把上方的 INT8 反向计算设为 8 位。16 位反向可继续使用原生内核。') : ''}
  ${(form.attn_grad === 'verified' || form.attn_reuse === 'adaptive') && (form.precision !== 'bf16' || form.kernel !== 'auto') ? note('注意力优化需要 BF16 和自动注意力内核。') : ''}
  ${[form.cuda_rows, form.dx_kernel, form.attn_grad, form.fwd_kernel, form.opt_fuse, form.mlp_kernel, form.lora_kernel].includes('verified') ? lack('择优内核启动时在固定输入上校验并计时。仅当数值通过且局部耗时降低超过 3% 时启用。短训报告可查看实际调用次数。') : ''}
  ${form.attn_grad === 'verified' ? lack('Attention 保留完整序列和所有训练步。Q 梯度可能因浮点累加顺序略有变化。要求三路梯度相对偏差各不超过 0.02%。') : ''}
  ${runtimeControls()}
  <div class="engineGroup vstack"><h3>精度与分层策略</h3>
  <div class="grid cols3">${field('protect', '混合精度') + field('residual', '量化误差补偿') + field('refine', '渐进式精度') +
    (adaptive ? field('bf16_mib', '额外 BF16 权重预算（MiB）') : '') +
    (refine ? field('refine_pct', '原始 BF16 收尾占比（%）') : '') + field('rank_plan', 'LoRA 容量')}</div>
  ${advanced && (form.algorithm !== 'lora' || form.precision !== 'bf16' || form.base_precision !== 'int8' || form.train_text_refiner !== 'False' || !form.transformer)
    ? note('请选择原始 BF16 底模、BF16 训练和 INT8 基础精度，使用 LoRA 并关闭文本精炼层训练。', true) : ''}
  ${form.residual === 'mse' ? lack('加载时用原始权重逐行修正 INT8 量化残差。额外耗时集中在模型加载阶段，原文件保持不变。') : ''}
  ${form.protect === 'adaptive2' ? lack('2.0 支持仅量化权重。开启 INT8 计算时，部分梯度偏差较大的投影可单独采用 16 位反向。') : ''}
  ${refine ? '<div id="refineInfo">' + refineInfo() + '</div>' : ''}</div>
  ${adaptive ? lack('选择原始 BF16 单文件、LoRA、离线缓存与 ring 流式加载。校准后按误差和预算保留敏感投影。修改预算可复用测量结果，自动驻留会在开训时重新估算。') : ''}
  ${
    p
      ? `<div id="precisionResult" class="vstack">
    <div class="labStat">${stat('建议驻留槽位', p.slots.n, '/ ' + p.slots.depth)}${stat('基础单槽估算', fmt(p.slots.per, 1), 'MiB') + stat('空闲显存', fmt(p.slots.free), 'GiB') + stat('保留预算', fmt(p.slots.reserve), 'GiB')}</div>
    ${p.adaptive ? precisionMap(p.adaptive) : ''}
    ${p.ranks?.length ? `<div><div class="spread"><h3>逐层 Rank</h3><small>${p.ranks.length} 层 · 平均 ${fmt(p.ranks.reduce((x, y) => x + y, 0) / p.ranks.length, 1)}</small></div><div class="rankBars">${p.ranks.map((r, i) => `<i style="height:${(100 * r) / Math.max(...p.ranks)}%" title="层 ${i} · Rank ${r}"></i>`).join('')}</div></div>` : ''}
    ${p.projection ? note('选择 ' + p.projection.toUpperCase() + ' 保留 BF16。抽样量化误差 Q ' + fmt(p.risk.q * 100, 3) + '%　O ' + fmt(p.risk.o * 100, 3) + '%') : ''}
  </div>`
      : ''
  }
  ${!adaptive || form.rank_plan === 'auto' ? lack('分层 Rank 仅适用于未量化 BF16 单文件上的 LoRA。按权重样本的有效秩分配容量，保持平均 Rank 和 Alpha / Rank 比例。') : ''}</div>`;
}
function refineInfo() {
  const steps = Number(form.steps), pct = Number(form.refine_pct);
  if (!Number.isInteger(steps) || steps < 2 || !Number.isInteger(pct) || pct < 1 || pct > 99)
    return note('收尾占比应为 1 到 99 的整数，训练至少 2 步。', true);
  const plan = labs.plan?.adaptive;
  if (plan?.rows.length && plan.selected.length === plan.rows.length)
    return note('按本次预览的槽位和预算，全部主层从第 1 步起就能使用原始 BF16，无需中途切换。');
  const at = Math.max(1, steps - Math.ceil((steps * pct) / 100));
  return `<div class="refinePlan">
    <div class="spread wrap"><strong>第 1 – ${at} 步 · INT8 / 混合精度</strong><strong>第 ${at + 1} – ${steps} 步 · 原始 BF16</strong></div>
    <div class="phaseBar" style="--part:${(at / steps) * 100}%"></div>
    ${lack('仅在一次参数更新结束后切换。保留优化器状态，重新读取原始 BF16，缩减驻留槽位。需保留底模文件，精修阶段可能更慢。短训按短训步数另算。')}
  </div>`;
}
function precisionMap(a) {
  const dense = new Set(a.selected), grad16 = new Set(a.grad16 || []);
  const names = ['q', 'k', 'v', 'o', 'ffn_up_gate', 'ffn_down'];
  const depth = a.rows.length / 6;
  const name = (r) => `layers.${r.index}.proj.${r.part}`;
  const tooltip = (r) =>
    `第 ${r.index} 层 · ${r.part} · ${dense.has(name(r)) ? 'BF16' : grad16.has(name(r)) ? 'INT8 · 16 位反向' : 'INT8'}\n输出偏差 ${fmt(r.output)}% · 输入梯度偏差 ${fmt(r.gradient)}%${grad16.has(name(r)) ? ' → ' + fmt(r.grad16) + '%' : ''}`;
  return `<div class="vstack">
  <div class="spread wrap"><h3>逐层精度分配</h3><small>${a.pool} 张样本池　·　${a.steps} 步实测　·　${a.slots} 个槽位</small></div>
  <div class="precisionMap" style="--depth:${depth}">${names
    .map((part, i) => {
      const group = a.rows.filter((r) => r.part === part).sort((x, y) => x.index - y.index);
      return (
        `<span>${['Q', 'K', 'V', 'O', 'FFN ↑', 'FFN ↓'][i]}</span>` +
        group
          .map((r) => `<i class="${dense.has(name(r)) ? 'dense' : grad16.has(name(r)) ? 'grad16' : ''}" title="${esc(tooltip(r))}"></i>`)
          .join('')
      );
    })
    .join('')}</div>
  <div class="spread wrap"><div class="row">${pill('BF16　' + dense.size)}${pill('INT8　' + (a.rows.length - dense.size - grad16.size), 'gray')}${grad16.size ? pill('INT8 · 16 位反向　' + grad16.size, 'warn') : ''}</div><small>额外权重约 ${fmt(a.extra, 1)} / ${a.budget} MiB</small></div>
  <details class="evalBox"><summary>查看 ${a.rows.length} 个投影的误差明细</summary>
  <div class="flowTable sensitivity"><table><thead><tr><th>层号</th><th>投影</th><th>输出偏差</th><th>输入梯度偏差</th><th>训练精度</th></tr></thead>
  <tbody>${a.rows.map((r) => `<tr><td>${r.index}</td><td>${esc(r.part)}</td><td>${fmt(r.output)}%</td><td>${fmt(r.gradient)}%${grad16.has(name(r)) ? ' → ' + fmt(r.grad16) + '%' : ''}</td><td>${dense.has(name(r)) ? pill('BF16') : grad16.has(name(r)) ? pill('INT8 · 16 位反向', 'warn') : pill('INT8', 'gray')}</td></tr>`).join('')}</tbody></table></div></details>
  ${lack(a.version === 2 ? '每列为一个模型块。2.0 按实际权重大小、交换槽开销和校准误差分配预算。表中偏差为局部投影回放值，不能换算为画质。' : '每列为一个模型块，从第 0 层开始。将同一批激活与上游梯度分别送入 INT8 和 BF16 投影，按两项相对偏差中的较大值优先保护。结果仅反映局部误差。')}</div>`;
}
function backwardReport(summary) {
  if (!summary) return '';
  return Object.entries({ dx_kernel: '矩阵反向', attn_grad: '注意力反向' })
    .map(([k, name]) => {
      const r = summary[k];
      if (!r) return '';
      let rows = r.checks
        .map((x) => {
          let values = x.errors
            ? x.errors.map((e) => fmt(e * 100, 5) + '%').join(' / ')
            : x.exact
              ? '逐值一致'
              : '未通过';
          const status = r.reason || !x.enabled ? '原生' : (x.hits ?? r.hits) ? '已择优' : '未命中';
          return `<tr><td>${esc(x.shape.join(' × '))}</td><td>${fmt(x.native_ms, 3)}</td><td>${fmt(x.kernel_ms, 3)}</td><td>${esc(values)}</td><td>${pill(status, status === '已择优' ? '' : 'gray')}</td></tr>`;
        })
        .join('');
      return `<div class="spread wrap top"><h3>${name}</h3>${pill('调用 ' + r.hits + ' 次', r.hits ? '' : 'gray')}</div>
      ${rows ? `<div class="flowTable"><table><thead><tr><th>测试尺寸</th><th>原生 ms</th><th>自研 ms</th><th>${k === 'dx_kernel' ? 'BF16 输出' : 'Q / K / V 偏差'}</th><th>执行</th></tr></thead><tbody>${rows}</tbody></table></div>` : ''}
      ${lack(r.reason ? '未通过启动检查，已保留原生内核。' + r.reason : k === 'dx_kernel' ? '固定 4105 行，含权重布局转换和输出缩放，不计共同的输入量化。' : '固定输入的局部相对误差。测试耗时仅涵盖注意力反向。')}`;
    })
    .join('');
}
function runtimeView(r) {
  if (!r) return '';
  const { lr, memory: m, reuse: a, tokens: t, fwd_kernel: fwd, opt_fuse: opt } = r;
  const tiles = [],
    info = [],
    traces = [];
  const prec = r.precision, residual = r.residual, cp = r.checkpoint;
  if (prec?.depth) {
    tiles.push(stat('初始 BF16 投影', fmt(prec.initialBF16, 0), '/ ' + (prec.depth * 6)));
    info.push(`初始方案额外使用 16 位反向的投影共 ${prec.grad16} 个。起始驻留权重约 ${fmt(prec.initialMiB, 1)} MiB。`);
    if (prec.totalSteps) {
      tiles.push(stat('BF16 精修', fmt(prec.denseSteps, 0), '步'));
      info.push(prec.allDense ? '预算可覆盖全部投影，从第一步开始使用原始 BF16。' : prec.switchedAt
        ? `第 ${prec.switchedAt} 步恢复了 ${prec.denseCount} 个原始 BF16 投影，切换用时 ${fmt(prec.switchSeconds, 2)} 秒。精修起始槽位 ${prec.bf16Slots} 个。`
        : `计划第 ${prec.bf16From} 步切换至原始 BF16，共 ${prec.totalSteps} 步。`);
      if (prec.switchedAt) traces.push([prec.switchedAt, '渐进精度', 'BF16 · ' + prec.bf16Slots + ' 槽位', '进入收尾阶段']);
    }
  }
  if (residual?.matrices) {
    tiles.push(stat('权重误差降幅', fmt(residual.weightErrorReductionPct, 2), '%'));
    info.push(`在 ${fmt(residual.matrices, 0)} 个 INT8 矩阵中修正 ${fmt(residual.changed, 0)} / ${fmt(residual.rows, 0)} 行。降幅按权重重建 L2 计算，仅用于量化误差对照。`);
    if (residual.fallback) info.push('补偿使用 PyTorch 计算。');
  }
  if (cp) {
    tiles.push(stat('保留整层 / 仅注意力', fmt(cp.whole, 0) + ' / ' + fmt(cp.attention, 0), '次'));
    info.push(cp.reason || `为减少重算保留的激活估算峰值 ${fmt(cp.peakEstimateMiB, 1)} MiB。容量不足时沿用整层检查点。`);
  }
  if (m?.initial) {
    tiles.push(stat('当前驻留', fmt(m.current, 0), '/ ' + fmt(m.depth, 0) + ' 层'));
    info.push(
      `驻留从 ${m.initial} 层起步，实际范围 ${m.minSlots} – ${m.maxSlots}，调整 ${m.changes} 次。显存预留目标 ${m.reserveMiB} MiB。`,
    );
    for (let p of m.events || []) traces.push([p.step, '驻留', p.old + ' → ' + p.new + ' 层', p.reason]);
  }
  if (m?.reason) info.push(m.reason);
  if (m?.joint) {
    info.push(`联合调度最近为复用留出 ${m.cacheMiB || 0} MiB，为选择性检查点留出 ${m.retainMiB || 0} MiB。`);
    if (m.transferSamples) info.push(`采集 ${m.transferSamples} 次传输时序，平滑后的权重等待占比 ${fmt(m.waitPct, 2)}%。最近一次搬运 ${fmt(m.sampledGB, 2)} GB。`);
  }
  if (a) {
    tiles.push(stat('Attention 复用', fmt(a.hits, 0), '次'));
    info.push(
      `复用峰值 ${fmt(a.peakMiB, 1)} MiB。受预算限制 ${a.limited} 次，复用条件变化 ${a.misses} 次。${a.hits ? '' : '当前任务仍用原生重算。'}`,
    );
  }
  if (t?.after) {
    const before = t.tokens / (t.before * t.budget),
      after = t.tokens / (t.after * t.budget);
    tiles.push(stat('计划填充率', fmt(after * 100, 1), '%'));
    info.push(
      `同一 Token 上限下，顺序组批 ${t.before} 批，实际方案 ${t.after} 批，填充率 ${fmt(before * 100, 1)}% → ${fmt(after * 100, 1)}%。最长 ${t.largest} / ${t.budget}。统计覆盖已规划的 ${t.samples} 个样本实例，含尚未训练的批次。`,
    );
  }
  if (lr?.window) {
    tiles.push(stat('下步学习率倍率', fmt(100 * lr.factor, 1), '%'));
    info.push(
      `每 ${lr.window} 步观察一次，预热 ${lr.warmup} 步，已调整 ${lr.changes} 次。最近使用 ${Number(lr.used || 0).toExponential(3)}，下一步 ${Number(lr.next || 0).toExponential(3)}。`,
    );
    for (let p of lr.events)
      traces.push([
        p.step,
        '学习率',
        fmt(p.factor * 100, 1) + '% · ' + Number(p.rate).toExponential(2),
        p.reason,
      ]);
  }
  if (lr?.reason) info.push(lr.reason);
  const checks = [];
  for (const [kind, item] of [
    ['INT8 前向', fwd],
    ['融合 AdamW', opt],
    ['MLP 融合', r.mlp_kernel],
    ['LoRA 融合', r.lora_kernel],
  ]) {
    if (!item) continue;
    for (const c of item.checks) {
      let used = c.hits ?? item.hits;
      const size =
        item === opt ? c.shape[0] + ' 个参数张量' : (c.rows || 4105) + ' 行 · ' + c.shape.join(' × ');
      const status = !c.enabled ? '原生' : used ? '启用' : '未命中';
      checks.push(
        `<tr><td>${kind}</td><td>${esc(size)}</td><td>${fmt(c.native_ms, 3)}</td><td>${fmt(c.kernel_ms, 3)}</td><td>${c.exact ? '逐值一致' : '未通过'}</td><td>${fmt(used, 0)}</td><td>${pill(status, status === '启用' ? '' : 'gray')}</td></tr>`,
      );
    }
    if (item.reason) info.push(`${kind} 未通过检查的形状保留原生实现。${item.reason}`);
    if (item.limited) info.push(`${kind} 有 ${item.limited} 个形状因验证显存不足保留原生实现。`);
  }
  if (fwd)
    info.push('前向按本机调优配置分别测量，计入输入与权重的缩放，不含共用的行量化。未命中时沿用原生计算。');
  if (opt) info.push('AdamW 对照包含梯度裁剪与更新。首次更新由原生优化器初始化状态。');
  if (r.mlp_kernel || r.lora_kernel)
    info.push('MLP 与 LoRA 对照包括两次前向和一次反向。核对输出、底模分支梯度、输入梯度和两组 LoRA 参数梯度。没有调用的形状不计入实际加速。');
  return `<section class="runtimeReport vstack"><div class="spread"><h3>训练优化明细</h3>${pill('已记录 ' + (r.step || 0) + ' 步', 'gray')}</div>
    ${tiles.length ? `<div class="runtimeTiles">${tiles.join('')}</div>` : ''}
    ${checks.length ? `<div class="flowTable"><table><thead><tr><th>内核</th><th>测试规模</th><th>原生 ms</th><th>自研 ms</th><th>校验</th><th>调用</th><th>执行</th></tr></thead><tbody>${checks.join('')}</tbody></table></div>` : ''}
    <div class="engineNotes">${info.map(lack).join('')}</div>
    ${
      traces.length
        ? `<details class="evalBox"><summary>近期调整记录</summary><div class="flowTable"><table><thead><tr><th>步数</th><th>策略</th><th>调整结果</th><th>触发原因</th></tr></thead><tbody>${traces
            .sort((a, b) => a[0] - b[0])
            .map((row) => `<tr>${row.map((col) => `<td>${esc(col)}</td>`).join('')}</tr>`)
            .join('')}</tbody></table></div></details>`
        : ''
    }
  </section>`;
}
function accelerationView(r) {
  return r.results
    .filter((x) => x.ok && (x.cudaRows || x.mask || x.backward || x.runtime))
    .map((x) => {
      const c = x.cudaRows;
      return `<details class="evalBox" ${r.results.length === 1 ? 'open' : ''}><summary>${esc(x.label)} · ${x.mask ? 'BF16 保护 ' + x.denseCount + ' 个投影　' : ''}${x.backward ? '反向内核对照　' : ''}${c ? '行量化调用 ' + c.hits + ' 次' : ''}${!x.mask && !x.backward && !c ? '训练优化' : ''}</summary>
    ${runtimeView(x.runtime)}
    ${backwardReport(x.backward)}
    ${x.mask ? lack('分配方案 ' + x.mask + '　·　额外权重约 ' + fmt(x.extraMiB, 1) + ' MiB') : ''}
    ${c?.checks?.length ? `<div class="flowTable"><table><thead><tr><th>行宽</th><th>列缩放</th><th>原生 μs</th><th>CUDA μs</th><th>结果</th></tr></thead><tbody>${c.checks.map((t) => `<tr><td>${t.width}</td><td>${t.scaled ? '有' : '无'}</td><td>${fmt(t.native_ms * 1000, 1)}</td><td>${fmt(t.cuda_ms * 1000, 1)}</td><td>${pill(!t.exact ? '校验失败' : t.enabled ? '启用' : '原生', t.enabled ? '' : 'gray')}</td></tr>`).join('')}</tbody></table></div>` : ''}
    ${c ? lack(c.reason ? '已回退原生内核。' + c.reason : `独立量化测试，每组 ${c.checks[0]?.rows || 0} 行。本轮另有 ${c.fallback} 次使用原生行量化。`) : ''}</details>`;
    })
    .join('');
}
function metricsTable(r) {
  return `<details class="evalBox" open><summary>首步训练指标与精度对照</summary><div class="flowTable"><table><thead><tr><th>组别</th><th>首步 Loss</th><th>梯度范数</th><th>输出偏差</th><th>输入梯度偏差</th><th>筛选</th></tr></thead><tbody>${r.results.map((x) => `<tr><td>${esc(x.label)}</td><td>${fmt(x.firstLoss, 5)}</td><td>${fmt(x.firstGrad, 5)}</td><td>${x.errors ? fmt(x.errors.output) + '%' : '—'}</td><td>${x.errors ? fmt(x.errors.gradient) + '%' : '—'}</td><td>${pill(!x.ok ? '失败' : x.eligible === false ? (x.errors ? '超出容差' : '无对照') : x.errors ? '通过' : '未做矩阵对照', !x.ok || x.eligible === false ? 'warn' : '')}</td></tr>`).join('')}</tbody></table></div>
 ${lack('首步取自实际训练。误差来自固定矩阵的 FP32 对照，容差 ' + fmt(r.limit, 1) + '%。内核误差不能预测出图质量。')}</details>`;
}
function clearScan() {
  Object.assign(labs, {
    scan: null,
    material: null,
    tab: 'overview',
    query: '',
    filter: '',
    group: null,
    offset: 0,
    ticket: labs.ticket + 1,
  });
  if ($('#labScan')) $('#labScan').innerHTML = note('图集或筛选条件已变化，请重新扫描。');
}
const pathKey = (s) =>
  String(s || '')
    .replaceAll('/', '\\')
    .replace(/\\+$/, '')
    .toLowerCase();
async function loadScan() {
  if (labs.scan || !form.dataset || !env.installed) return;
  const t = ++labs.ticket;
  try {
    const r = await rpc('lastData', { path: form.dataset });
    if (
      t !== labs.ticket ||
      !r.id ||
      pathKey(r.root) !== pathKey(form.dataset) ||
      r.trigger !== form.trigger.trim().toLowerCase() ||
      r.txt_as !== form.txt_as ||
      r.caption !== form.caption ||
      +r.split_pct !== +form.split_pct
    )
      return;
    labs.scan = r;
    labs.fresh = false;
    if (page === 'studio') draw();
  } catch {}
}
function dataView() {
  const d = labs.scan;
  return `<div class="box pad vstack">
 <div class="spread wrap"><div class="row">${tile('studio')}<div><h2>本地素材库</h2><small>检查重复、构图和标注，按缺口筛选素材</small></div></div>
 <div class="row">${btn('nav:disk', '缓存管理', 'disk') + btn('start:inspectData', '扫描素材', 'search', 'primary')}</div></div>
 <div class="grid studioFields">${field('dataset', null, true, '选择素材文件夹') + field('trigger', '触发词 · 可选', false, '例：角色名') + field('txt_as', 'TXT 读取方式') + field('caption', '训练标注模板') + field('split_pct', '验证集比例')}</div>
 </div>${labs.output ? `<div class="box pad spread wrap"><div><h3>已复制并校验</h3><small class="path">${esc(labs.output.path)}</small></div><div class="row">${btn('labShow', '打开目录', 'folder') + btn('labUse', '用作训练集', 'arrow', 'primary')}</div></div>` : ''}<div id="labScan" class="vstack">${
   !d
     ? `<div class="box pad vstack"><h2>从现有素材开始</h2><div class="grid cols3">${[
         ['studio', '查看素材分布', '定位稀缺构图和色调，按文件名、标签或描述找图。'],
         ['layers', '检查重复与风险', '核对同图、近似图、低细节图片与触发词覆盖。'],
         ['folder', '生成独立副本', '复制筛选结果或划分训练集与验证集，保留源文件。'],
       ]
         .map(([k, h, s]) => `<div class="mini vstack">${tile(k)}<b>${h}</b><small>${s}</small></div>`)
         .join(
           '',
         )}</div>${note('扫描只读取图集。除非明确选择复制，否则不会写入图片、标注或训练缓存。')}</div>`
     : `<div class="spread wrap">${tabset('labTab', labs.tab, { overview: '素材概览', gallery: '筛选找图', tags: '标签与缺口', split: '拆分图集' })}<small>${labs.fresh ? '已检查' : '上次扫描'} · 复用 ${d.reused} 项特征</small></div>
 ${labs.tab === 'overview' ? dataSummary(d) : labs.tab === 'tags' ? dataTags(d) : labs.tab === 'split' ? splitView(d) : dataGallery(d)}`
 }</div>`;
}
function dataSummary(d) {
  const s = d.stats;
  const filters = [
    ['可用图像', d.n, ''],
    ['完全重复', d.duplicates, '重复'],
    ['近似候选', s.近似 || 0, '近似'],
    ['低细节', s.低细节 || 0, '低细节'],
    ['缺少标注', s.缺标注 || 0, '缺标注'],
  ];
  return `<div class="dataStats">${filters.map(([t, n, f]) => `<button class="box" data-a="labFilter:${f}"><small>${t}</small><strong>${n}</strong></button>`).join('')}</div>
 <div class="grid"><div class="box pad vstack"><div class="spread"><h2>画幅分布</h2>${pill(d.unique + ' 张去重图')}</div>
 ${['竖构图', '横构图', '近方形'].map((k) => `<button class="distRow" data-a="labFilter:${k}"><span>${k}</span>${track(pct(s[k] || 0, d.unique))}<b>${s[k] || 0}</b></button>`).join('')}
 ${btn('labFilter:小图', '查看短边不足 512 的图片 · ' + (s.小图 || 0), 'studio', 'link')}</div>
 <div class="box pad vstack"><h2>色调与细节聚类</h2>
 <div class="colors">${d.groups.map((g, i) => `<button style="background:rgb(${g.rgb.join(',')});flex:${g.n}" data-a="labFilter:c${i}" title="${g.name} · ${g.n}"></button>`).join('')}</div><div class="swatches">${d.groups.map((g, i) => `<button data-a="labFilter:c${i}"><i style="background:rgb(${g.rgb.join(',')})"></i>${g.name} <b>${g.n}</b></button>`).join('')}</div>
 </div></div>
 ${
   d.delta
     ? `<div class="box pad spread wrap"><div><h3>与上次扫描对比</h3><small>新增 ${d.delta.new}　图像改动 ${d.delta.modified}　标注改动 ${d.delta.annotations}　移出或不可读 ${d.delta.removed}</small></div>
 ${d.changed ? btn('nav:disk', '检查缓存', 'disk') : btn('start:fill', '增量补全训练缓存', 'disk')}</div>`
     : ''
 }
 <div class="box pad vstack"><div class="spread"><h2>值得复查</h2>${btn('labTab:tags', '分析素材缺口', 'activity', 'link')}</div>
 ${d.tips.map((t) => note(t)).join('') || lack('未发现明显的集中趋势。')}
 ${d.invalid ? note('无法读取 ' + d.invalid + ' 项，未纳入统计。' + d.bad.map((b) => b.file + ' · ' + b.error).join(' / '), true) : ''}
 ${lack('完全重复按文件内容判断。近似和清晰度是人工复查线索，色调聚类不识别角色或具体画师。')}</div>`;
}
function dataTags(d) {
  return `<div class="box pad vstack"><h2>标注覆盖</h2>
 <div class="grid">${Object.entries(d.evidence)
   .map(
     ([title, terms]) =>
       `<div class="mini"><h3>${title}</h3>${Object.entries(terms)
         .map(([k, n]) => `<div class="distRow"><span>${k}</span>${track(pct(n, d.unique))}<b>${n}</b></div>`)
         .join('')}</div>`,
   )
   .join('')}</div>
 ${lack('只统计中英文关键词命中，可能有遗漏或重叠。低覆盖项可作为补充素材的搜索方向。')}</div>
 <div class="box pad vstack"><div class="spread"><h2>触发词与绑定风险</h2>${d.trigger ? btn('labFilter:缺触发词', '查看未命中的图', 'studio', 'link') : ''}</div>
 ${d.trigger ? `<b>${esc(d.trigger)} · ${d.triggerHits} / ${d.unique}</b>${note(d.bound.length ? '触发词出现时，以下词也有至少 80% 的出现率。可补充其他服装、背景和视角，对照是否绑定。' : '暂未发现高频伴随词。')}${tagCloud(d.bound)}` : lack('填写触发词后重新扫描，查看触发词覆盖率和高频伴随词。')}
 <h2>常见标签与描述词</h2>${tagCloud(d.top)}${lack('按去重图数统计。点击词条在本地找图。')}</div>`;
}
function tagCloud(list) {
  return `<div class="cloud">${list.map(([k, n]) => `<button data-a="labKeyword" data-key="${esc(k)}">${esc(k)} <b>${n}</b></button>`).join('')}</div>`;
}
function splitView(d) {
  return `<div class="box pad vstack"><h2>复制到独立目录</h2><div class="grid cols3">${stat('训练集', d.train, '张') + stat('验证集', d.validation, '张') + stat('跳过完全重复', d.duplicates, '张')}</div>
 <div class="bar">${d.train ? `<i style="width:${pct(d.train, d.unique)}%;background:var(--accent)"></i>` : ''}<i style="width:${pct(d.validation, d.unique)}%;background:#8e9de4"></i></div>
 <p>按内容哈希稳定分组。相同文件只保留第一份，近似图在同一侧，缺标注图片仍保留。保留相对目录和同名 TXT、JSON、caption 文件。</p>
 ${d.validation ? '' : note('独立分组不足，无法生成非空验证集。', true)}
 <div class="row wrap">${btn('labCopy:split', '选择目录并复制', 'folder', 'primary') + btn('labTab:gallery', '先检查素材', 'studio')}</div>
 ${lack('生成 train 与 val 子目录，不改写原文件。验证集供后续评估使用，不自动参与训练。')}</div>`;
}

function dataGallery(d) {
  const m = labs.material;
  const options = [
    ['', '全部素材'],
    ...[
      '缺标注',
      '近似',
      '重复',
      '缺触发词',
      '低细节',
      '小图',
      '竖构图',
      '横构图',
      '近方形',
      '训练',
      '验证',
    ].map((k) => [k, k]),
    ...d.groups.map((g, i) => ['c' + i, '组 ' + (i + 1) + ' · ' + g.name]),
  ];
  return `<div class="box pad vstack"><div class="row wrap">
 <input class="grow" id="mq" value="${esc(labs.query)}" placeholder="按描述、标签或文件名搜索" maxlength="120">
 <select id="mf">${options.map(([key, v]) => `<option value="${key}" ${key === labs.filter ? 'selected' : ''}>${v}</option>`).join('')}</select>
 ${btn('labSearch', '查找', 'search', 'primary') + btn('labFilter:', '重置', '', 'link')}</div>
 ${
   !m
     ? lack('正在读取素材…')
     : `<div class="spread wrap"><small>${labs.group != null ? '同组素材 · ' : ''}共 ${m.count} 张　${m.count ? labs.offset + 1 : 0} – ${Math.min(m.count, labs.offset + 12)}</small><div class="row">${labs.offset ? btn('labTurn:-12', '上一页', 'back') : ''}${labs.offset + 12 < m.count ? btn('labTurn:12', '下一页', 'next') : ''}${m.count && labs.group == null ? btn('labCopy:subset', '复制筛选结果', 'folder') : ''}</div></div>
 <div class="gallery">${m.rows.map((r, i) => `<div class="shot"><button data-a="labItem:${i}" title="${esc(r.file)}">${r.thumb ? `<img src="data:image/jpeg;base64,${r.thumb}" alt="">` : '文件已变化，请重扫'}<b class="cut">${esc(r.file)}</b><small>${r.w} × ${r.h} · ${r.ratio} · ${r.split}</small></button><div class="row wrap">${r.flags.map((t) => pill(t, 'warn')).join('')}${r.flags.some((k) => ['近似', '重复'].includes(k)) ? btn('labGroup:' + r.group, '查看同组', '', 'link') : ''}</div></div>`).join('')}</div>`
 }
 </div>`;
}
const filterParams = () => ({
  scan: labs.scan.id,
  query: labs.query,
  filter: labs.filter,
  offset: labs.offset,
  group: labs.group,
});
async function findMaterials(filter = '', query = '', offset = 0, group = null) {
  Object.assign(labs, { filter, query, offset, group, tab: 'gallery', material: null });
  const t = ++labs.ticket;
  draw();
  const m = await rpc('materials', filterParams());
  if (t === labs.ticket) {
    labs.material = m;
    if (page === 'studio') draw();
  }
}
function hardwareView() {
  const key = labs.view;
  const tabs = {
    formats: '格式快测',
    ...(env.installed ? { precision: '内核精度' } : {}),
    board: '报告排行',
  };
  const r = labs[key];
  return (
    hw() +
    `<div class="spread wrap">${tabset('labView', key, tabs)}
 <div class="row"><input id="reportInput" type="file" accept=".json" multiple hidden>${btn('labImport', '导入 JSON', 'folder') + btn('nav:gauge', env.installed ? '训练测试' : '显卡快测', 'gauge')}</div></div>` +
    (key === 'board'
      ? leaderView()
      : `<div class="box pad vstack">
 <div class="spread wrap"><div class="row">${tile('lab')}<div><h2>${key === 'formats' ? '张量核心对照' : '训练内核数值对照'}</h2><small>${key === 'formats' ? '无需模型与 Python · SM 80+' : '固定矩阵 · 无需训练图集'}</small></div></div>
 ${btn('start:' + key, '开始测试', 'play', 'primary')}</div>
 <div class="grid labIntro">${field('gpu_index', '测试设备')}<small>${key === 'formats' ? '同一组标量构造重复矩阵，预热 2 轮，测量 7 轮。FP8 需要 SM 89 及以上。' : '采用相同随机输入、权重和目标，测量线性层的前向、均方误差及反向。预热 3 轮，取 7 轮中位数。'}</small></div>
 </div>
 <div class="box pad vstack"><div class="spread"><h2>实测结果</h2>${r ? btn('labExport', '导出 JSON', 'down') : pill('等待测试', 'gray')}</div>
 ${r ? formatTable(r) : `<div class="grid cols3">${(key === 'formats' ? ['BF16', 'INT8', 'FP8 E4M3'] : ['BF16 基线', 'INT8 双反向', 'FP8 权重与矩阵']).map((k, i) => `<div class="mini vstack">${tile(['cube', 'layers', 'activity'][i], ['', 'blue', 'violet'][i])}<b>${k}</b><small>运行后显示速度与误差</small></div>`).join('')}</div>`}</div>`)
  );
}
function formatTable(r) {
  const mma = r.type === 'formats',
    vals = r.results.filter((x) => x.ok !== false),
    max = Math.max(...vals.map((x) => x.rate || 1 / x.ms));
  return `<div class="flowTable"><table><thead><tr><th>格式</th><th>${mma ? '指令吞吐' : '每轮耗时'}</th><th>输出偏差</th>${mma ? '' : '<th>输入梯度偏差</th><th>Loss 偏差</th>'}</tr></thead><tbody>
 ${r.results.map((x) => `<tr><td><b>${esc(x.label)}</b></td>${x.ok === false ? `<td colspan="4">${esc(x.reason)}</td>` : `<td>${fmt(x.rate || x.ms, 3)} ${esc(x.unit || 'ms')}${track(pct(x.rate || 1 / x.ms, max))}</td><td>${fmt(x.error ?? x.output, 3)}%</td>${mma ? '' : `<td>${fmt(x.gradient, 3)}%</td><td>${fmt(x.loss, 4)}%</td>`}`}</tr>`).join('')}
 </tbody></table></div>
 <small>${esc(r.model || r.gpu)} · ${day(r.date)} · ${esc(r.protocol)}</small>
 ${note(mma ? '相对 L2 误差基于高精度标量参考值。指令吞吐仅供同种格式跨设备对照，不代表模型速度。' : '前向和输入梯度采用相对 L2 误差，损失采用相对误差。FP32 参考来自相同输入。固定矩阵不能预测整体出图质量。')}`;
}
const numberOK = (n) => typeof n === 'number' && Number.isFinite(n) && n >= 0 && n < 1e12;
function scoreRows(r, local = false) {
  const valid = ['gpu', 'formats', 'precision', 'smoke', 'tune'];
  if (
    !r ||
    !valid.includes(r.type) ||
    typeof (r.model || r.gpu) !== 'string' ||
    !Number.isFinite(r.date) ||
    r.date < 1e12 ||
    r.date > 9e12
  )
    return [];
  const rows = [];
  function add(group, score, unit, error = null, mem = null) {
    if (!numberOK(score) || !score || (error != null && !numberOK(error)) || (mem != null && !numberOK(mem)))
      return;
    const row = {
      model: (r.model || r.gpu).slice(0, 90),
      group,
      score,
      unit,
      error,
      mem,
      local,
      date: r.date,
    };
    row.key = [row.model, group, r.date, score].join('|');
    rows.push(row);
  }
  if (
    r.type === 'gpu' &&
    r.verified === true &&
    r.iterations === 7 &&
    r.warmup === 2 &&
    ['KM-GPU-1', undefined].includes(r.protocol) &&
    String(r.version).startsWith('2.')
  ) {
    add('FP16 · 显卡快测', r.tf?.[0], 'TFLOPS');
    add('显存读写', r.gb?.[0], 'GB/s');
  }
  if (!Array.isArray(r.results) || r.results.length > 20) return rows;
  for (const x of r.results) {
    if (!x || typeof x.label !== 'string' || x.label.length > 60) continue;
    if (
      r.type === 'formats' &&
      r.protocol === 'KM-MMA-1' &&
      r.verified === true &&
      r.iterations === 7 &&
      ['BF16', 'INT8', 'FP8 E4M3'].includes(x.label) &&
      numberOK(x.error)
    ) {
      add('张量核心 · ' + x.label, x.rate, x.label === 'INT8' ? 'TOPS' : 'TFLOPS', x.error);
    }
    if (
      r.type === 'precision' &&
      r.protocol === 'KM-LINEAR-1' &&
      r.iterations === 7 &&
      x.ok === true &&
      numberOK(x.ms) &&
      numberOK(x.gradient)
    )
      add('训练内核 · ' + x.label, x.ms, 'ms', x.gradient);
    if (
      ['smoke', 'tune'].includes(r.type) &&
      r.protocol === 'KM-TRAIN-1' &&
      x.ok === true &&
      x.form &&
      typeof r.workload === 'string' &&
      /^[a-f0-9]{24}$/.test(r.workload)
    ) {
      const param = [
        r.workload,
        r.algorithm,
        r.rank,
        r.rank_plan,
        r.variant,
        r.optimizer,
        r.precision,
        r.target,
        r.grad_acc,
        r.batching,
        r.batch_size,
        r.steps,
        r.seed,
        x.format,
        x.form.max_tokens,
        x.form.stream_resident,
        x.form.stream_override,
        x.form.memory,
        x.form.kernel,
        x.form.protect,
        r.tune,
      ];
      if (x.form.cuda_rows === 'verified' || x.mask || x.backward)
        param.push(x.form.cuda_rows || 'off', x.mask || 'none');
      if (x.backward)
        param.push(
          ...['dx_kernel', 'attn_grad'].map((k) =>
            !x.backward[k] ? 'off' : x.backward[k].hits ? 'used' : 'fallback',
          ),
        );
      if (x.runtime) {
        const f = x.form;
        param.push(
          ...['fwd_kernel', 'opt_fuse'].map((k) =>
            !x.runtime[k] ? 'off' : x.runtime[k].hits ? 'used' : 'fallback',
          ),
        );
        param.push(f.slot_plan, f.token_plan, f.lr_control, f.attn_reuse);
        if (f.token_plan === 'adaptive') param.push(f.pack_window);
        if (f.lr_control === 'feedback') param.push(f.lr_window, f.lr_floor);
        if (f.attn_reuse === 'adaptive') param.push(f.reuse_mib);
        if (f.attn_reuse === 'adaptive' || ['dynamic', 'joint'].includes(f.slot_plan) || f.checkpoint_plan === 'selective' || f.refine === 'tail') param.push(f.reserve_mib);
        if (f.checkpoint_plan === 'selective') param.push(f.checkpoint_plan, f.retain_mib);
        if (f.residual === 'mse') param.push('residual');
        if (f.refine === 'tail') param.push('BF16-tail', f.refine_pct);
        for (const key of ['mlp_kernel', 'lora_kernel'])
          if (x.runtime[key]) param.push(key, x.runtime[key].hits ? 'used' : 'fallback');
      }
      if (param.some((k) => !(typeof k === 'string' || typeof k === 'number') || String(k).length > 40))
        continue;
      add('短训 · ' + param.join(' / '), x.tokens_per_s, 'Token/s', x.errors?.gradient ?? null, x.devicePeak);
    }
  }
  return rows;
}
function loadBoard() {
  try {
    labs.formats = JSON.parse(localStorage['mma-21'] || 'null');
    labs.board = JSON.parse(localStorage['board-21'] || '[]');
  } catch {
    labs.board = [];
  }
}
function localRows() {
  return [...reports, labs.formats, labs.precision].flatMap((r) => scoreRows(r, true));
}
function scoreTitle(group) {
  if (!group.startsWith('短训 · ')) return group;
  const [
    id,
    algo,
    rank,
    profile,
    variant,
    opt,
    precision,
    area,
    acc,
    batching,
    batch,
    steps,
    seed,
    mode,
    max,
    slots,
    stream,
    memory,
    kernel,
    protect,
    tune,
    rows,
    mask,
    dx,
    attention,
  ] = group.slice(5).trim().split(' / ');
  const detail =
    (rows === 'verified' ? ' · CUDA 择优' : '') +
    (dx === 'used' ? ' · 融合矩阵反向' : '') +
    (attention === 'used' ? ' · 分块注意力反向' : '') +
    (mask && mask !== 'none' ? ' · 混合 ' + mask.slice(0, 6) : '');
  return `短训 · ${mode} · ${String(algo).toUpperCase()} R${rank} · ${batching === 'tokens' ? max + ' tokens' : batch + ' 张'} · ${slots} 槽 · ${kernel === 'auto' ? '自动内核' : kernel}${detail} · ${steps} 步 · ${id.slice(0, 6)}`;
}
function leaderView() {
  const combined = [...new Map([...labs.board, ...localRows()].map((r) => [r.key, r])).values()];
  const keys = [...new Set(combined.map((x) => x.group))];
  if (!keys.length)
    return `<div class="box pad">${empty('还没有可对照的报告', '先完成一次测试，或导入其他设备导出的标准 JSON。')}</div>`;
  const k = keys.includes(labs.boardKey) ? labs.boardKey : keys[0];
  labs.boardKey = k;
  labs.keys = keys;
  const group = combined
    .filter((x) => x.group === k)
    .sort((a, b) => (k.startsWith('训练内核') ? a.score - b.score : b.score - a.score));
  return `<div class="box pad vstack"><div class="spread wrap"><div class="row"><h2>本地排行榜</h2>${pill(group.length + ' 条')}</div>${labs.board.length ? btn('labClear', '清空导入', '', 'link') : ''}</div>
 <select id="compareKey" title="${esc(k)}">${keys.map((t, i) => `<option value="${i}" ${t === k ? 'selected' : ''}>${esc(scoreTitle(t))}</option>`).join('')}</select>
 <div class="flowTable"><table><thead><tr><th>名次</th><th>设备</th><th>实测值</th><th>误差</th><th>显存</th><th>时间</th></tr></thead><tbody>${group.map((x, i) => `<tr><td>${i + 1}</td><td><b>${esc(x.model.replace(/^NVIDIA GeForce /, ''))}</b> ${pill(x.local ? '本机' : '导入', x.local ? '' : 'gray')}</td><td>${fmt(x.score, 3)} ${esc(x.unit)}</td><td>${x.error == null ? '—' : fmt(x.error, 3) + '%'}</td><td>${x.mem == null ? '—' : fmt(x.mem, 2) + ' GiB'}</td><td>${day(x.date)}</td></tr>`).join('')}</tbody></table></div>
 ${lack('按相同测试与格式分榜。内核耗时越低越好，吞吐越高越好。张量核心列出输出误差，训练内核及短训列出内核输入梯度误差。导入数据未经认证。')}
 ${k.startsWith('短训') ? note('按样本编码指纹、主要配置与测试步数分组。比较时仍需核对实际模型文件、驱动和功耗。') : ''}</div>`;
}
async function takeFiles(files) {
  if (files.length > 30) throw Error('每次最多导入 30 个 JSON。');
  const combined = new Map(labs.board.map((x) => [x.key, x])),
    keys = new Set(localRows().map((x) => x.key));
  let count = 0,
    skipped = 0,
    duplicate = 0;
  for (const f of files) {
    try {
      if (f.size > 256 * 1024) throw Error('too large');
      const rows = scoreRows(JSON.parse((await f.text()).replace(/^\uFEFF/, '')));
      if (!rows.length) throw Error('invalid');
      for (const row of rows) {
        if (combined.has(row.key) || keys.has(row.key)) {
          duplicate++;
          continue;
        }
        if (!count) labs.boardKey = row.group;
        combined.set(row.key, row);
        count++;
      }
    } catch {
      skipped++;
    }
  }
  if (combined.size > 800) throw Error('本机最多保存 800 条导入成绩，请先清理。');
  const next = [...combined.values()];
  localStorage['board-21'] = JSON.stringify(next);
  labs.board = next;
  labs.view = 'board';
  draw();
  toast(`新增 ${count} 条，重复 ${duplicate} 条，跳过 ${skipped} 个无效文件`);
  return [count, duplicate, skipped];
}

async function trainingPreset(mode) {
  if (job) return toast('请等待当前任务完成。');
  if (mode === 'precision') {
    if (form.algorithm !== 'lora' || form.cache !== 'offline' || !form.transformer || form.train_text_refiner !== 'False')
      return ask('请先选择底模与训练方式', '七项组合需要原始 BF16 单文件、LoRA 和离线缓存，请关闭文本精炼层训练。', '知道了', false);
    if (!(await ask('精度与加速七项', [
      '开启自适应混合精度 2.0、逐行量化残差补偿和渐进式 BF16 收尾。',
      '使用联合显存调度、MLP 和 LoRA 融合择优，以及选择性梯度检查点。同步开启 Attention 前向复用。',
      '按 Token 顺序组批，沿用原学习率计划。切换为 BF16 训练和 INT8 矩阵计算，保留既有反向精度、前向择优、优化器融合、收尾比例与预算。',
      '精修阶段会增加主机内存需求和训练时间。只修改表单，请先校准并预览。',
    ].join('\n\n'), '应用到表单'))) return;
    Object.assign(form, {
      precision: 'bf16', base_precision: 'int8', int8_compute: 'on',
      protect: 'adaptive2', residual: 'mse', refine: 'tail',
      kernel: 'auto', batching: 'tokens', slot_plan: 'joint', attn_reuse: 'adaptive',
      checkpoint_plan: 'selective', mlp_kernel: 'verified', lora_kernel: 'verified',
      token_plan: 'fixed', lr_control: 'fixed',
    });
    if (form.int8_dgrad !== 'int8') form.dx_kernel = 'off';
    labs.plan = cache = null;
    draw();
    $('#planView')?.scrollIntoView({ block: 'start' });
    return toast('请先点「校准并预览」，再校验并短训。');
  }
  const boost = mode === 'boost', fused = mode === 'fused', kernels = boost || fused;
  if (kernels && form.algorithm !== 'lora')
    return ask('请先选择 LoRA', 'MLP 与 LoRA 融合内核仅适用于 LoRA。', '知道了', false);
  if (form.algorithm === 'full' || form.cache !== 'offline' || (!kernels && form.protect === 'adaptive')) {
    return ask(
      '请先调整训练条件',
      '组合适用于 LoRA 或 DoRA、离线缓存。逐层 BF16 校准固定了驻留槽位，请关闭该校准或单独开启其他优化。',
      '知道了',
      false,
    );
  }
  const allSix = mode === 'all';
  const body = [
    fused
      ? '在性能四项上增加 MLP 与 LoRA 融合择优。沿用动态驻留和 Attention 前向复用，关闭联合显存调度和选择性梯度检查点。'
      : boost
      ? '启用 INT8 矩阵前向、AdamW 融合更新和 Attention 前向复用，使用联合显存调度。MLP 与 LoRA 融合内核校验后择优，按显存余量选择性保留激活。'
      : '启用 INT8 矩阵前向择优、AdamW 融合更新择优、动态驻留和 Attention 前向复用。',
    allSix
      ? '同时启用自适应 Token 组批和反馈学习率。样本顺序、每步样本数和学习率可能改变。'
      : '使用顺序 Token 组批，学习率沿用原计划。',
    fused
      ? '使用 BF16 训练、INT8 矩阵计算与输入梯度、INT8 前向和 AdamW 融合择优，逐步同步。自动注意力，关闭自研行量化、矩阵与注意力反向择优。'
      : '同步设置为 BF16 训练、INT8 底模和矩阵计算、AdamW 逐步同步、自动注意力。保留现有行量化和反向选项。',
    kernels ? '关闭混合精度保护、量化误差补偿和 BF16 收尾。无需逐层校准。' : '切换回性能组合时关闭精度与加速七项的新增策略。',
    '仅修改当前表单。显存预算和窗口沿用表单值。' + (form.loraplus_ratio > 1 ? '为兼容融合更新，将关闭 LoRA+。' : ''),
  ];
  if (!(await ask(fused ? '应用四项＋融合' : boost ? '应用性能增强' : allSix ? '开启六项训练优化' : '应用四项性能优化', body.join('\n\n'), '应用到表单'))) return;
  Object.assign(form, {
    precision: 'bf16',
    base_precision: 'int8',
    int8_compute: 'on',
    optimizer: 'adamw',
    loraplus_ratio: '1',
    step_sync: 'step',
    kernel: 'auto',
    batching: 'tokens',
    slot_plan: boost ? 'joint' : 'dynamic',
    ...(fused ? { int8_dgrad: 'int8', cuda_rows: 'off', dx_kernel: 'off', attn_grad: 'off' } : {}),
    protect: kernels || form.protect === 'adaptive2' ? 'off' : form.protect,
    residual: 'off',
    refine: 'off',
    checkpoint_plan: boost ? 'selective' : 'off',
    mlp_kernel: kernels ? 'verified' : 'off',
    lora_kernel: kernels ? 'verified' : 'off',
    fwd_kernel: 'verified',
    opt_fuse: 'verified',
    attn_reuse: 'adaptive',
    token_plan: allSix ? 'adaptive' : 'fixed',
    lr_control: allSix ? 'feedback' : 'fixed',
  });
  if (form.int8_dgrad !== 'int8') form.dx_kernel = 'off';
  labs.plan = null;
  cache = null;
  draw();
  $('#planView')?.scrollIntoView({ block: 'start' });
  toast('组合已应用到表单。建议先校验并跑一次训练冒烟。');
}
async function labAction(k, v, el) {
  switch (k) {
    case 'labPreset':
      return trainingPreset(v);
    case 'labRemeasure':
      return start('plan', { refresh: true });
    case 'labUseInt8':
      Object.assign(form, { base_precision: 'int8', precision: 'bf16', int8_compute: 'on' });
      labs.plan = null;
      cache = null;
      draw();
      $('#planView')?.scrollIntoView({ block: 'nearest' });
      return;
    case 'labTab':
      if (v === 'gallery') return findMaterials();
      labs.tab = v;
      draw();
      break;
    case 'labTurn':
      return findMaterials(labs.filter, labs.query, labs.offset + +v, labs.group);
    case 'labKeyword':
      return findMaterials('', el.dataset.key);
    case 'labGroup':
      return findMaterials('', '', 0, +v);
    case 'labSearch':
      return findMaterials($('#mf').value, $('#mq').value);
    case 'labFilter':
      return findMaterials(v || '');
    case 'labItem': {
      const r = labs.material.rows[+v];
      const answer = await ask(
        r.file,
        `${r.w} × ${r.h}　${r.ratio}\n细节分数 ${r.sharp}　中央区域边缘占比 ${fmt(r.center * 100, 1)}%\n\n${r.caption || '无标注'}`,
        '打开所在目录',
      );
      if (answer)
        await rpc('open', { path: labs.scan.root + '\\' + r.file.split('/').slice(0, -1).join('\\') });
      break;
    }
    case 'labShow':
      return rpc('open', { path: labs.output.path });
    case 'labUse': {
      const output = labs.output;
      const dest = output.path + '\\' + (output.counts.selected ? 'selected' : 'train');
      if (
        !(await ask(
          '切换训练图集',
          '将训练表单指向 ' + dest + '，同时清空原自定义缓存路径。不会立即训练或改写已保存配置。',
          '使用',
        ))
      )
        return;
      form.dataset = dest;
      form.cache_dir = '';
      cache = null;
      clearScan();
      labs.output = null;
      section = 'data';
      selectView('expert', false);
      go('train');
      break;
    }
    case 'labCopy': {
      if (job || !labs.scan) return;
      const subset = v === 'subset';
      if (!subset && !labs.scan.validation) return toast('至少需要两组可分开的素材。');
      const info = filterParams();
      const destination = await rpc('browse', { path: '' });
      if (!destination || info.scan !== labs.scan?.id) return;
      if (
        !(await ask(
          '复制到新目录',
          (subset
            ? '复制筛选命中的图像和标注，跳过内容完全重复的文件。'
            : '创建 train 和 val 子目录并复制图像与标注。') +
            '\n\n' +
            destination +
            '\n\n将额外占用磁盘空间。源文件保持原样。',
          '开始复制',
        ))
      )
        return;
      return start('splitData', { ...info, destination, subset });
    }
    case 'labView':
      labs.view = v;
      draw();
      break;
    case 'labImport':
      $('#reportInput').click();
      break;
    case 'labClear':
      if (await ask('清空导入记录', '只清空本机排行榜中导入的成绩，保留原 JSON 文件和本机测试。', '清空')) {
        labs.board = [];
        localStorage.removeItem('board-21');
        draw();
      }
      break;
    case 'labExport':
      if (labs[labs.view] && (await rpc('export', { report: labs[labs.view] }))) toast('已导出测试结果');
      break;
  }
}
async function labDone(act, r, snap) {
  if (act === 'inspectData') {
    clearScan();
    if (['trigger', 'split_pct', 'caption', 'txt_as', 'dataset'].every((k) => snap[k] === form[k])) {
      labs.scan = r;
      labs.fresh = true;
    } else toast('扫描完成，当前图集条件已更改，请重新扫描。');
  }
  if (act === 'plan') {
    if (Object.keys(snap).every((k) => form[k] === snap[k])) labs.plan = r;
    else toast('校准期间配置已改变，请按当前设置预览。');
  }
  if (act === 'splitData') {
    labs.output = r;
    if (
      await ask(
        '复制校验通过',
        Object.entries(r.counts)
          .map(([k, v]) => k + ' · ' + v + ' 张')
          .join('　') +
          '\n\n' +
          r.path,
        '打开目录',
      )
    )
      await rpc('open', { path: r.path });
  }
  if (act === 'precision' || act === 'formats') {
    const report = { version: workVersion(), date: Date.now(), ...r };
    labs[act] = report;
    labs.view = act;
    if (act === 'formats') localStorage['mma-21'] = JSON.stringify(report);
  }
}
document.addEventListener('change', (e) => {
  if (e.target.id === 'reportInput') takeFiles([...e.target.files]).catch((ex) => toast(ex.message));
  if (e.target.id === 'compareKey') {
    labs.boardKey = labs.keys[+e.target.value];
    draw();
  }
  if (e.target.id === 'mf') action('labSearch').catch((ex) => toast(ex.message));
  if (
    ['trigger', 'dataset', 'caption', 'txt_as', 'split_pct'].includes(e.target.dataset.k) &&
    page === 'studio'
  ) {
    draw();
    loadScan();
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && e.target.id === 'mq') action('labSearch').catch((ex) => toast(ex.message));
});
