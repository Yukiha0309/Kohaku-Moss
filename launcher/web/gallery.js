'use strict';

// Preview only the run selected in the launcher. Never send file paths from
// image metadata to the native shell, or expose an arbitrary folder to WebView.
let album = null;
const contactSize = 8;
const stepLabel = (step) =>
  step === 0 ? '训练前基准图' : step === -1 ? '全部轮次拼图' : '第 ' + guideCount(step) + ' 步';
const imageId = (file, big = false) => [file.step, file.name, file.rev, big].join('/');
function freshAlbum(path) {
  return {
    path,
    index: null,
    selected: null,
    follow: true,
    compare: false,
    prompt: 0,
    offset: 0,
    busy: false,
    queued: false,
    error: '',
    stamp: null,
    rendered: null,
    cache: new Map(),
    failed: new Set(),
    loading: new Set(),
    overlay: null,
    job: null,
    active: false,
    retry: null,
    retries: 0,
  };
}
function sampleHost(r, active) {
  const path = r.path || '';
  if (!path && !r.sampling) return '';
  return `<section class="box kgGallery" id="kgGallery" data-run="${esc(path)}"></section>`;
}
function sampleMount(r, active, reset = false) {
  const host = $('#kgGallery');
  if (!host || !r) return;
  const path = r.path || '';
  if (!album || album.path !== path) {
    clearTimeout(album?.retry);
    $('#kgViewer')?.close();
    album = freshAlbum(path);
  }
  const a = album;
  const stamp = r.guide?.stamp || '';
  a.job = r;
  a.active = active;
  const changed = stamp !== a.stamp;
  a.stamp = stamp;
  if (path && (changed || reset || (!a.index && !a.busy && !a.error))) {
    if (changed) {
      a.retries = 0;
      a.failed.clear();
    }
    sampleScan(a);
  }
  paintAlbum(a);
}
async function sampleScan(a) {
  if (!a?.path || a !== album) return;
  if (a.busy) {
    a.queued = true;
    return;
  }
  a.busy = true;
  try {
    const index = await rpc('sampleIndex', { path: a.path, watch: !!a.job?.external });
    if (a !== album) return;
    a.index = index;
    a.error = '';
    if (a.follow || !index.rounds.some((row) => row.step === a.selected)) {
      a.selected = index.rounds[0]?.step ?? null;
      a.follow = true;
      if (!a.compare) a.offset = 0;
    }
    if (
      a.active &&
      a.stamp &&
      (!index.rounds.length || index.rounds[0].files.length < (a.job.guide?.sampling?.prompts || 1))
    )
      retryAlbum(a);
  } catch (e) {
    a.error = e.message;
    if (a.active) retryAlbum(a);
  } finally {
    a.busy = false;
    if (a === album) paintAlbum(a);
    if (a.queued) {
      a.queued = false;
      sampleScan(a);
    }
  }
}
function retryAlbum(a) {
  if (a.retry || a.retries >= 3) return;
  a.retry = setTimeout(() => {
    a.retry = null;
    if (a !== album || page !== 'screen') return;
    a.retries++;
    a.failed.clear();
    a.rendered = null;
    sampleScan(a);
  }, 1500);
}
function sampleTiming(a) {
  const r = a.job,
    cfg = r.guide?.sampling || r.sampling || {};
  const n = cfg.every,
    per = cfg.prompts ?? cfg.perRound;
  if (!n) return a.index?.rounds?.length ? '' : cfg.error || '本次训练没有开启自动采样。';
  const step = Math.max(
    r.last?.step || 0,
    r.guide?.measuredStep || 0,
    r.resumeStep || 0,
    a.index?.rounds[0]?.step || 0,
  );
  const planned = guideTimeline(+r.steps, n, cfg.baseline, per || 0);
  const latest = a.index?.rounds[0]?.step ?? -1;
  const next = (Math.floor(step / n) + 1) * n;
  let text = '每 ' + guideCount(n) + ' 步' + (per ? '出 ' + guideCount(per) + ' 张' : '采样');
  if (!a.active && r.state !== 'paused') return text;
  if (cfg.baseline && latest < 0 && step === 0) return text + ' · 训练前先生成基准图';
  const due = Math.floor(step / n) * n;
  if (due > 0 && due > latest && a.active)
    return text + ' · 等待第 ' + guideCount(due) + ' 步的图片写入';
  if (next <= planned.steps)
    return (
      text + ' · 下一轮第 ' + guideCount(next) + ' 步，还差 ' + guideCount(next - step) + ' 步'
    );
  if (latest < 0) return text + ' · 本次训练步数不足一个间隔';
  return text + ' · 已到最后一轮';
}
function albumItems(a) {
  const rounds = a.index?.rounds || [];
  const row = rounds.find((r) => r.step === a.selected) || rounds[0];
  if (!row) return [];
  if (!a.compare) return row.files.map((f) => ({ ...f, step: row.step }));
  const items = [];
  for (const group of rounds) {
    const f = group.files.find((x) => x.index === a.prompt);
    if (f) items.push({ ...f, step: group.step });
  }
  return items;
}
const sampleCaption = (f) =>
  f.sheet ? '本轮拼图' : f.step === -1 ? '跨轮拼图' : '提示词 ' + (f.index + 1);
function sampleCard(f, i, a) {
  const label = a.compare ? stepLabel(f.step) : sampleCaption(f);
  const alt = label + ' · ' + (f.prompt || f.name);
  return `<button type="button" class="kgThumb" data-a="photo:open:${i}" title="${esc(alt)}" aria-label="放大 · ${esc(alt)}">
   <span class="kgFrame" data-thumb="${i}"><span>读取中…</span></span>
   <span class="kgCaption"><b>${esc(label)}</b><small>${f.seed != null ? '种子 ' + esc(f.seed) : f.width + ' × ' + f.height}</small></span>
   ${!a.compare && f.prompt ? `<span class="kgPrompt cut">${esc(f.prompt)}</span>` : ''}</button>`;
}
function sampleTools(a, row, rows) {
  const position = rows.indexOf(row);
  const available = rows.length > 1;
  const nav = (key, title, symbol, disabled) =>
    btn(
      'photo:' + key,
      '',
      symbol,
      'icon',
      `aria-label="${title}" title="${title}" ${disabled ? 'disabled' : ''}`,
    );
  const controls = !a.compare
    ? `<div class="kgPick">
    ${nav('prev', '上一轮', 'back', position >= rows.length - 1)}
    <select id="kgRound" aria-label="采样步数">${rows.map((r, i) => `<option value="${r.step}" ${r === row ? 'selected' : ''}>${stepLabel(r.step)}${!i ? ' · 最新' : ''}</option>`).join('')}</select>
    ${nav('next', '下一轮', 'next', position <= 0)}</div>`
    : `<select id="kgCompare" aria-label="选择要对比的提示词">${[
        ...new Map(rows.flatMap((r) => r.files).map((f) => [f.index, f])).values(),
      ]
        .sort((x, y) => x.index - y.index)
        .map(
          (f) =>
            `<option value="${f.index}" ${f.index === a.prompt ? 'selected' : ''}>${sampleCaption(f)}${f.prompt ? ' · ' + esc(f.prompt.slice(0, 65)) : ''}</option>`,
        )
        .join('')}</select>`;
  return `<div class="kgTools">
    <div class="tabs">${btn('photo:round', '按轮查看', '', a.compare ? '' : 'active')}${btn('photo:compare', '同提示词对比', '', a.compare ? 'active' : '', available ? '' : 'disabled title="有两轮采样后可以对比"')}</div>
    ${controls}
    ${!a.follow && a.active ? btn('photo:latest', '跟随最新', '', 'link') : ''}
    <span class="grow"></span>${row.sheet && !a.compare ? btn('photo:sheet', '本轮拼图', 'layers', 'link') : ''}
    ${a.index.grid ? btn('photo:grid', '总拼图', 'studio', 'link') : ''}
   </div>`;
}
function paintAlbum(a) {
  const host = $('#kgGallery');
  if (!host || album !== a || host.dataset.run !== a.path) return;
  const rows = a.index?.rounds || [],
    row = rows.find((f) => f.step === a.selected) || rows[0];
  const items = albumItems(a);
  a.offset = Math.max(
    0,
    Math.min(a.offset, Math.floor((items.length - 1) / contactSize) * contactSize),
  );
  const visible = items.slice(a.offset, a.offset + contactSize);
  const timing = sampleTiming(a);
  const revision = JSON.stringify([
    a.path,
    a.active,
    !!a.stamp,
    rows.length,
    a.index?.count,
    a.index?.grid?.rev,
    a.selected,
    a.compare,
    a.prompt,
    a.offset,
    a.follow,
    a.error,
    !!a.index,
    row?.sheet?.rev,
    visible.map((f) => [imageId(f), f.prompt, f.seed]),
  ]);
  if (a.rendered === revision && host.childElementCount) {
    const el = host.querySelector('.kgTiming');
    if (el && el.textContent !== timing) el.textContent = timing;
    return;
  }
  a.rendered = revision;
  const folders = a.path && (a.stamp || rows.length || a.job.samples?.length);
  const tools = `<div class="row">${folders ? btn('photo:folder', '打开文件夹', 'folder', 'link') : ''}${a.path ? ib('photo:refresh', 'refresh', '重新读取采样图') : ''}</div>`;
  const count = rows.length
    ? `<small>${guideCount(rows.length)} 轮 · ${guideCount(a.index.count)} 张</small>`
    : '';
  const header = `<div class="kgHead"><h2>${icon('studio')}采样图 ${count}</h2>${tools}</div>
   <div class="kgTiming">${esc(timing)}</div>`;
  if (!row) {
    const helper =
      a.error ||
      (!a.index && a.path
        ? '正在读取采样目录…'
        : a.active || a.job.state === 'paused'
          ? a.job.guide?.sampling?.every || a.job.sampling?.every
            ? '图片写入后会自动显示在这里。'
            : '下次可在「采样与导出」开启。'
          : a.job.guide?.sampling?.every
            ? '当前目录没有可预览的采样图。检查采样日志或原始文件。'
            : '');
    host.innerHTML = header + (helper ? `<div class="kgHelp">${esc(helper)}</div>` : '');
    return;
  }
  const pages = Math.ceil(items.length / contactSize);
  const page = Math.floor(a.offset / contactSize) + 1;
  const paging =
    pages > 1
      ? `<div class="kgPager">${btn('photo:pback', '上一页', 'back', 'btn', page <= 1 ? 'disabled' : '')}
    <small>${page} / ${pages}</small>${btn('photo:pnext', '下一页', 'next', 'btn', page === pages ? 'disabled' : '')}</div>`
      : '';
  const changed =
    a.compare && items.some((f) => f.prompt !== items[0]?.prompt || f.seed !== items[0]?.seed);
  host.innerHTML =
    header +
    sampleTools(a, row, rows) +
    (changed
      ? `<div class="kgHelp caution">同一编号的提示词或种子在不同轮次有变化。点击图片可检查详情。</div>`
      : '') +
    `<div class="kgPhotos" style="--cols:${Math.min(4, Math.max(1, visible.length))}">${visible.map((f, i) => sampleCard(f, i + a.offset, a)).join('')}</div>` +
    paging +
    (a.index.truncated
      ? '<div class="kgHelp">仅列出最近部分轮次，完整文件可在目录查看。</div>'
      : '') +
    (a.error ? `<div class="kgHelp caution">${esc(a.error)}</div>` : '');
  fillFrames(a);
}
function imageStore(a, key, src) {
  if (!src?.startsWith('data:image/jpeg;base64,')) return;
  a.cache.set(key, src);
  const cap = key.endsWith('/true') ? 2 : 40;
  const keys = [...a.cache.keys()].filter((k) => k.endsWith('/true') === key.endsWith('/true'));
  while (keys.length > cap) a.cache.delete(keys.shift());
}
function fillFrames(a) {
  if (album !== a || !$('#kgGallery')) return;
  const items = albumItems(a);
  const missing = [];
  for (const el of all('#kgGallery [data-thumb]')) {
    const f = items[+el.dataset.thumb];
    if (!f) continue;
    const id = imageId(f),
      src = a.cache.get(id);
    if (src) {
      if (el.querySelector('img')) continue;
      const img = new Image();
      img.alt = f.prompt || sampleCaption(f);
      img.decoding = 'async';
      img.src = src;
      el.replaceChildren(img);
    } else if (a.failed.has(id)) el.textContent = '图片未就绪 · 点此重试';
    else if (!a.loading.has(id)) missing.push(f);
  }
  if (missing.length) readThumbs(a, missing);
}
async function readThumbs(a, files) {
  const keys = files.map((f) => imageId(f));
  keys.forEach((id) => a.loading.add(id));
  try {
    const common = files.every((f) => f.step === files[0].step);
    const args = common
      ? { step: files[0].step, names: files.map((f) => f.name) }
      : { strip: files.map(({ step, name }) => ({ step, name })) };
    const results = await rpc('sampleImages', { path: a.path, watch: !!a.job?.external, ...args });
    for (const group of common ? [results] : results) {
      for (const f of group.images) imageStore(a, imageId({ ...f, step: group.step }), f.src);
    }
  } catch (e) {
    if (album === a && page === 'screen') toast('读取采样预览失败。' + e.message);
  } finally {
    for (const id of keys) {
      a.loading.delete(id);
      if (!a.cache.has(id)) a.failed.add(id);
    }
    if (keys.some((k) => a.failed.has(k)) && a.active) retryAlbum(a);
    fillFrames(a);
  }
}

function chooseRound(a, i) {
  const rows = a.index?.rounds || [];
  const row = rows[i];
  if (!row) return;
  a.selected = row.step;
  a.follow = i === 0;
  a.offset = 0;
  a.compare = false;
  paintAlbum(a);
}
function viewerNav(a, delta) {
  const v = a.overlay;
  if (v && v.files[v.cursor + delta]) showViewer(a, v.files, v.cursor + delta);
}
async function showViewer(a, files, cursor) {
  const f = files[cursor];
  if (!f || a !== album) return;
  let d = $('#kgViewer');
  if (!d) {
    d = document.createElement('dialog');
    d.id = 'kgViewer';
    d.setAttribute('aria-label', '查看采样大图');
    document.body.append(d);
    d.addEventListener('keydown', (e) => {
      if (!album?.overlay) return;
      if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
        e.preventDefault();
        viewerNav(album, e.key === 'ArrowLeft' ? -1 : 1);
      }
    });
    d.addEventListener('click', (e) => {
      if (e.target === d) d.close();
    });
  }
  const frame = { files, cursor };
  a.overlay = frame;
  const id = imageId(f, true);
  const title = stepLabel(f.step) + (f.step === -1 ? '' : ' · ' + sampleCaption(f));
  const head = `<div class="kgHead"><h2>${esc(title)}</h2><div class="row">
   ${files.length > 1 ? `<small>${cursor + 1} / ${files.length}</small>` : ''}
   ${f.index != null && a.index.rounds.length > 1 && !a.compare ? btn('photo:similar', '跨轮对比', 'layers', 'link') : ''}
   ${btn('photo:zoom', '放大', 'search', 'btn') + ib('photo:close', 'exit', '关闭大图')}</div></div>`;
  const previous = btn(
    'photo:left',
    '',
    'back',
    'kgNav',
    `aria-label="上一张" ${cursor ? '' : 'disabled'}`,
  );
  const next = btn(
    'photo:right',
    '',
    'next',
    'kgNav',
    `aria-label="下一张" ${files[cursor + 1] ? '' : 'disabled'}`,
  );
  d.innerHTML = `<div class="kgViewBody">${head}<div class="kgCanvas">
     ${files.length > 1 ? previous : ''}
     <div id="kgImage"><span>正在读取大图…</span></div>
     ${files.length > 1 ? next : ''}
     </div><div class="kgMeta">
     <div>${f.width} × ${f.height}${f.seed != null ? '　·　种子 ' + esc(f.seed) : ''}${files.length > 1 ? '　·　← → 切换' : ''}</div>
     ${f.prompt ? `<p>${esc(f.prompt)}</p>` : ''}</div></div>`;
  d.onclose = () => {
    a.overlay = null;
    d.replaceChildren();
  };
  if (!d.open) d.showModal();
  d.querySelector('[data-a="photo:close"]').focus({ preventScroll: true });
  const showSrc = (src) => {
    if (a.overlay !== frame || !d.open) return;
    const el = $('#kgImage'),
      img = new Image();
    img.src = src;
    img.alt = title;
    img.dataset.a = 'photo:zoom';
    img.draggable = false;
    el.replaceChildren(img);
  };
  const small = a.cache.get(imageId(f));
  if (small) showSrc(small);
  try {
    if (!a.cache.has(id)) {
      const data = await rpc('sampleImages', {
        path: a.path,
        watch: !!a.job?.external,
        step: f.step,
        names: [f.name],
        large: true,
      });
      const hit = data.images[0];
      if (hit && hit.rev === f.rev) imageStore(a, id, hit.src);
    }
    if (a.overlay !== frame || !d.open) return;
    const src = a.cache.get(id);
    if (!src) throw Error('文件正在写入、已变化或已移走，请刷新重试。');
    showSrc(src);
  } catch (e) {
    if (a.overlay === frame && d.open) $('#kgImage').textContent = e.message;
  }
}
function sampleAction(aKey) {
  const a = album;
  if (!a) return;
  const [, key, num] = aKey.split(':');
  const rows = a.index?.rounds || [];
  const at = rows.findIndex((r) => r.step === a.selected);
  const items = albumItems(a);
  switch (key) {
    case 'refresh':
      a.rendered = null;
      a.failed.clear();
      a.retries = 0;
      return sampleScan(a);
    case 'folder':
      if (a.path) return rpc('open', { path: a.path + '\\samples' });
      return;
    case 'open':
      if (!items[+num]) return;
      if (a.failed.has(imageId(items[+num]))) return sampleAction('photo:refresh');
      return showViewer(a, items, +num);
    case 'grid':
      if (a.index?.grid) return showViewer(a, [{ ...a.index.grid, step: -1 }], 0);
      return;
    case 'sheet':
      if (rows[at]?.sheet)
        return showViewer(a, [{ ...rows[at].sheet, step: a.selected, sheet: true }], 0);
      return;
    case 'left':
      return viewerNav(a, -1);
    case 'right':
      return viewerNav(a, 1);
    case 'close':
      $('#kgViewer')?.close();
      return;
    case 'zoom': {
      const canvas = $('#kgImage');
      if (!canvas?.querySelector('img')) return;
      const zoomed = canvas.classList.toggle('zoomed');
      $('#kgViewer [data-a="photo:zoom"]').lastChild.textContent = zoomed ? '适应窗口' : '放大';
      if (zoomed) {
        canvas.scrollLeft = (canvas.scrollWidth - canvas.clientWidth) / 2;
        canvas.scrollTop = (canvas.scrollHeight - canvas.clientHeight) / 2;
      }
      return;
    }
    case 'latest':
      return chooseRound(a, 0);
    case 'prev':
      return chooseRound(a, at + 1);
    case 'next':
      return chooseRound(a, at - 1);
    case 'round':
      a.compare = false;
      a.offset = 0;
      break;
    case 'similar':
      a.prompt = a.overlay.files[a.overlay.cursor].index;
      $('#kgViewer')?.close();
      a.offset = 0;
      a.compare = true;
      break;
    case 'compare':
      if (!items.some((f) => f.index === a.prompt)) a.prompt = items[0]?.index || 0;
      a.offset = 0;
      a.compare = true;
      break;
    case 'pback':
      a.offset -= contactSize;
      break;
    case 'pnext':
      a.offset += contactSize;
      break;
    default:
      return;
  }
  paintAlbum(a);
}
document.addEventListener('change', (e) => {
  if (!album) return;
  if (e.target.id === 'kgRound')
    chooseRound(
      album,
      album.index.rounds.findIndex((r) => r.step === +e.target.value),
    );
  if (e.target.id === 'kgCompare') {
    album.prompt = +e.target.value;
    album.offset = 0;
    paintAlbum(album);
  }
});
