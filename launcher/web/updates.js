'use strict';
const releaseState = {
  version: '2.3.0',
  repository: '',
  draft: '',
  previous: '',
  busy: '',
  result: null,
  error: '',
  message: '',
  installed: '',
  supported: false,
  publisher: '',
  auto: localStorage.getItem('kohaku.checkOnLaunch') !== 'off',
  generation: 0,
};
const workVersion = () => releaseState.version;
function releaseBoot(data) {
  if (!data || !data.version) return;
  const s = releaseState;
  if (!s.supported || s.draft === s.repository) s.draft = data.repository;
  s.version = data.version;
  s.repository = data.repository;
  s.publisher = data.publisher || '';
  s.previous = data.previous;
  s.interrupted = !!data.interrupted;
  s.supported = true;
}
function updateBadge() {
  const s = releaseState;
  return s.result?.available && !s.installed && !s.interrupted && s.repository === s.draft
    ? btn('nav:gear', '新版 v' + s.result.version, 'down', 'updateBadge')
    : '';
}
function refreshBadge() {
  const host = $('#workbenchBadge');
  if (host) host.innerHTML = updateBadge();
}
async function checkOnLaunch() {
  const s = releaseState;
  if (!s.supported || !s.repository || !s.auto || s.interrupted || s.installed || job || s.busy ||
    s.repository !== s.draft || s.result || s.message || s.error) return;
  const key = ++s.generation, repository = s.repository;
  try {
    const result = await rpc('workbenchNotice', { repository });
    if (!s.auto || s.generation !== key || repository !== s.repository || s.draft !== repository ||
        s.busy || s.installed || !result?.available) return;
    s.result = result;
    refreshBadge();
    if (document.activeElement?.id !== 'releaseRepo') refreshRelease();
  } catch {
    // An offline launch stays usable. Manual checks display errors.
  }
}
function fileSize(bytes) {
  return bytes >= 1024 * 1024
    ? fmt(bytes / 1048576, 2) + ' MiB'
    : bytes >= 1024
      ? fmt(bytes / 1024, 1) + ' KiB'
      : bytes + ' B';
}
function releaseCard() {
  const s = releaseState,
    r = s.result,
    dirty = s.draft !== s.repository;
  const active = !!job || !!s.busy || !!s.installed;
  const button = (key, text, glyph, style, disabled) =>
    btn('release:' + key, text, glyph, style, disabled || active ? 'disabled' : '');
  if (s.interrupted && !s.installed)
    return `<section class="box pad workRelease" id="workRelease">
    <div class="spread"><h2>上次更新未完成</h2>${button('recover', '恢复原文件', 'back', 'primary')}</div>
    ${note(s.error || s.busy || '恢复到此次更新前的版本，然后重新打开启动器。', true)}</section>`;
  const preview = r?.available
    ? `<div class="workNew"><div class="spread wrap">
    <strong>发现 v${esc(r.version)} · ${r.count} 个文件 · ${esc(fileSize(r.bytes))}</strong>
    ${button('install', '一键更新', 'down', 'primary', dirty)}</div>
    ${r.notes ? `<div class="workNotes">${esc(r.notes)}</div>` : ''}</div>`
    : '';
  return `<section class="box pad workRelease" id="workRelease">
    <div class="spread"><h2>版本更新</h2>${pill(s.installed ? '等待重启' : s.repository ? 'GitHub Releases' : '未设置仓库', 'gray')}</div>
    ${
      !s.supported
        ? '<p>更新组件未就绪，请在「安装与修复」里核对启动器文件。</p>'
        : `
    <div class="spread wrap kmChannel"><div><b>${esc(s.repository || '未启用更新')}</b>
      <p>${s.repository ? '只更新工作台文件，保留模型、训练记录和本地环境。' : '可在下方恢复默认发布仓库。'}</p></div>
      ${button('check', '检查更新', 'refresh', 'primary', dirty || !s.repository)}
    </div>
    <div class="spread wrap kmAutoLine">
    <button type="button" class="kmAuto" data-a="release:auto" role="switch" aria-checked="${s.auto && !!s.repository}" ${active || !s.repository ? 'disabled' : ''}>
      <i></i>启动时检查更新</button><small>${job ? '任务结束后可以安装。' : '发现新版本会提示你，确认后再安装。'}</small>
      ${s.previous ? button('rollback', '还原 v' + s.previous, 'back', 'link', dirty) : ''}</div>
    <div id="releaseResult" aria-live="polite">${s.busy || s.error || s.message ? note(s.busy || s.error || s.message, !!s.error) : ''}${preview}</div>
    <details class="workExtra" id="customRelease" ${dirty || !s.repository ? 'open' : ''}>
      <summary>更改更新来源</summary><div class="row workSource"><label class="field grow">GitHub 发布仓库
      <input id="releaseRepo" placeholder="用户名/仓库名 或 GitHub 仓库链接" value="${esc(s.draft)}" autocomplete="off" spellcheck="false" ${active ? 'disabled' : ''}></label>
      ${s.publisher ? button('reset', '恢复默认', 'back', 'btn', s.draft === s.publisher) : ''}
      ${button('save', '保存仓库', 'save', 'btn', !dirty)}
    </div>
    <small>仅填写你信任的仓库。留空并保存可以关闭更新。</small></details>`
    }
  </section>`;
}
function refreshRelease() {
  const card = $('#workRelease');
  if (card) card.outerHTML = releaseCard();
}
document.addEventListener('input', (event) => {
  if (event.target.id !== 'releaseRepo') return;
  const s = releaseState;
  s.draft = event.target.value;
  s.generation++;
  s.result = null;
  refreshBadge();
  s.error = s.message = '';
  $('#releaseResult').textContent = '';
  $('[data-a="release:save"]').disabled = s.draft === s.repository;
  $('[data-a="release:check"]').disabled = !s.repository || s.draft !== s.repository;
  const reset = $('[data-a="release:reset"]');
  if (reset) reset.disabled = s.draft === s.publisher;
  const rollback = $('[data-a="release:rollback"]');
  if (rollback) rollback.disabled = s.draft !== s.repository;
});
async function releaseAction(key) {
  const s = releaseState;
  if (job || s.busy || s.installed || !s.supported) return;
  s.generation++;
  if (key === 'auto') {
    s.auto = !s.auto;
    localStorage.setItem('kohaku.checkOnLaunch', s.auto ? 'on' : 'off');
    refreshRelease();
    if (s.auto) checkOnLaunch();
    return;
  }
  if (key === 'reset' && s.publisher) {
    const input = $('#releaseRepo');
    input.value = s.publisher;
    input.dispatchEvent(new Event('input', {bubbles:true}));
    if (s.draft === s.repository) return refreshRelease();
    key = 'save';
  }
  if (
    key === 'save' &&
    s.draft.trim() &&
    !(await ask(
      '信任这个发布仓库',
      s.draft.trim() + '\n\n更新包中的程序会在本机运行。请确认仓库由你或可信的发布者维护。',
      '信任并保存',
    ))
  )
    return;
  if (
    key === 'install' &&
    (!s.result?.available ||
      !(await ask(
        '安装工作台更新',
        s.repository +
          ' · v' +
          s.result.version +
          '\n下载 ' +
          s.result.count +
          ' 个文件，共 ' +
          fileSize(s.result.bytes) +
          '。将备份原文件。安装完成后请关闭并重新打开启动器。',
        '一键更新',
      )))
  )
    return;
  if (
    key === 'rollback' &&
    !(await ask('还原上一版', '将恢复到工作台 v' + s.previous + '。本地训练配置和模型会保留。', '还原'))
  )
    return;
  if (job || s.busy) return;
  s.error = s.message = '';
  s.busy = {
    save: '正在保存仓库…',
    check: '正在检查 GitHub 发布版…',
    install: '正在下载并校验，请保持启动器打开…',
    rollback: '正在还原上一版…',
    recover: '正在恢复工作台文件…',
  }[key];
  if (!s.busy) return;
  refreshRelease();
  try {
    const result = await rpc(
      'workbenchUpdate',
      {
        command: key,
        repository: key === 'save' ? s.draft : s.repository,
        ticket: s.result?.ticket || '',
      },
      (update) => {
        if (!update?.progress) return;
        s.busy = update.progress;
        const label = $('#releaseResult .note span');
        if (label) label.textContent = s.busy;
      },
    );
    s.result = null;
    if (result.recovered) {
      s.installed = result.version;
      s.message = '已恢复原文件，请关闭后重新打开启动器。';
    } else if (key === 'save') {
      s.draft = s.repository = result.repository;
      s.message = s.repository ? '已保存发布仓库，可以检查更新了。' : '已关闭更新。';
    } else if (key === 'check') {
      s.result = result;
      if (!result.available) s.message = '当前版本已是最新。';
    } else {
      s.installed = result.version;
      s.message = '已切换到 v' + result.version + '。请关闭并重新打开启动器后再使用。';
    }
  } catch (e) {
    s.error = e.message;
    s.result = null;
  } finally {
    s.busy = '';
    refreshBadge();
    refreshRelease();
  }
}
