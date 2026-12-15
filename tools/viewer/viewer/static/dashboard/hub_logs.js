import { $, esc, fmtCompact, setMarkup, shellQuote, timeLabel, titleFor } from './utils.js';
import { fetchJson } from '../shared/api.js';
import { copyText, hub, ui } from './state.js';

function retryKey(r) {
  return r.job_id || String(r.index);
}

function isRetryCandidate(r) {
  return Boolean(
    r && (
      r.accepted === false ||
      r.classification === 'invalid' ||
      (r.state === 'completed' && r.success === false) ||
      ['blocked', 'interrupted', 'needs_review'].includes(r.state)
    ),
  );
}

function updateLogBadge(bid, batch) {
  const logBadge = $('monLogBadge');
  if (!logBadge) return;
  const baseBid = String(bid || '').replace(/-raw$/, '');
  const cachedCount = hub.logCounts.get(bid) ?? hub.logCounts.get(baseBid);
  if (cachedCount != null) {
    logBadge.textContent = cachedCount ? `(${cachedCount})` : '';
  } else {
    logBadge.textContent = batch?.has_logs ? '(•)' : '';
  }
}

export function renderMonitorMeta() {
  const bid = ui.batchId;
  const baseBid = String(bid || '').replace(/-raw$/, '');
  const b = ui.batches.find((x) => x.id === baseBid);
  const readonlyMode = ui.controlMode === 'strict_readonly' || String(bid || '').endsWith('-raw');

  const pinBtn = $('monitorPinBtn');
  const tagEl = $('monitorTagBadge');
  const editBtn = $('monitorEditMetaBtn');
  const noteEl = $('monitorNoteLine');

  if (!b) {
    if (pinBtn) pinBtn.hidden = true;
    if (tagEl) tagEl.hidden = true;
    if (editBtn) editBtn.hidden = true;
    if (noteEl) noteEl.hidden = true;
    return;
  }

  if (pinBtn) {
    pinBtn.hidden = readonlyMode;
    pinBtn.textContent = b.pinned ? '★' : '☆';
    pinBtn.classList.toggle('pinned', Boolean(b.pinned));
    pinBtn.title = b.pinned ? 'Unpin experiment' : 'Pin experiment to top of Hub';
  }
  if (tagEl) {
    tagEl.textContent = b.tag || '';
    tagEl.hidden = !b.tag;
  }
  if (editBtn) editBtn.hidden = readonlyMode;
  if (noteEl) {
    noteEl.textContent = b.note || '';
    noteEl.hidden = !b.note;
  }

  updateLogBadge(bid, b);
  const runs = ui.data?.runs || [];
  const badCnt = runs.filter(isRetryCandidate).length;
  const retryBadge = $('monRetryBadge');
  if (retryBadge) retryBadge.textContent = badCnt ? `(${badCnt})` : '';
}

export function setMonitorSub(subName) {
  if (!['tasks', 'config', 'logs', 'retry'].includes(subName)) subName = 'tasks';
  hub.monSub = subName;
  document.querySelectorAll('#monitorSubTabs [data-mon-sub]').forEach((btn) => {
    const active = btn.dataset.monSub === subName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  for (const s of ['tasks', 'config', 'logs', 'retry']) {
    const el = $('monSub-' + s);
    if (el) el.hidden = s !== subName;
  }
  if (subName === 'config') loadAndRenderConfig();
  else if (subName === 'logs') loadAndRenderLogs(true);
  else if (subName === 'retry') renderRetryBuilder();
}

export async function loadAndRenderConfig() {
  const bid = ui.batchId;
  if (!bid) return;
  const body = $('configYamlBody');
  const meta = $('configSourceMeta');
  let cfg = hub.configCache.get(bid);
  if (!cfg) {
    body.textContent = 'Loading config snapshot…';
    try {
      cfg = await fetchJson(`/api/batches/${encodeURIComponent(bid)}/config`, { cache: 'no-store', timeoutMs: 15000 });
      hub.configCache.set(bid, cfg);
    } catch (e) {
      body.textContent = `Could not load config: ${e.message}`;
      return;
    }
  }
  meta.textContent = cfg.source
    ? `Source: ${cfg.source}${cfg.config_files?.length ? ` · ${cfg.config_files.length} frozen YAML files` : ''}`
    : 'No config snapshot';
  const q = hub.configSearch.trim().toLowerCase();
  const lines = String(cfg.yaml_text || '').split('\n');
  const filtered = q ? lines.filter((ln) => ln.toLowerCase().includes(q)) : lines;
  body.textContent = filtered.join('\n') || '# No matching lines';
}

function formatLogHtml(content) {
  if (!content) return '<div class="empty-box">Log file is empty or no lines match filter.</div>';
  return content
    .split('\n')
    .map((line) => {
      const low = line.toLowerCase();
      let cls = 'log-line';
      if (low.includes('error') || low.includes('traceback') || low.includes('exception') || low.includes('failed') || low.includes('429')) {
        cls += ' log-err';
      } else if (low.includes('warn') || low.includes('retry') || low.includes('timeout')) {
        cls += ' log-warn';
      } else if (low.includes('success') || low.includes('passed') || low.includes('completed')) {
        cls += ' log-ok';
      }
      return `<div class="${cls}">${esc(line)}</div>`;
    })
    .join('');
}

export async function loadAndRenderLogs(refreshList = false) {
  const bid = ui.batchId;
  if (!bid) return;
  const viewer = $('logViewerBody');
  const sel = $('logFileSelect');

  if (refreshList || hub.logBatchId !== bid) {
    hub.logBatchId = bid;
    try {
      const data = await fetchJson(`/api/batches/${encodeURIComponent(bid)}/logs`, { cache: 'no-store', timeoutMs: 15000 });
      hub.logFiles = data.files || [];
      hub.logCounts.set(bid, hub.logFiles.length);
      updateLogBadge(bid, ui.batches.find((x) => x.id === String(bid).replace(/-raw$/, '')));
      if (!hub.logFiles.some((f) => f.id === hub.selectedLogFile)) {
        hub.selectedLogFile = hub.logFiles[0]?.id || '';
      }
      sel.innerHTML = hub.logFiles.length
        ? hub.logFiles
            .map((f) => `<option value="${esc(f.id)}" ${f.id === hub.selectedLogFile ? 'selected' : ''}>${esc(f.label)} (${fmtCompact(f.size_bytes)}B)</option>`)
            .join('')
        : '<option value="">No log files found</option>';
    } catch (e) {
      viewer.innerHTML = `<div class="empty-box">Could not list logs: ${esc(e.message)}</div>`;
      return;
    }
  }

  if (!hub.selectedLogFile) {
    $('logFileMeta').textContent = 'No log files in this run yet';
    viewer.innerHTML = '<div class="empty-box">No log files found yet for this experiment.</div>';
    return;
  }

  try {
    const qs = new URLSearchParams({
      file: hub.selectedLogFile,
      tail: String(hub.logTail),
      q: hub.logQuery,
    });
    const payload = await fetchJson(`/api/batches/${encodeURIComponent(bid)}/logs/content?${qs}`, {
      cache: 'no-store',
      timeoutMs: 15000,
    });
    hub.logLastContent = payload.content || '';
    $('logFileMeta').textContent = `${payload.returned_lines}/${payload.total_lines} lines · ${fmtCompact(payload.size_bytes)}B · Updated ${timeLabel(payload.mtime)}`;
    const html = formatLogHtml(payload.content);
    if (viewer._logHtml !== html) {
      viewer.innerHTML = html;
      viewer._logHtml = html;
      if (hub.logAutoTail) viewer.scrollTop = viewer.scrollHeight;
    }
  } catch (e) {
    viewer.innerHTML = `<div class="empty-box">Could not read log: ${esc(e.message)}</div>`;
  }
}

export function renderRetryBuilder() {
  const d = ui.data;
  const host = $('retryBuilderBody');
  if (!host || !d) return;
  const runs = d.runs || [];
  const badRuns = runs.filter(isRetryCandidate);

  if (hub.retryBatchId !== ui.batchId) {
    hub.retryBatchId = ui.batchId;
    const infraRuns = badRuns.filter(
      (r) => r.accepted === false || r.classification === 'invalid' || ['blocked', 'interrupted', 'needs_review'].includes(r.state),
    );
    hub.retrySelected = new Set((infraRuns.length ? infraRuns : badRuns).map(retryKey));
  }

  if (!badRuns.length) {
    setMarkup(host, '<div class="empty-box">All completed tasks in this run passed — no failed or invalid tasks to retry.</div>');
    return;
  }

  const selectedRuns = badRuns.filter((r) => hub.retrySelected.has(retryKey(r)));
  const selectedTasks = [...new Set(selectedRuns.map((r) => r.task))];
  const retryName = `${d.batch_name.replace(/_\d{8}T\d{6}Z$/, '')}_retry`;
  const taskListYaml = selectedTasks.map((t) => `  - ${t}`).join('\n');
  const specYaml = `# Save as configs/tasksets/custom/${retryName}.yaml\nname: ${retryName}\nbenchmark: ${d.baseline?.includes('libero') ? 'libero' : 'eval'}\ntasks:\n${taskListYaml || '  # select tasks above'}`;
  const qBatch = shellQuote(d.batch_name);
  let dynResumeLines = '';
  if (d.scheduler === 'dynamic_worklist') {
    const blockedIds = selectedRuns.filter((r) => (r.job_state === 'BLOCKED' || r.state === 'blocked') && r.job_id).map((r) => r.job_id);
    const budgetIds = selectedRuns
      .filter((r) => (r.job_state === 'EXHAUSTED_INVALID' || r.job_state === 'INTERRUPTED' || r.state === 'interrupted' || r.accepted === false) && r.job_id)
      .map((r) => r.job_id);
    if (blockedIds.length) {
      dynResumeLines += `# 2a) Unblock & retry blocked dynamic_worklist jobs in place\n./exp resume ${qBatch} --jobs ${shellQuote(blockedIds.join(','))} --retry-blocked --bg\n`;
    }
    if (budgetIds.length) {
      dynResumeLines += `# 2b) Resume interrupted / exhausted-invalid dynamic_worklist jobs with +1 attempt budget\n./exp resume ${qBatch} --jobs ${shellQuote(budgetIds.join(','))} --add-attempts 1 --bg\n`;
    }
  }
  const cmdLaunch = `# 1) Inspect failure logs & preflight model\n./exp logs ${qBatch} -n 80\n${dynResumeLines}# 2) Run fresh retry experiment for selected tasks (auto-discovered by Online Dashboard)\n./exp launch configs/experiments/<your_retry_recipe>.yaml --bg --no-dashboard\n# 3) Compare main run vs retry run\n./exp compare ${qBatch} <retry_run_id>`;

  const itemsHtml = badRuns
    .map((r) => {
      const key = retryKey(r);
      const isInv = r.accepted === false || r.classification === 'invalid';
      const isBlocked = r.state === 'blocked' || r.job_state === 'BLOCKED';
      const isInt = r.state === 'interrupted' || r.job_state === 'INTERRUPTED';
      const isRev = r.state === 'needs_review' || r.job_state === 'NEEDS_REVIEW';
      const badgeCls = isInv ? 'invalid' : isBlocked || isInt || isRev ? 'unknown' : 'failure';
      const badgeLbl = isInv ? 'Invalid' : isBlocked ? 'Blocked' : isInt ? 'Interrupted' : isRev ? 'Needs review' : 'Failed';
      const checked = hub.retrySelected.has(key);
      const displayId = r.job_id && r.job_id !== r.task ? `${r.task} (${r.job_id})` : r.task;
      return `<label class="retry-task-item">
        <input type="checkbox" data-retry-key="${esc(key)}" ${checked ? 'checked' : ''}>
        <span class="status-badge ${badgeCls}">${esc(badgeLbl)}</span>
        <strong class="mono">${esc(displayId)}</strong>
        <span class="muted">${esc(titleFor(r))}</span>
        ${r.error ? `<small class="retry-err mono">${esc(String(r.error).slice(0, 90))}</small>` : ''}
      </label>`;
    })
    .join('');

  setMarkup(host, `
    <div class="retry-grid">
      <div>
        <div class="retry-sec-title">Select jobs to rerun (${selectedRuns.length}/${badRuns.length} selected)</div>
        <div class="retry-task-list">${itemsHtml}</div>
      </div>
      <div class="retry-cmd-col">
        <div class="retry-cmd-box">
          <div class="retry-cmd-head">
            <span>Selected Taskset Snippet (${selectedTasks.length} unique tasks)</span>
            <button type="button" class="btn btn-secondary btn-xs" data-copy-text="${esc(specYaml)}">Copy YAML</button>
          </div>
          <pre class="code-block">${esc(specYaml)}</pre>
        </div>
        <div class="retry-cmd-box">
          <div class="retry-cmd-head">
            <span>Recommended Terminal Workflow</span>
            <button type="button" class="btn btn-primary btn-xs" data-copy-text="${esc(cmdLaunch)}">Copy commands</button>
          </div>
          <pre class="code-block">${esc(cmdLaunch)}</pre>
        </div>
      </div>
    </div>
  `);
}

export function bindMonitorSubEvents({ saveMetaPatch, openMetaDialog }) {
  $('monitorPinBtn')?.addEventListener('click', () => {
    const baseBid = String(ui.batchId || '').replace(/-raw$/, '');
    const b = ui.batches.find((x) => x.id === baseBid);
    if (b) saveMetaPatch(baseBid, { pinned: !b.pinned }, renderMonitorMeta);
  });
  $('monitorEditMetaBtn')?.addEventListener('click', () => openMetaDialog(ui.batchId));
  $('monitorSubTabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-mon-sub]');
    if (btn) setMonitorSub(btn.dataset.monSub);
  });

  $('configSearch')?.addEventListener('input', (e) => { hub.configSearch = e.target.value; loadAndRenderConfig(); });
  $('copyConfigBtn')?.addEventListener('click', () => copyText($('configYamlBody')?.textContent || '', 'Config YAML copied'));

  $('logFileSelect')?.addEventListener('change', (e) => { hub.selectedLogFile = e.target.value; loadAndRenderLogs(false); });
  $('logTailSelect')?.addEventListener('change', (e) => { hub.logTail = Number(e.target.value); loadAndRenderLogs(false); });
  $('logFilterInput')?.addEventListener('input', (e) => { hub.logQuery = e.target.value; loadAndRenderLogs(false); });
  $('logRefreshBtn')?.addEventListener('click', () => loadAndRenderLogs(true));
  $('logAutoTailBtn')?.addEventListener('click', () => {
    hub.logAutoTail = !hub.logAutoTail;
    const btn = $('logAutoTailBtn');
    btn.classList.toggle('active', hub.logAutoTail);
    btn.setAttribute('aria-pressed', String(hub.logAutoTail));
    if (hub.logAutoTail) loadAndRenderLogs(false);
  });
  $('copyLogBtn')?.addEventListener('click', () => copyText(hub.logLastContent, 'Log output copied'));

  $('retryBuilderBody')?.addEventListener('change', (e) => {
    const chk = e.target.closest('[data-retry-key]');
    if (!chk) return;
    if (chk.checked) hub.retrySelected.add(chk.dataset.retryKey);
    else hub.retrySelected.delete(chk.dataset.retryKey);
    renderRetryBuilder();
  });
  $('retrySelectInvalidBtn')?.addEventListener('click', () => {
    const runs = ui.data?.runs || [];
    hub.retrySelected = new Set(
      runs
        .filter((r) => r.accepted === false || r.classification === 'invalid' || ['blocked', 'interrupted', 'needs_review'].includes(r.state))
        .map(retryKey),
    );
    renderRetryBuilder();
  });
  $('retrySelectAllBadBtn')?.addEventListener('click', () => {
    const runs = ui.data?.runs || [];
    hub.retrySelected = new Set(runs.filter(isRetryCandidate).map(retryKey));
    renderRetryBuilder();
  });
}
