import { icon, escapeHtml, safeCssToken, formatDate } from './lib.js';

function statusClass(status, isRunning) {
  if (isRunning || status === 'running') return 'info';
  if (status === 'completed' || status === 'finished') return 'success';
  if (status === 'blocked' || status === 'aborted') return 'failed';
  return 'warning';
}

function statusLabel(run) {
  if (run.is_running) {
    const active = run.stats?.running || 0;
    return active ? `RUNNING (${active})` : 'RUNNING';
  }
  return String(run.status || 'unknown').toUpperCase().replace(/_/g, ' ');
}

function formatPassRate(stats) {
  if (!stats) return '—';
  const { success = 0, valid = 0, planned = 0, running = 0 } = stats;
  if (valid > 0) {
    const pct = Math.round((success / valid) * 100);
    return `${success}/${valid} (${pct}%)${planned > valid ? ` · ${planned} plan` : ''}`;
  }
  if (running > 0) return `0/0 · ${running} running`;
  if (planned > 0) return `0/${planned}`;
  return '—';
}

function settingsChips(run) {
  const s = run.settings || {};
  const chips = [];
  if (s.model) chips.push(s.model);
  if (s.reasoning_effort) chips.push(`effort=${s.reasoning_effort}`);
  if (s.protocol && typeof s.protocol === 'string') chips.push(s.protocol);
  const ts = run.taskset || (typeof s.taskset === 'string' ? s.taskset : s.taskset?.name);
  if (ts) chips.push(ts);
  if (s.sdk_tools_mode) chips.push(s.sdk_tools_mode);
  if (s.context_policy) chips.push(`ctx=${s.context_policy}`);
  if (s.crop_zoom) chips.push('crop');
  if (s.image_size) chips.push(`${s.image_size}px`);
  if (s.repeats != null && Number(s.repeats) > 1) chips.push(`r${s.repeats}`);
  if (s.concurrency != null) chips.push(`c=${s.concurrency}`);
  if (s.oracle_assisted) chips.push('oracle');
  if (!chips.length) return '<span class="muted">—</span>';
  return `<div class="settings-chips">${chips.map((c) => `<span class="setting-chip">${escapeHtml(c)}</span>`).join('')}</div>`;
}

export function renderSelectedRunsPanel(study) {
  if (!study?.watch_mode) return '';
  const runs = study.selected_runs || [];
  if (!runs.length) {
    return `<section class="card selected-runs-card"><div class="card-header"><div class="card-title">${icon('layers')}Compared experiments</div><a class="button small" href="#/runs">Pick experiments →</a></div><div class="card-body"><p class="muted">No runs selected yet. Open the Experiments tab to pick running or completed runs to compare.</p></div></section>`;
  }
  const rows = runs.map((run) => {
    const canRemove = runs.length > 1;
    const noteHtml = run.note
      ? `<div class="run-note-text">${escapeHtml(run.note)}</div>`
      : `<button class="link-button muted" data-action="edit-run-meta" data-run-id="${escapeHtml(run.id)}">+ Add comment / settings note</button>`;
    return `<tr>
      <td>
        <div class="run-title-row">
          <span class="arm-dot ${safeCssToken(run.id)}"></span>
          <strong class="mono run-id-label">${escapeHtml(run.name)}</strong>
          ${run.tag ? `<span class="run-tag-pill">${escapeHtml(run.tag)}</span>` : ''}
          ${run.pinned ? '<span class="run-pin-pill" title="Pinned">PIN</span>' : ''}
        </div>
        <div class="run-sub-meta">${escapeHtml(run.benchmark || '')}${run.description ? ` · ${escapeHtml(run.description)}` : ''}</div>
      </td>
      <td class="mono nowrap">${escapeHtml(formatDate(run.started_at))}</td>
      <td><span class="status-badge ${statusClass(run.status, run.is_running)}">${escapeHtml(statusLabel(run))}</span></td>
      <td>${settingsChips(run)}</td>
      <td class="mono nowrap">${escapeHtml(formatPassRate(run.stats))}</td>
      <td class="run-note-cell">${noteHtml}</td>
      <td class="nowrap">
        <button class="button small ghost" data-action="edit-run-meta" data-run-id="${escapeHtml(run.id)}" title="Edit comment & tag">Comment</button>
        ${canRemove ? `<button class="button small ghost" data-action="remove-selected-run" data-run-id="${escapeHtml(run.id)}" title="Remove from comparison">×</button>` : ''}
      </td>
    </tr>`;
  }).join('');

  return `<section class="card selected-runs-card">
    <div class="card-header">
      <div class="card-title">${icon('layers')}Compared experiments · Settings &amp; Comments <span class="card-meta mono">(${runs.length} selected · ${escapeHtml(study.running_runs_count || 0)} running / ${escapeHtml(study.available_runs_count || runs.length)} total)</span></div>
      <div class="card-actions">
        <a class="button small" href="#/runs">+ Add / Switch runs</a>
      </div>
    </div>
    <div class="table-wrap">
      <table class="runs-table">
        <thead><tr><th>Experiment</th><th>Started</th><th>Status</th><th>Settings</th><th>Result</th><th>Comment / Follow-up</th><th>Actions</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  </section>`;
}

function runTaskset(run) {
  if (typeof run?.taskset === 'string' && run.taskset) return run.taskset;
  const s = run?.settings?.taskset;
  if (typeof s === 'string' && s) return s;
  if (s && typeof s === 'object' && typeof s.name === 'string') return s.name;
  return '';
}

export function filterRunsCatalog(runs, filters) {
  const q = String(filters.search || '').trim().toLowerCase();
  return (runs || []).filter((run) => {
    if (!filters.showArchived && run.archived_ui) return false;
    if (filters.benchmark !== 'all' && run.benchmark !== filters.benchmark) return false;
    if (filters.taskset && filters.taskset !== 'all' && runTaskset(run) !== filters.taskset) return false;
    if (filters.model && filters.model !== 'all' && (run.settings?.model || '') !== filters.model) return false;
    if (filters.status === 'running' && !run.is_running) return false;
    if (filters.status === 'pinned' && !run.pinned) return false;
    if (filters.status === 'commented' && !run.note && !run.tag) return false;
    if (q) {
      const hay = [
        run.name, run.benchmark, runTaskset(run), run.tag, run.note, run.description, run.settings_summary, run.status, run.settings?.model, run.settings?.protocol,
      ].join(' ').toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

export function renderRunsView(runs, selectedRunIds, filters, metaInfo = {}) {
  const selectedSet = new Set(selectedRunIds || []);
  const benchmarks = [...new Set((runs || []).map((r) => r.benchmark).filter(Boolean))].sort();
  const benchScoped = filters.benchmark && filters.benchmark !== 'all'
    ? (runs || []).filter((r) => r.benchmark === filters.benchmark)
    : (runs || []);
  const tasksets = [...new Set(benchScoped.map(runTaskset).filter(Boolean))].sort();
  const models = [...new Set(benchScoped.map((r) => r.settings?.model).filter(Boolean))].sort();
  const visible = filterRunsCatalog(runs, filters);
  const runningCount = (runs || []).filter((r) => r.is_running).length;
  const pinnedCount = (runs || []).filter((r) => r.pinned).length;
  const commentedCount = (runs || []).filter((r) => r.note || r.tag).length;

  const selectedChips = (selectedRunIds || []).map((id) => {
    const r = (runs || []).find((x) => x.id === id);
    const label = r ? r.name : id;
    return `<span class="selected-run-chip"><span class="mono">${escapeHtml(label)}</span><button type="button" data-action="toggle-run-select" data-run-id="${escapeHtml(id)}" aria-label="Remove">×</button></span>`;
  }).join('');

  const rows = visible.map((run) => {
    const checked = selectedSet.has(run.id);
    const noteHtml = run.note
      ? `<div class="run-note-text">${escapeHtml(run.note)}</div>`
      : `<button class="link-button muted" data-action="edit-run-meta" data-run-id="${escapeHtml(run.id)}">+ Write comment…</button>`;
    return `<tr class="${checked ? 'run-row-selected' : ''} ${run.archived_ui ? 'run-row-archived' : ''}">
      <td class="run-check-cell">
        <input type="checkbox" data-action="toggle-run-select" data-run-id="${escapeHtml(run.id)}" ${checked ? 'checked' : ''} aria-label="Select ${escapeHtml(run.name)}">
      </td>
      <td>
        <button class="pin-toggle ${run.pinned ? 'pinned' : ''}" data-action="toggle-run-pin" data-run-id="${escapeHtml(run.id)}" title="${run.pinned ? 'Unpin' : 'Pin to top'}">${run.pinned ? '★' : '☆'}</button>
      </td>
      <td>
        <div class="run-title-row">
          <button class="link-button mono run-id-label" data-action="inspect-single-run" data-run-id="${escapeHtml(run.id)}" title="Open this run">${escapeHtml(run.name)}</button>
          ${run.tag ? `<span class="run-tag-pill">${escapeHtml(run.tag)}</span>` : ''}
          ${run.archived_ui ? '<span class="status-badge">ARCHIVED</span>' : ''}
        </div>
        <div class="run-sub-meta">${escapeHtml(run.benchmark)}${run.description ? ` · ${escapeHtml(run.description)}` : ''}</div>
      </td>
      <td class="mono nowrap">${escapeHtml(formatDate(run.started_at))}</td>
      <td><span class="status-badge ${statusClass(run.status, run.is_running)}">${escapeHtml(statusLabel(run))}</span></td>
      <td>${settingsChips(run)}</td>
      <td class="mono nowrap">${escapeHtml(formatPassRate(run.stats))}</td>
      <td class="run-note-cell">${noteHtml}</td>
      <td class="nowrap">
        <button class="button small ghost" data-action="edit-run-meta" data-run-id="${escapeHtml(run.id)}">Comment</button>
        <button class="button small ghost" data-action="inspect-single-run" data-run-id="${escapeHtml(run.id)}">Open</button>
      </td>
    </tr>`;
  }).join('');

  return `<header class="page-header">
      <div class="page-heading">
        <div class="eyebrow">${icon('layers')}LIVE WATCH REGISTRY · AUTO-DISCOVERED</div>
        <h1 class="page-title">Experiments</h1>
        <p class="page-subtitle">Automatically tracks running &amp; completed runs under <span class="mono">${escapeHtml((metaInfo.watch_roots || []).join(', ') || 'work_dirs')}</span>. Select any runs to compare traces side-by-side and record comments/settings for follow-up.</p>
      </div>
      <div class="page-actions">
        <button class="button" data-action="refresh-runs">${icon('refresh')}Refresh runs</button>
        <a class="button" href="/" target="_self">Dashboard Hub →</a>
      </div>
    </header>

    <div class="runs-compare-bar card">
      <div class="runs-compare-bar-inner">
        <div class="runs-compare-left">
          <strong>Selected for Trace Comparison (${selectedRunIds.length}/8):</strong>
          <div class="selected-run-chips">${selectedChips || '<span class="muted">Check experiments below to add to comparison</span>'}</div>
        </div>
        <div class="runs-compare-actions">
          <button class="button small primary" data-action="apply-selected-runs" data-target="compare" ${selectedRunIds.length ? '' : 'disabled'}>Compare traces (${selectedRunIds.length}) →</button>
          <button class="button small" data-action="apply-selected-runs" data-target="episodes" ${selectedRunIds.length ? '' : 'disabled'}>View episodes</button>
          <button class="button small ghost" data-action="clear-selected-runs" ${selectedRunIds.length ? '' : 'disabled'}>Clear</button>
        </div>
      </div>
    </div>

    <div class="runs-filter-bar">
      <input class="filter-input" type="search" data-runs-filter="search" placeholder="Search run name, model, protocol, taskset, tag, or comment…" value="${escapeHtml(filters.search || '')}">
      <select class="filter-select" data-runs-filter="benchmark">
        <option value="all">All benchmarks (${runs.length})</option>
        ${benchmarks.map((b) => `<option value="${escapeHtml(b)}" ${filters.benchmark === b ? 'selected' : ''}>${escapeHtml(b)}</option>`).join('')}
      </select>
      <select class="filter-select" data-runs-filter="taskset">
        <option value="all">All tasksets (${tasksets.length})</option>
        ${tasksets.map((t) => `<option value="${escapeHtml(t)}" ${filters.taskset === t ? 'selected' : ''}>${escapeHtml(t)}</option>`).join('')}
      </select>
      <select class="filter-select" data-runs-filter="model">
        <option value="all">All models (${models.length})</option>
        ${models.map((m) => `<option value="${escapeHtml(m)}" ${filters.model === m ? 'selected' : ''}>${escapeHtml(m)}</option>`).join('')}
      </select>
      <select class="filter-select" data-runs-filter="status">
        <option value="all" ${filters.status === 'all' ? 'selected' : ''}>All statuses</option>
        <option value="running" ${filters.status === 'running' ? 'selected' : ''}>Running (${runningCount})</option>
        <option value="pinned" ${filters.status === 'pinned' ? 'selected' : ''}>Pinned (${pinnedCount})</option>
        <option value="commented" ${filters.status === 'commented' ? 'selected' : ''}>With comments (${commentedCount})</option>
      </select>
      <label class="runs-archived-toggle"><input type="checkbox" data-runs-filter="showArchived" ${filters.showArchived ? 'checked' : ''}> Show archived</label>
      <span class="runs-count-meta muted">${visible.length} of ${runs.length} runs</span>
    </div>

    <section class="card">
      <div class="table-wrap">
        <table class="runs-table">
          <thead><tr><th></th><th></th><th>Experiment</th><th>Started</th><th>Status</th><th>Settings</th><th>Result</th><th>Comment / Follow-up</th><th>Actions</th></tr></thead>
          <tbody>${rows || '<tr><td colspan="9" class="muted" style="text-align:center;padding:24px">No matching experiments found.</td></tr>'}</tbody>
        </table>
      </div>
    </section>

    <div class="footer-note">${icon('info')}Comments, tags, and pins are persisted to <span class="mono">work_dirs/registry_tags.json</span> and shared live with Dashboard Hub and <span class="mono">./exp tag</span>.</div>`;
}

export function renderRunMetaDialog(run) {
  if (!run) return '';
  return `<dialog id="run-meta-dialog" class="run-meta-dialog" open>
    <form class="run-meta-form" data-run-id="${escapeHtml(run.id)}">
      <div class="run-meta-head">
        <div>
          <div class="eyebrow">EXPERIMENT COMMENT &amp; SETTINGS</div>
          <h3 class="mono">${escapeHtml(run.name)}</h3>
        </div>
        <button type="button" class="icon-button" data-action="close-run-meta" aria-label="Close">×</button>
      </div>
      <div class="run-meta-facts">
        <div><span class="meta-label">Started</span><span class="mono">${escapeHtml(formatDate(run.started_at))}</span></div>
        <div><span class="meta-label">Status</span><span class="status-badge ${statusClass(run.status, run.is_running)}">${escapeHtml(statusLabel(run))}</span></div>
        <div><span class="meta-label">Benchmark</span><span class="mono">${escapeHtml(run.benchmark || '—')}</span></div>
        <div><span class="meta-label">Result</span><span class="mono">${escapeHtml(formatPassRate(run.stats))}</span></div>
      </div>
      <div class="run-meta-settings-box">
        <div class="run-meta-settings-head">
          <span class="meta-label">Auto-detected settings</span>
          ${run.settings_summary ? `<button type="button" class="link-button" data-action="insert-settings-note">Insert into comment</button>` : ''}
        </div>
        <div class="mono run-meta-settings-val" id="run-meta-settings-summary">${escapeHtml(run.settings_summary || '—')}</div>
      </div>
      <label class="run-meta-field">
        <span class="meta-label">Tag (max 48 chars, e.g. iter-6, baseline, ablation)</span>
        <input id="run-meta-tag" class="filter-input" type="text" maxlength="48" value="${escapeHtml(run.tag || '')}" placeholder="e.g. iter-6-identity">
      </label>
      <label class="run-meta-field">
        <span class="meta-label">Comment / Settings &amp; Follow-up Notes (max 1000 chars)</span>
        <textarea id="run-meta-note" class="run-meta-textarea" rows="5" maxlength="1000" placeholder="Record settings, commit/overlay version, hypothesis, key observations, and follow-up actions…">${escapeHtml(run.note || '')}</textarea>
      </label>
      <div class="run-meta-checks">
        <label><input id="run-meta-pinned" type="checkbox" ${run.pinned ? 'checked' : ''}> Pin to top</label>
        <label><input id="run-meta-archived" type="checkbox" ${run.archived_ui ? 'checked' : ''}> Archive (hide from default list)</label>
      </div>
      <div class="run-meta-actions">
        <button type="button" class="button ghost" data-action="close-run-meta">Cancel</button>
        <button type="button" class="button primary" data-action="save-run-meta" data-run-id="${escapeHtml(run.id)}">Save comment</button>
      </div>
    </form>
  </dialog>`;
}
