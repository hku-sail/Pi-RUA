import {
  $,
  buildBatchLabels,
  buildFrameGroups,
  cameraLabel,
  computeAggregateCost,
  contextTone,
  countLabel,
  duration,
  envTurnStats,
  esc,
  fmt,
  fmtCompact,
  fmtPct,
  fmtUsd,
  formatModelLabel,
  getModelProfile,
  isActiveRun,
  isArchivedBatch,
  runActivitySummary,
  setMarkup,
  stateText,
  suiteLabel,
  taskErrors,
  taskOutcome,
  titleFor,
} from './utils.js';
import { app, traceUrlFor, ui } from './state.js';
import {
  bindInspectorEvents,
  closeInspector,
  openPricingModal,
  renderCalls,
  renderFrames,
  renderInspector,
  renderRequests,
  renderVerdict,
  selectAction,
  selectPane,
  selectTask,
} from './monitor_inspector.js';

export {
  closeInspector,
  openPricingModal,
  renderCalls,
  renderFrames,
  renderInspector,
  renderRequests,
  renderVerdict,
  selectAction,
  selectPane,
  selectTask,
};

export function renderWatchBadge() {
  const badge = $('watchBadge');
  if (!badge) return;
  if (!ui.onlineWatch) {
    badge.hidden = true;
    return;
  }
  const liveCount = ui.batches.filter((b) => b.live).length;
  const rootNames = ui.watchRoots.map((r) => String(r).split('/').filter(Boolean).pop() || r);
  const shortRoot = rootNames[0] || 'work_dirs';
  badge.hidden = false;
  badge.className = `watch-badge ${liveCount > 0 ? 'has-live' : ''}`;
  badge.title = `Online Watch Mode: ${ui.watchRoots.join(', ')}`;
  badge.innerHTML = liveCount > 0
    ? `<span class="live-pulse-dot" aria-hidden="true"></span><span>${liveCount} LIVE · ${esc(shortRoot)}</span>`
    : `<span>Watching ${esc(shortRoot)}</span>`;
}

export function alignSegment() {
  const group = $('statusFilter');
  const active = group?.querySelector('.active:not([hidden])');
  if (!active) return;
  group.style.setProperty('--segment-x', active.offsetLeft + 'px');
  group.style.setProperty('--segment-w', active.offsetWidth + 'px');
}

export function syncBatchSelectOptions() {
  const sel = $('batchSelect');
  if (!sel) return;
  if (!ui.batches.length) {
    sel.innerHTML = '<option value="">Watching work_dirs… (0 runs)</option>';
    return;
  }
  const labels = buildBatchLabels(ui.batches);
  sel.innerHTML = ui.batches
    .map((b, i) => `<option value="${esc(b.id)}" ${b.id === ui.batchId ? 'selected' : ''}>${esc(labels[i])}</option>`)
    .join('');
}

export function renderBatchOverview(d) {
  const runs = d.runs || [];
  const profile = getModelProfile(d);
  const metrics = d.metrics || {};

  $('batchModel').textContent = d.state === 'waiting' ? 'Online Watch Mode' : formatModelLabel(d.model);
  $('batchBaseline').textContent = d.state === 'waiting' ? 'Ready for next run' : (d.baseline || 'Default protocol');
  $('batchTitle').textContent = d.state === 'waiting'
    ? 'Waiting for live runs'
    : (d.baseline?.includes('libero') ? 'LIBERO evaluation' : (d.batch_name || 'Batch evaluation'));

  const counts = { all: runs.length, success: 0, failure: 0, invalid: 0, unknown: 0, running: 0, pending: 0 };
  runs.forEach((r) => counts[taskOutcome(r).kind]++);
  const judged = counts.success + counts.failure;
  const state = isArchivedBatch(d) ? 'Archived' : stateText(d.state);

  const inFlightTotal = runs.reduce((acc, r) => acc + (r.requests || []).filter((q) => !q.complete && !q.error).length, 0);
  const metaParts = [
    counts.running > 0 ? `LIVE · ${counts.running} running` : (state + (d.block_reason ? ` (${d.block_reason})` : '')),
    d.reconstructed_from_facts ? 'Reconstructed' : null,
    countLabel(runs.length, 'task'),
    d.client_concurrency != null && d.state !== 'waiting' ? `Concurrency: ${d.client_concurrency}` : null,
    inFlightTotal > 0 ? `${inFlightTotal} req in flight` : null,
  ].filter(Boolean);
  $('batchMetaRight').textContent = metaParts.join('  ·  ');
  $('batchKpis').setAttribute('aria-busy', 'false');

  if (d.state === 'waiting' && !runs.length) {
    const rootsList = (d.watch_roots || ui.watchRoots || []).map((p) => `<code>${esc(p)}</code>`).join(', ');
    setMarkup($('batchKpis'), `
      <div class="score-label">Listening for new experiments</div>
      <div class="waiting-note">
        Start a run with <code>./exp launch &lt;recipe&gt;</code> — as soon as a directory appears under ${rootsList || '<code>work_dirs/</code>'}, it will connect and stream live trajectories, context usage, tokens, cache hit rate, and cost automatically.
      </div>
    `);
    setMarkup($('scenePreview'), '<div class="no-preview">No active runs yet · Auto-discovering every 5s</div>');
    setMarkup($('batchTelemetryStrip'), '');
    $('suiteStrip').hidden = true;
    return;
  }

  const dots = runs.map((r) => {
    const o = taskOutcome(r);
    const label = titleFor(r) + ' · ' + o.label;
    return `<button class="result-strip-unit ${o.kind}" data-open-index="${r.index}" title="${esc(label)}" aria-label="${esc(label)}"></button>`;
  }).join('');

  const isDyn = d.scheduler === 'dynamic_worklist' && d.counts;
  const plannedN = isDyn ? (d.counts.planned_jobs || runs.length) : runs.length;
  const plannedMeta = isDyn && plannedN
    ? ` · ${counts.success}/${plannedN} planned (${(counts.success * 100 / plannedN).toFixed(1)}%)`
    : '';
  const dynFlags = [];
  if (isDyn) {
    const c = d.counts;
    if (c.retry_wait_jobs) dynFlags.push(`Retry wait ${c.retry_wait_jobs}`);
    if (c.blocked_jobs) dynFlags.push(`Blocked ${c.blocked_jobs}`);
    if (c.interrupted_jobs) dynFlags.push(`Interrupted ${c.interrupted_jobs}`);
    if (c.needs_review_jobs) dynFlags.push(`Needs review ${c.needs_review_jobs}`);
    if (c.archive_pending) dynFlags.push(`Archiving ${c.archive_pending}`);
    if (c.invalid_attempts) dynFlags.push(`Invalid attempts ${c.invalid_attempts}`);
  }

  setMarkup($('batchKpis'), `
    <div class="score-label">${counts.running > 0 ? 'Live progress & valid success rate' : 'Success rate on valid tasks'}</div>
    <div class="score-line">
      <strong>${judged ? (counts.success * 100 / judged).toFixed(1) : (counts.running > 0 ? `${counts.running}` : '—')}<small>${judged ? '%' : (counts.running > 0 ? ' live' : '')}</small></strong>
      <span>${counts.success} / ${judged} passed${esc(plannedMeta)}${counts.running > 0 ? ` · ${counts.running} running` : ''}${counts.pending > 0 ? ` · ${counts.pending} pending` : ''}</span>
    </div>
    <div class="result-strip" aria-label="Task results">${dots}</div>
    ${dynFlags.length ? `<div class="muted" style="font-size:12px;margin-top:6px">${esc(dynFlags.join(' · '))}</div>` : ''}
    <div class="score-metrics">
      <div><span>Model rounds</span><b>${fmt(metrics.model_rounds ?? metrics.completed_requests ?? metrics.http_attempts, 0)}</b></div>
      <div><span>Cum tokens</span><b>${fmtCompact(metrics.total_tokens)}</b></div>
      <div><span>Peak context</span><b>${fmtCompact(metrics.context_peak)}</b></div>
      <div><span>Cache hit rate</span><b>${fmtPct(metrics.cache_hit_ratio)}</b></div>
    </div>
  `);

  const allReqs = runs.flatMap((r) => r.requests || []);
  const batchCost = computeAggregateCost(metrics, allReqs, profile);
  const peakCtx = metrics.context_peak;
  const peakRatio = peakCtx != null && profile.context_window ? peakCtx / profile.context_window : null;
  const maxCtxRun = runs.reduce((best, r) => {
    const p = r.metrics?.context_peak ?? r.metrics?.latest_input_tokens ?? -1;
    return p > (best.val ?? -1) ? { val: p, run: r } : best;
  }, { val: -1, run: null }).run;

  const recentCache = metrics.recent_cache_hit_ratio;
  const cacheDropWarn = recentCache != null && metrics.cache_hit_ratio != null && (metrics.cache_hit_ratio - recentCache > 0.15 || recentCache < 0.5);
  const rateTag = profile.source === 'config' ? 'Config' : profile.source === 'custom' ? 'Custom' : 'Est.';

  $('pricingBtnLabel').textContent = `Pricing (${fmtCompact(profile.context_window)})`;

  setMarkup($('batchTelemetryStrip'), `
    <div class="tele-card ${contextTone(peakRatio)}">
      <div class="tele-head"><span>Context peak / window</span><span class="mono">${peakRatio != null ? fmtPct(peakRatio, 0) : '—'}</span></div>
      <div class="tele-val">${fmtCompact(peakCtx)} <small>/ ${fmtCompact(profile.context_window)}</small></div>
      <div class="tele-bar"><div class="tele-bar-fill ${contextTone(peakRatio)}" style="width:${peakRatio != null ? Math.min(100, peakRatio * 100) : 0}%"></div></div>
      <div class="tele-sub">${maxCtxRun ? `Peak task: ${esc(maxCtxRun.task)}` : 'Waiting for context data'}</div>
    </div>
    <div class="tele-card">
      <div class="tele-head"><span>Cum Input</span><span class="mono">${metrics.input_tokens ? fmtPct((metrics.cached_tokens || 0) / metrics.input_tokens, 0) + ' cached' : '—'}</span></div>
      <div class="tele-val">${fmtCompact(metrics.input_tokens)}</div>
      <div class="tele-sub">Cached <b>${fmtCompact(metrics.cached_tokens)}</b> · New <b>${fmtCompact(metrics.uncached_input_tokens)}</b></div>
    </div>
    <div class="tele-card">
      <div class="tele-head"><span>Cum Output</span><span class="mono">${fmt(metrics.effective_output_tokens_per_s)} tok/s</span></div>
      <div class="tele-val">${fmtCompact(metrics.output_tokens)}</div>
      <div class="tele-sub">Reasoning <b>${fmtCompact(metrics.reasoning_tokens)}</b> · Visible <b>${fmtCompact(metrics.visible_output_tokens)}</b></div>
    </div>
    <div class="tele-card ${cacheDropWarn ? 'warn' : ''}">
      <div class="tele-head"><span>Cache hit rate</span><span class="mono">${recentCache != null ? 'Last 5: ' + fmtPct(recentCache) : '—'}</span></div>
      <div class="tele-val">${fmtPct(metrics.cache_hit_ratio)}</div>
      <div class="tele-sub">Read <b>${fmtCompact(metrics.cached_tokens)}</b> · Write <b>${fmtCompact(metrics.cache_write_tokens)}</b></div>
    </div>
    <button type="button" class="tele-card tele-card-btn" data-open-pricing title="Click to adjust model $/1M token pricing & context window">
      <div class="tele-head"><span>Token cost</span><span class="rate-chip">${esc(rateTag)} ✎</span></div>
      <div class="tele-val">${fmtUsd(batchCost.cost)}</div>
      <div class="tele-sub">Cache saved <b>${fmtUsd(batchCost.saved)}</b> · In $${profile.input_per_1m}/M · Out $${profile.output_per_1m}/M</div>
    </button>
  `);

  const featured =
    runs.find((r) => isActiveRun(r) && r.frames?.length) ||
    runs.find((r) => r.frames?.some((f) => f.camera === 'agentview')) ||
    runs.find((r) => r.frames?.length);

  if (featured) {
    const groups = buildFrameGroups(featured.frames);
    const group = [...groups].reverse().find((g) => g.frames.length >= 2) || groups.at(-1);
    const front = group.frames.find((f) => f.camera === 'agentview') || group.frames[0];
    const wrist = group.frames.find((f) => f !== front);
    const act = runActivitySummary(featured);
    setMarkup($('scenePreview'), `
      <button class="preview-open" data-open-index="${featured.index}" aria-label="View trajectory: ${esc(titleFor(featured))}">
        <span class="preview-head"><span>${isActiveRun(featured) ? '<span class="live-pulse-dot" aria-hidden="true"></span> Live trajectory' : 'Trajectory preview'}</span><span class="preview-arrow" aria-hidden="true">↗</span></span>
        <span class="preview-mosaic">
          <span class="preview-frame"><img class="preview-front" src="${esc(front.url)}" alt="${esc(cameraLabel(front.camera))}"><span>${esc(cameraLabel(front.camera))}</span></span>
          ${wrist ? `<span class="preview-frame preview-inset"><img src="${esc(wrist.url)}" alt="${esc(cameraLabel(wrist.camera))}"><span>${esc(cameraLabel(wrist.camera))}</span></span>` : ''}
        </span>
        <span class="preview-caption"><b>${esc(titleFor(featured))}</b><small>${esc(featured.task)} · ${esc(act ? act.text : (group.state_version == null ? 'Observation' : 'Step ' + group.state_version))}</small></span>
      </button>
    `);
  } else {
    setMarkup($('scenePreview'), '<div class="no-preview">Waiting for the first camera frame</div>');
  }

  const suites = new Map();
  for (const r of runs) {
    const key = r.suite || 'default';
    const group = suites.get(key) || { success: 0, valid: 0 };
    const kind = taskOutcome(r).kind;
    if (kind === 'success') group.success++;
    if (kind === 'success' || kind === 'failure') group.valid++;
    suites.set(key, group);
  }
  const makeChip = (key, title, success, valid) =>
    `<button type="button" class="suite-chip ${ui.suiteFilter === key ? 'active' : ''}" data-suite="${esc(key)}" aria-pressed="${ui.suiteFilter === key}"><span>${esc(title)}</span><small>${success}/${valid}</small></button>`;
  const strip = $('suiteStrip');
  strip.hidden = suites.size <= 1;
  setMarkup(strip, makeChip('all', 'All suites', counts.success, judged) + [...suites].map(([key, v]) => makeChip(key, suiteLabel(key), v.success, v.valid)).join(''));

  const matching = ui.suiteFilter === 'all' ? runs : runs.filter((r) => r.suite === ui.suiteFilter);
  for (const b of $('statusFilter').querySelectorAll('[data-status]')) {
    const k = b.dataset.status;
    const n = k === 'all' ? matching.length : matching.filter((r) => taskOutcome(r).kind === k).length;
    b.hidden = n === 0 && !['success', 'failure', 'all', ui.statusFilter].includes(k);
    b.classList.toggle('active', k === ui.statusFilter);
    b.setAttribute('aria-pressed', String(k === ui.statusFilter));
    setMarkup(b, `${{ all: 'All', running: 'Running', success: 'Passed', failure: 'Failed', invalid: 'Invalid' }[k]} <small>${n}</small>`);
  }
}

export function getFilteredRuns(runs, profile) {
  const q = ui.taskSearch.trim().toLowerCase();
  const filtered = runs.filter((r) => {
    if (ui.suiteFilter !== 'all' && (r.suite || 'default') !== ui.suiteFilter) return false;
    if (ui.statusFilter !== 'all' && taskOutcome(r).kind !== ui.statusFilter) return false;
    if (q) {
      const hay = `${r.task || ''} ${titleFor(r)} ${r.suite || ''} ${suiteLabel(r.suite)} ${taskErrors(r).join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const sorted = [...filtered];
  if (ui.taskSort === 'running_first') sorted.sort((a, b) => (isActiveRun(b) ? 1 : 0) - (isActiveRun(a) ? 1 : 0) || a.index - b.index);
  else if (ui.taskSort === 'context_desc') sorted.sort((a, b) => (b.metrics?.context_peak || 0) - (a.metrics?.context_peak || 0));
  else if (ui.taskSort === 'cost_desc') sorted.sort((a, b) => (computeAggregateCost(b.metrics, b.requests, profile).cost || 0) - (computeAggregateCost(a.metrics, a.requests, profile).cost || 0));
  else if (ui.taskSort === 'tokens_desc') sorted.sort((a, b) => (b.metrics?.total_tokens || 0) - (a.metrics?.total_tokens || 0));
  else if (ui.taskSort === 'cache_asc') sorted.sort((a, b) => (a.metrics?.cache_hit_ratio ?? 2) - (b.metrics?.cache_hit_ratio ?? 2));
  else if (ui.taskSort === 'elapsed_desc') sorted.sort((a, b) => (b.elapsed_s || 0) - (a.elapsed_s || 0));
  else if (ui.taskSort === 'steps_desc') sorted.sort((a, b) => (b.steps || 0) - (a.steps || 0));
  else if (ui.taskSort === 'turns_desc') sorted.sort((a, b) => envTurnStats(b).total - envTurnStats(a).total || (b.steps || 0) - (a.steps || 0));
  else sorted.sort((a, b) => a.index - b.index);
  return sorted;
}

export function renderTasksTable(d) {
  const profile = getModelProfile(d);
  const shown = getFilteredRuns(d.runs || [], profile);
  $('tableCount').textContent = countLabel(shown.length, 'task');

  const isGrid = ui.viewMode === 'grid';
  $('tableViewWrap').hidden = isGrid;
  $('liveGridWrap').hidden = !isGrid;

  const rowsHtml = shown.map((r) => {
    const o = taskOutcome(r);
    const m = r.metrics || {};
    const budget = r.max_steps ?? d.max_steps;
    const turns = envTurnStats(r);
    const latestFrames = buildFrameGroups(r.frames || []).at(-1)?.frames || [];
    const thumb = latestFrames.find((f) => f.camera === 'agentview') || latestFrames[0] || r.frames?.[0];
    const hasRetry = (r.attempt_history || []).length > 1;
    const readingUrl = traceUrlFor(d.batch_name, r, 'conversation');
    const act = runActivitySummary(r);
    const ctxVal = isActiveRun(r) ? (m.latest_input_tokens ?? m.context_peak) : (m.context_peak ?? m.latest_input_tokens);
    const ctxRatio = ctxVal != null && profile.context_window ? ctxVal / profile.context_window : null;
    const tone = contextTone(ctxRatio);
    const costInfo = computeAggregateCost(m, r.requests, profile);
    const recentWarn = m.recent_cache_hit_ratio != null && m.recent_cache_hit_ratio < 0.5 && (m.requests || 0) > 2;

    return `<tr data-task="${r.index}" class="${$('inspector').open && r.index === ui.selected ? 'selected' : ''} ${isActiveRun(r) ? 'row-live' : ''}">
      <td><button type="button" class="task-trigger" data-task-key="${r.index}" aria-haspopup="dialog">${thumb ? `<img src="${esc(thumb.url)}" alt="" loading="lazy">` : ''}<span><strong>${esc(titleFor(r))}</strong><small>${esc(r.task)}${hasRetry ? ' · Rerun' : ''}${act ? ` · <em class="row-live-act">${esc(act.text)}</em>` : ''}</small></span></button></td>
      <td><span class="status-badge ${o.kind}">${isActiveRun(r) ? '<span class="live-pulse-dot" aria-hidden="true"></span>' : ''}${esc(o.label)}</span></td>
      <td class="step-cell"><div class="step-num">${fmt(r.steps, 0)} <span>/ ${fmt(budget, 0)}</span></div><div class="step-bar"><div class="step-bar-fill" style="width:${budget ? Math.min(100, (r.steps || 0) / budget * 100) : 0}%"></div></div></td>
      <td class="num mono col-turns" title="${esc(turns.breakdown ? `Env turns: ${turns.breakdown}` : 'No environment execution commands yet')}">${fmt(turns.total, 0)}</td>
      <td class="col-context"><div class="ctx-cell"><div class="ctx-num mono">${fmtCompact(ctxVal)} <span>${ctxRatio != null ? fmtPct(ctxRatio, 0) : ''}</span></div><div class="ctx-bar"><div class="ctx-bar-fill ${tone}" style="width:${ctxRatio != null ? Math.min(100, ctxRatio * 100) : 0}%"></div></div></div></td>
      <td class="num mono col-io"><div class="io-pair"><span>${fmtCompact(m.input_tokens)}</span><small>/${fmtCompact(m.output_tokens)}</small></div></td>
      <td class="num mono col-cache"><span class="${recentWarn ? 'cache-warn-text' : ''}" title="${m.recent_cache_hit_ratio != null ? 'Last 5 rounds: ' + fmtPct(m.recent_cache_hit_ratio) : ''}">${fmtPct(m.cache_hit_ratio)}</span></td>
      <td class="num mono col-cost">${fmtUsd(costInfo.cost)}</td>
      <td class="num mono col-dur time-col">${duration(r.elapsed_s)}</td>
      <td class="actions-col">${readingUrl ? `<a class="row-trace-link" href="${esc(readingUrl)}" data-stop-row aria-label="Read trajectory: ${esc(titleFor(r))}">Trace <span aria-hidden="true">↗</span></a>` : '—'}</td>
    </tr>`;
  }).join('');

  setMarkup($('results'), rowsHtml || '<tr><td colspan="10"><div class="empty-box">No tasks match these filters</div></td></tr>');

  if (isGrid) {
    const cardsHtml = shown.map((r) => {
      const o = taskOutcome(r);
      const m = r.metrics || {};
      const budget = r.max_steps ?? d.max_steps;
      const turns = envTurnStats(r);
      const latestGroup = buildFrameGroups(r.frames || []).at(-1);
      const front = latestGroup?.frames.find((f) => f.camera === 'agentview') || latestGroup?.frames[0];
      const wrist = latestGroup?.frames.find((f) => f !== front);
      const act = runActivitySummary(r);
      const ctxVal = isActiveRun(r) ? (m.latest_input_tokens ?? m.context_peak) : (m.context_peak ?? m.latest_input_tokens);
      const ctxRatio = ctxVal != null && profile.context_window ? ctxVal / profile.context_window : null;
      const costInfo = computeAggregateCost(m, r.requests, profile);

      return `<article class="live-grid-card ${isActiveRun(r) ? 'is-live' : ''}" data-task="${r.index}" tabindex="0" role="button" aria-label="Inspect ${esc(titleFor(r))}">
        <div class="lgc-head"><div class="lgc-title-wrap"><strong>${esc(titleFor(r))}</strong><small class="mono">${esc(r.task)}${r.worker_dir ? ' · ' + esc(r.worker_dir) : ''}</small></div><span class="status-badge ${o.kind}">${isActiveRun(r) ? '<span class="live-pulse-dot" aria-hidden="true"></span>' : ''}${esc(o.label)}</span></div>
        <div class="lgc-cams">
          ${front ? `<div class="lgc-cam"><img src="${esc(front.url)}" alt="${esc(cameraLabel(front.camera))}" loading="lazy"><span>${esc(cameraLabel(front.camera))}</span></div>` : '<div class="lgc-cam lgc-cam-empty">Waiting for frame…</div>'}
          ${wrist ? `<div class="lgc-cam"><img src="${esc(wrist.url)}" alt="${esc(cameraLabel(wrist.camera))}" loading="lazy"><span>${esc(cameraLabel(wrist.camera))}</span></div>` : ''}
        </div>
        ${act ? `<div class="lgc-activity">${esc(act.text)}</div>` : ''}
        <div class="lgc-metrics">
          <div title="${esc(turns.breakdown ? `Env turns: ${turns.breakdown}` : 'No environment execution commands yet')}"><span>Steps / Turns</span><b>${fmt(r.steps, 0)}/${fmt(budget, 0)} · ${turns.total}t</b></div>
          <div><span>Context</span><b>${fmtCompact(ctxVal)}${ctxRatio != null ? ` (${fmtPct(ctxRatio, 0)})` : ''}</b></div>
          <div><span>In / Out</span><b>${fmtCompact(m.input_tokens)} / ${fmtCompact(m.output_tokens)}</b></div>
          <div><span>Cache</span><b>${fmtPct(m.cache_hit_ratio)}</b></div>
          <div><span>Cost</span><b>${fmtUsd(costInfo.cost)}</b></div>
          <div><span>Time</span><b>${duration(r.elapsed_s)}</b></div>
        </div>
      </article>`;
    }).join('');
    setMarkup($('liveGridWrap'), cardsHtml || '<div class="empty-box">No tasks match these filters</div>');
  }
  return shown;
}

export function bindMonitorEvents() {
  new ResizeObserver(alignSegment).observe($('statusFilter'));
  bindInspectorEvents(getFilteredRuns);

  for (const el of [$('batchKpis'), $('scenePreview')]) {
    el.addEventListener('click', (e) => {
      const b = e.target.closest('[data-open-index]');
      if (b) selectTask(Number(b.dataset.openIndex), b);
    });
  }

  $('switchNewRunBtn').addEventListener('click', () => {
    if (ui.pendingNewLiveBatch) app.openMonitor(ui.pendingNewLiveBatch.id);
  });
  $('dismissNewRunBtn').addEventListener('click', () => {
    ui.pendingNewLiveBatch = null;
    $('newRunBanner').hidden = true;
  });

  $('batchSelect').addEventListener('change', (e) => app.switchBatch(e.target.value));
  $('suiteStrip').addEventListener('click', (e) => {
    const chip = e.target.closest('[data-suite]');
    if (!chip) return;
    ui.suiteFilter = chip.dataset.suite;
    app.render();
  });
  $('statusFilter').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-status]');
    if (!btn) return;
    ui.statusFilter = btn.dataset.status;
    document.querySelectorAll('#statusFilter .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    app.render();
  });
  $('viewModeToggle').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-view]');
    if (!btn) return;
    ui.viewMode = btn.dataset.view;
    document.querySelectorAll('#viewModeToggle .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    app.render();
  });
  $('taskSearch').addEventListener('input', (e) => { ui.taskSearch = e.target.value; app.render(); });
  $('taskSort').addEventListener('change', (e) => { ui.taskSort = e.target.value; app.render(); });
  $('results').addEventListener('click', (e) => {
    if (e.target.closest('[data-stop-row]')) return;
    const row = e.target.closest('tr[data-task]');
    if (row) selectTask(Number(row.dataset.task), row.querySelector('.task-trigger'));
  });
  $('liveGridWrap').addEventListener('click', (e) => {
    const card = e.target.closest('[data-task]');
    if (card) selectTask(Number(card.dataset.task), card);
  });
  $('liveGridWrap').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      const card = e.target.closest('[data-task]');
      if (card) { e.preventDefault(); selectTask(Number(card.dataset.task), card); }
    }
  });
}
