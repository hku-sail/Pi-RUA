import {
  $,
  actionRows,
  buildFrameGroups,
  cameraLabel,
  clearCustomModelCfg,
  computeAggregateCost,
  computeUsageCost,
  contextTone,
  countLabel,
  duration,
  envTurnStats,
  esc,
  fmt,
  fmtCompact,
  fmtPct,
  fmtUsd,
  getModelProfile,
  isActiveRun,
  nearestGroup,
  prettyJson,
  requestLabel,
  runActivitySummary,
  saveCustomModelCfg,
  setMarkup,
  suiteLabel,
  taskErrors,
  taskOutcome,
  titleFor,
  usageTokens,
} from './utils.js';
import { app, copyText, selectedRun, showToast, traceUrlFor, ui } from './state.js';
import {
  hideChartTooltip,
  renderLiveCharts,
  renderPerfChart,
  renderTokenChart,
  renderTrajTelemetry,
} from './charts.js';

let drawerReturnSelector = null;
let closeGeneration = 0;

export function selectAction(id) {
  const r = selectedRun();
  if (!r) return;
  const action = actionRows(r).find((a) => a.id === id);
  if (!action) return;
  ui.followLive = false;
  ui.actionId = id;
  ui.frameGroupIdx = nearestGroup(buildFrameGroups(r.frames), action);
  renderFrames(r);
}

export function renderVerdict(r) {
  const o = taskOutcome(r);
  const history = r.attempt_history || [];
  const reason = (h) => h.reason || h.error || '';
  const previous = history.length > 1
    ? `<details class="retry-history"><summary>Run history · ${countLabel(history.length, 'attempt')}</summary><ol>${history.map((h, i) => `<li><b>Attempt ${i + 1} · ${esc(({ invalid: 'Invalid run', task_failure: 'Failed', success: 'Passed' })[h.classification] || h.classification || 'No verdict')}</b> ${esc(reason(h))}</li>`).join('')}</ol></details>`
    : '';
  setMarkup($('verdictEvidence'), `<div class="verdict-card"><div class="verdict-line"><span>Simulator verdict</span><strong class="status-badge ${o.kind}">${esc(o.label)}</strong></div>
    ${r.agent_message ? `<p class="statement-preview">Agent report · ${esc(r.agent_message)}</p>` : ''}<details class="model-statement"><summary>Agent’s final report</summary><p>${esc(r.agent_message || 'No agent report was recorded.')}</p></details>${previous}</div>`);
}

export function renderFrames(r) {
  const groups = buildFrameGroups(r.frames || []);
  const actions = actionRows(r);
  const running = isActiveRun(r);

  const chosen = (ui.followLive || ui.frameGroupIdx == null)
    ? Math.max(0, groups.length - 1)
    : Math.min(ui.frameGroupIdx, Math.max(0, groups.length - 1));
  const grp = groups[chosen];
  const step = grp?.state_version;
  const selected = ui.followLive ? null : actions.find((a) => a.id === ui.actionId);
  const action = selected || (grp && actions.find((a) => grp.frames.some((f) => f.call_id === a.id)));
  const physical = action?.step;

  const followBtn = $('followLiveBtn');
  if (followBtn) {
    followBtn.classList.toggle('active', ui.followLive);
    followBtn.setAttribute('aria-pressed', String(ui.followLive));
    followBtn.querySelector('span:last-child').textContent = ui.followLive
      ? (running ? 'Following live' : 'Pinned latest')
      : 'Follow live';
  }

  const actBanner = $('liveActivityBanner');
  const act = runActivitySummary(r);
  if (actBanner) {
    if (act) {
      actBanner.hidden = false;
      setMarkup(actBanner, `<span class="live-pulse-dot" aria-hidden="true"></span><span>${esc(act.text)}</span>`);
    } else {
      actBanner.hidden = true;
    }
  }

  setMarkup($('actionRail'), actions.map((a) => `<button type="button" data-action-id="${esc(a.id)}" aria-pressed="${a.id === action?.id}">${esc(a.label)}<small>${esc(a.step ?? '—')}</small></button>`).join(''));
  $('frameGroupMeta').textContent = grp ? `Obs ${chosen + 1}/${groups.length}` : 'Waiting for frame';
  $('framePrev').disabled = chosen <= 0;
  $('frameNext').disabled = chosen >= groups.length - 1 || !groups.length;
  $('frameLatest').disabled = chosen === groups.length - 1 && ui.followLive;
  $('frameScrubberWrap').hidden = !groups.length;
  $('frameSlider').max = String(Math.max(0, groups.length - 1));
  $('frameSlider').value = String(Math.max(0, chosen));
  $('frameLabel').textContent = grp ? `Observed step ${step ?? 'unknown'}${physical != null && step !== physical ? ' · Nearest frame' : ''}` : 'No observation frame';
  $('frameBatchTag').textContent = action ? `${action.label} · Action step ${physical ?? 'unknown'}` : (grp?.batch_id || '');

  const cameras = new Map((grp?.frames || []).map((f) => [f.camera, f]));
  const names = new Set([...['agentview', 'robot0_eye_in_hand'].filter((name) => (r.frames || []).some((f) => f.camera === name)), ...cameras.keys()]);
  const tiles = [...names].map((n) => {
    const f = cameras.get(n);
    const name = cameraLabel(n);
    if (!f) return `<div class="missing-camera">${esc(name)}<small>No image for this observation</small></div>`;
    return `<button type="button" class="camera-card" data-lightbox-src="${esc(f.url)}" data-lightbox-cap="${esc(`${name} · Step ${step ?? 'unknown'}`)}">
      <img src="${esc(f.url)}" alt="${esc(name)}"><span class="camera-caption">${esc(name)} <small>Step ${esc(step ?? '—')}</small></span></button>`;
  }).join('');
  setMarkup($('images'), tiles || '<div class="empty-box">Waiting for camera observation…</div>');

  renderTrajTelemetry(r, physical ?? step);

  const trace = traceUrlFor(ui.data.batch_name, r);
  const target = physical ?? step;
  $('stepTrace').hidden = !trace || !Number.isInteger(target);
  if (!$('stepTrace').hidden) {
    const [base, hash = ''] = trace.split('#');
    const sep = base.includes('?') ? '&' : '?';
    $('stepTrace').href = `${base}${sep}step=${encodeURIComponent(target)}#${hash}`;
  }

  const feedback = $('actionDetail');
  if (action) {
    const c = action.call;
    setMarkup(feedback, `<summary>${esc(action.label)} · Arguments and feedback at step ${esc(physical ?? 'unknown')}</summary><pre>${esc(prettyJson(c.arguments))}</pre><pre>${esc(prettyJson(c.output || c.error || 'No feedback recorded'))}</pre>`);
  }
  feedback.hidden = !action;
}

export function selectPane(name) {
  hideChartTooltip();
  for (const el of $('inspector').querySelectorAll('[data-pane]')) {
    const active = el.dataset.pane === name;
    el.setAttribute('aria-pressed', String(active));
    $('pane-' + el.dataset.pane).hidden = !active;
  }
  ui.pane = name;
  const r = selectedRun();
  if (name === 'evidence' && r) {
    renderLiveCharts(r, getModelProfile(ui.data));
  } else if (name === 'requests' && r) {
    renderPerfChart(r);
    renderTokenChart(r);
  }
}

export function renderCalls(r) {
  const allCalls = r.calls || [];
  const q = ui.toolSearch.trim().toLowerCase();
  const indexed = allCalls.map((c, i) => ({ c, seq: i + 1 }));
  const filtered = q
    ? indexed.filter(({ c }) => `${c.name || ''} ${c.status || ''} ${c.batch_id || ''}`.toLowerCase().includes(q))
    : indexed;

  $('callCount').textContent = filtered.length === allCalls.length ? `${allCalls.length}` : `${filtered.length}/${allCalls.length}`;
  $('toggleCalls').textContent = ui.showAllCalls ? 'Show latest 10' : `Show all (${filtered.length})`;
  $('toggleCalls').hidden = filtered.length <= 10;

  const list = [...filtered].reverse();
  const visible = ui.showAllCalls ? list : list.slice(0, 10);
  const opened = new Set([...$('calls').querySelectorAll('details[open]')].map((x) => x.dataset.id));
  if (!visible.length) {
    $('calls').innerHTML = `<div class="empty-box">${allCalls.length ? 'No matching tool calls' : 'No tool calls recorded'}</div>`;
    return;
  }

  $('calls').innerHTML = visible.map(({ c, seq }) => {
    const dur = c.started_at != null && c.finished_at != null ? `${((c.finished_at - c.started_at) * 1000).toFixed(0)}ms` : '';
    const dotCls = c.error || c.success === false || c.status === 'error' ? 'error' : (c.status === 'running' || c.status === 'dispatching') ? 'pending' : '';
    return `<details class="call-item" data-id="${esc(c.id || seq)}" ${opened.has(String(c.id || seq)) ? 'open' : ''}>
      <summary>
        <span class="call-summary-left"><span class="call-idx">#${seq}</span><span class="call-dot ${dotCls}"></span><span class="call-name">${esc(c.name || 'tool')}</span></span>
        <span class="call-summary-right">${c.batch_id ? `<span>${esc(c.batch_id)}</span>` : ''}${dur ? `<span>${dur}</span>` : ''}<span>${esc(c.status || '—')}</span></span>
      </summary>
      <div class="call-detail">
        <div><div class="call-block-label">Arguments</div><pre class="code-block">${esc(prettyJson(c.arguments) || '{}')}</pre></div>
        <div><div class="call-block-label">${c.error ? 'Error' : 'Output'}</div><pre class="code-block">${esc(prettyJson(c.error || c.output) || 'No output recorded')}</pre></div>
      </div>
    </details>`;
  }).join('');
}

export function renderRequests(r, profile) {
  const rows = r.requests || [];
  const m = r.metrics || {};
  $('usageNote').textContent = `${m.usage_reports ?? 0}/${rows.length} requests reported usage · Output includes reasoning tokens`;

  const indexed = rows.map((q, idx) => ({ q, seq: idx + 1 }));
  const filtered = indexed.filter(({ q }) => {
    if (ui.reqFilter === 'error') return Boolean(q.error) || (q.retry_count || 0) > 0;
    if (ui.reqFilter === 'tools') return Array.isArray(q.tools) && q.tools.length > 0;
    return true;
  });

  const ordered = [...filtered].reverse();
  const visible = ui.showAllReqs ? ordered : ordered.slice(0, 10);
  $('more').textContent = ui.showAllReqs ? 'Show latest 10' : `Show all (${ordered.length})`;
  $('more').hidden = ordered.length <= 10;

  if (!visible.length) {
    $('requests').innerHTML = '<tr><td colspan="11"><div class="empty-box">No requests match this filter</div></td></tr>';
    return;
  }

  $('requests').innerHTML = visible.map(({ q, seq }) => {
    const u = q.usage || {};
    const t = usageTokens(u);
    const inp = t?.inp ?? null;
    const out = t?.out ?? null;
    const cached = t?.cached ?? null;
    const reasoning = t?.reasoning ?? null;
    const hitPct = inp && cached != null ? fmtPct(cached / inp, 0) : '';
    const { cost } = computeUsageCost(u, profile);
    const hl = ui.highlightedReqId === q.id ? 'highlight-row' : '';
    const statusHtml = q.error
      ? `<details class="req-error-details"><summary>Error · ${esc(q.http_status ?? 'No status')}</summary><pre class="code-block">${esc(prettyJson(q.error))}</pre></details>`
      : q.complete
        ? '<span class="status-badge success">Complete</span>'
        : isActiveRun(r)
          ? '<span class="status-badge running">Awaiting response</span>'
          : '<span class="status-badge neutral">Incomplete</span>';

    return `<tr class="${hl}" data-req-id="${esc(q.id)}">
      <td class="mono"><span class="muted">#${seq}</span> ${esc(requestLabel(q.id))}</td>
      <td>${statusHtml}</td>
      <td class="num mono">${duration(q.elapsed_s)}</td>
      <td class="num mono">${fmt(inp, 0)}</td>
      <td class="num mono">${fmt(cached, 0)}${hitPct ? ` <span class="muted">(${hitPct})</span>` : ''}</td>
      <td class="num mono">${fmt(out, 0)} <span class="muted">/ ${fmt(reasoning, 0)}</span></td>
      <td class="num mono">${fmtUsd(cost)}</td>
      <td class="num mono">${fmt(q.effective_output_tokens_per_s)}</td>
      <td class="num mono">${duration(q.timing?.first_content_s)}</td>
      <td class="num mono">${q.retry_count ? `<span class="retry-pill">${esc(q.retry_count)}</span>` : '0'}</td>
      <td class="req-tools-cell">${esc((q.tools || []).join(', ') || '—')}</td>
    </tr>`;
  }).join('');
}

export function renderInspector(d, visibleRuns) {
  const runs = d.runs || [];
  const profile = getModelProfile(d);
  const r = runs.find((x) => x.index === ui.selected) || visibleRuns[0] || runs[0];
  if (!r) {
    $('epTitle').textContent = 'No tasks recorded';
    return;
  }
  ui.selected = r.index;

  const verdict = taskOutcome(r);
  const rows = r.requests || [];
  const m = r.metrics || {};
  const lastKnown = rows.filter((x) => usageTokens(x.usage)?.inp != null).at(-1);
  const pending = rows.filter((x) => !x.complete && !x.error);
  const current = pending.at(-1);
  const timing = rows.filter((x) => x.complete).at(-1)?.timing || {};
  const costInfo = computeAggregateCost(m, rows, profile);

  $('epTitle').textContent = titleFor(r);
  renderVerdict(r);
  $('epSuite').hidden = !r.suite;
  if (r.suite) $('epSuite').textContent = suiteLabel(r.suite);
  $('epBadge').textContent = verdict.label;
  $('epBadge').className = `status-badge ${verdict.kind}`;

  const subParts = [
    current && isActiveRun(r) ? `● Awaiting ${requestLabel(current.id)} (${duration(current.elapsed_s)})` : null,
    `Elapsed ${duration(r.elapsed_s)}`,
    r.deployment_s != null ? `Deploy ${duration(r.deployment_s)}` : null,
    `Rounds ${fmt(m.model_rounds ?? m.completed_requests, 0)}`,
    `Errors ${m.error_requests ?? 0}`,
    `Retries ${m.retries ?? 0}`,
  ].filter(Boolean);
  $('epSubtitle').textContent = subParts.join(' · ');

  $('episode').innerHTML = runs
    .map((x) => `<option value="${x.index}" ${x.index === r.index ? 'selected' : ''}>${esc(x.task || `Task ${x.index}`)} · ${esc(taskOutcome(x).label)}</option>`)
    .join('');

  const navPool = visibleRuns.some((x) => x.index === r.index) ? visibleRuns : runs;
  const pos = navPool.findIndex((x) => x.index === r.index);
  $('prevTask').disabled = pos <= 0;
  $('nextTask').disabled = pos < 0 || pos >= navPool.length - 1;

  const tUrl = traceUrlFor(d.batch_name, r, 'conversation');
  $('epTraceLink').hidden = !tUrl;
  if (tUrl) $('epTraceLink').href = tUrl;

  const latestCtx = m.latest_input_tokens ?? usageTokens(lastKnown?.usage)?.inp ?? null;
  const ctxRatio = latestCtx != null && profile.context_window ? latestCtx / profile.context_window : null;
  const ctxTone = contextTone(ctxRatio);
  const recentDrop = m.recent_cache_hit_ratio != null && m.recent_cache_hit_ratio < 0.5 && rows.length > 2;

  setMarkup($('onlineKpiRibbon'), `
    <div class="okpi ${ctxTone}">
      <div class="okpi-label"><span>Context usage</span><span class="mono">${ctxRatio != null ? fmtPct(ctxRatio, 0) : '—'}</span></div>
      <div class="okpi-val">${fmtCompact(latestCtx)} <small>/ ${fmtCompact(profile.context_window)}</small></div>
      <div class="tele-bar"><div class="tele-bar-fill ${ctxTone}" style="width:${ctxRatio != null ? Math.min(100, ctxRatio * 100) : 0}%"></div></div>
      <div class="okpi-sub">Peak ${fmtCompact(m.context_peak)} · ${pending.length ? `${pending.length} in flight` : `${rows.length} req`}</div>
    </div>
    <div class="okpi"><div class="okpi-label"><span>Cum Input</span></div><div class="okpi-val">${fmtCompact(m.input_tokens)}</div><div class="okpi-sub">Cached ${fmtCompact(m.cached_tokens)} · New ${fmtCompact(m.uncached_input_tokens)}</div></div>
    <div class="okpi"><div class="okpi-label"><span>Cum Output</span></div><div class="okpi-val">${fmtCompact(m.output_tokens)}</div><div class="okpi-sub">Reason ${fmtCompact(m.reasoning_tokens)} · Vis ${fmtCompact(m.visible_output_tokens)}</div></div>
    <div class="okpi ${recentDrop ? 'warn' : ''}"><div class="okpi-label"><span>Cache hit rate</span><span class="mono">Last 5: ${fmtPct(m.recent_cache_hit_ratio, 0)}</span></div><div class="okpi-val">${fmtPct(m.cache_hit_ratio)}</div><div class="okpi-sub">Speed ${fmt(m.effective_output_tokens_per_s)} tok/s · P50 ${duration(m.latency_p50_s)}</div></div>
    <button type="button" class="okpi okpi-btn" data-open-pricing title="Edit model pricing">
      <div class="okpi-label"><span>Token cost</span><span class="mono">${profile.source === 'config' ? 'Config' : profile.source === 'custom' ? 'Custom' : 'Est.'} ✎</span></div>
      <div class="okpi-val">${fmtUsd(costInfo.cost)}</div>
      <div class="okpi-sub">Saved ${fmtUsd(costInfo.saved)} via cache</div>
    </button>
  `);

  const errs = taskErrors(r);
  const warnings = [...(r.warnings || [])];
  if (d.dispatcher_status === 'exited') warnings.push('The batch runner has exited. Individual tasks may still be running.');
  const alertHtml = [];
  if (errs.length || r.accepted === false) {
    alertHtml.push(`<div class="alert-banner"><strong>Task diagnostics</strong>${esc(errs.join(' · ') || 'Result excluded. No reason was recorded.')}</div>`);
  }
  if (warnings.length) alertHtml.push(`<div class="alert-banner warning"><strong>Warning</strong>${esc(warnings.join(' · '))}</div>`);
  $('alertStack').innerHTML = alertHtml.join('');
  $('alertStack').hidden = !alertHtml.length;

  const maxSteps = r.max_steps ?? d.max_steps;
  const turns = envTurnStats(r);
  const stepPct = maxSteps ? Math.min(100, ((r.steps || 0) / maxSteps) * 100) : 0;
  const cachePct = d.cache_reporting?.enable_cache_report === false || m.cache_hit_ratio == null
    ? '—'
    : `${(m.cache_hit_ratio * 100).toFixed(1)}<small>%</small>`;

  $('epKpis').innerHTML = `
    <div class="kpi-card accent-brand"><div class="kpi-label"><span>Total tokens</span><span>Est. cost ${fmtUsd(costInfo.cost)}</span></div><div class="kpi-value">${fmtCompact(m.total_tokens)}</div><div class="kpi-sub">Input ${fmt(m.input_tokens, 0)} · Output ${fmt(m.output_tokens, 0)}</div></div>
    <div class="kpi-card accent-purple"><div class="kpi-label"><span>Latest context</span><span>Peak ${fmtCompact(m.context_peak)} / ${fmtCompact(profile.context_window)}</span></div><div class="kpi-value">${latestCtx != null ? fmtCompact(latestCtx) : '—'}</div><div class="kpi-sub">${ctxRatio != null ? `${fmtPct(ctxRatio)} of context window` : 'No usage reported'}</div></div>
    <div class="kpi-card accent-info"><div class="kpi-label"><span>Completed model rounds</span><span>In flight ${pending.length}</span></div><div class="kpi-value">${fmt(m.completed_requests, 0)}</div><div class="kpi-sub">HTTP attempts ${rows.length} · Tool calls ${fmt(r.tool_calls ?? r.calls?.length ?? 0, 0)}</div></div>
    <div class="kpi-card ${r.success === true ? 'accent-success' : r.success === false ? 'accent-danger' : 'accent-info'}"><div class="kpi-label"><span>Simulation steps / budget</span><span>${r.success === true ? 'Simulator success' : r.success === false ? 'Simulator failure' : 'Awaiting verdict'}</span></div><div class="kpi-value">${fmt(r.steps, 0)}<small>/ ${fmt(maxSteps, 0)}</small></div><div class="kpi-bar"><div class="kpi-bar-seg ${r.success === true ? 'success' : r.success === false ? 'failure' : 'running'}" style="width:${stepPct}%"></div></div><div class="kpi-sub">Env turns: ${turns.total}${turns.breakdown ? ` (${esc(turns.breakdown)})` : ''}</div></div>
    <div class="kpi-card"><div class="kpi-label"><span>Effective output rate</span><span>Output tokens / elapsed time</span></div><div class="kpi-value">${fmt(m.effective_output_tokens_per_s)}<small>tok/s</small></div><div class="kpi-sub">Reasoning ${fmtCompact(m.reasoning_tokens)} · Visible ${fmtCompact(m.visible_output_tokens)}</div></div>
    <div class="kpi-card"><div class="kpi-label"><span>Request latency P50 / P95</span><span>Includes network and retries</span></div><div class="kpi-value">${duration(m.latency_p50_s)}<small>/ ${duration(m.latency_p95_s)}</small></div><div class="kpi-sub">API errors: ${m.error_requests ?? 0} · Retries: ${m.retries ?? 0}</div></div>
    <div class="kpi-card"><div class="kpi-label"><span>Input cache hit rate</span><span>Last 5: ${fmtPct(m.recent_cache_hit_ratio)}</span></div><div class="kpi-value">${cachePct}</div><div class="kpi-sub">Read ${fmtCompact(m.cached_tokens)} · Saved ${fmtUsd(costInfo.saved)}</div></div>
    <div class="kpi-card"><div class="kpi-label"><span>Latest TTFT</span><span>Time to first content</span></div><div class="kpi-value">${duration(timing.first_content_s)}</div><div class="kpi-sub">First text ${duration(timing.first_text_s)} · First reasoning ${duration(timing.first_reasoning_s)}</div></div>
  `;

  renderFrames(r);
  renderLiveCharts(r, profile);
  renderCalls(r);
  renderRequests(r, profile);
  if (ui.pane === 'requests') {
    renderPerfChart(r);
    renderTokenChart(r);
  }

  const kvItems = [
    ['Model', d.model || 'unknown'],
    ['Context window', `${fmt(profile.context_window, 0)} tokens (${profile.source})`],
    ['Token pricing ($/1M)', `In $${profile.input_per_1m} · Cached $${profile.cached_input_per_1m} · Out $${profile.output_per_1m}`],
    ['Endpoint / provider', d.endpoint_host || d.provider || 'Not recorded'],
    ['Cache read / write', `${fmt(m.cached_tokens, 0)} / ${fmt(m.cache_write_tokens, 0)}`],
    ['Reasoning / visible output', `${fmt(m.reasoning_tokens, 0)} / ${fmt(m.visible_output_tokens, 0)}`],
    ['Peak / latest context', `${fmt(m.context_peak, 0)} / ${fmt(latestCtx, 0)}`],
    ['Concurrency (client / server)', `${fmt(d.client_concurrency, 0)} / ${fmt(d.server_concurrency, 0)}`],
    ['First text / reasoning latency', `${duration(timing.first_text_s)} / ${duration(timing.first_reasoning_s)}`],
    ['Run ID / Seed', `${r.run_id || '—'} · seed ${r.seed ?? '—'}`],
  ];
  $('extraGrid').innerHTML = kvItems
    .map(([k, v]) => `<div class="kv-item"><div class="kv-k">${esc(k)}</div><div class="kv-v">${esc(v)}</div></div>`)
    .join('');

  const attempts = r.attempts || [];
  $('attemptsSummary').textContent = `Raw attempts (JSON) · ${countLabel(attempts.length, 'record')}`;
  $('attempts').textContent = JSON.stringify(attempts, null, 2);
}

export function closeInspector() {
  hideChartTooltip();
  const panel = $('inspector');
  if (!panel.open || panel.hasAttribute('data-closing')) return;
  const generation = ++closeGeneration;
  panel.setAttribute('data-closing', '');
  const finish = () => {
    if (panel.open && generation === closeGeneration) panel.close();
  };
  const transition = panel.getAnimations().find((animation) => animation.transitionProperty === 'transform');
  if (transition) transition.finished.then(finish, finish);
  else finish();
}

export function selectTask(index, opener = null) {
  hideChartTooltip();
  ui.selected = index;
  const r = selectedRun();
  if (!r) return;
  const running = isActiveRun(r);
  ui.followLive = running;
  ui.frameGroupIdx = null;
  ui.actionId = null;
  ui.showAllCalls = false;
  ui.showAllReqs = false;
  ui.highlightedReqId = null;
  const panel = $('inspector');
  ++closeGeneration;
  panel.removeAttribute('data-closing');
  if (!panel.open) {
    if (opener?.hasAttribute('data-open-index')) {
      const section = opener.closest('#batchKpis, #scenePreview');
      drawerReturnSelector = section ? `#${section.id} [data-open-index="${index}"]` : null;
    } else {
      drawerReturnSelector = `#results [data-task-key="${index}"]`;
    }
    document.body.classList.add('inspecting');
    panel.showModal();
  }
  if (!running) {
    const lastAction = actionRows(r).at(-1);
    if (lastAction) {
      ui.actionId = lastAction.id;
      ui.frameGroupIdx = nearestGroup(buildFrameGroups(r.frames), lastAction);
    }
  }
  selectPane('evidence');
  app.render();
  panel.scrollTop = 0;
  $('actionRail').querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' });
  panel.scrollTop = 0;
}

export function openPricingModal() {
  const profile = getModelProfile(ui.data);
  $('pricingModelSub').textContent = `Model: ${profile.model} · Currently using ${profile.source} rates`;
  $('cfgContextWindow').value = String(profile.context_window);
  $('cfgInputRate').value = String(profile.input_per_1m);
  $('cfgCachedRate').value = String(profile.cached_input_per_1m);
  $('cfgWriteRate').value = String(profile.cache_write_per_1m);
  $('cfgOutputRate').value = String(profile.output_per_1m);
  $('pricingDialog').showModal();
}

export function bindInspectorEvents(getVisibleRuns) {
  const panel = $('inspector');
  $('closeInspector').onclick = closeInspector;
  panel.addEventListener('cancel', (event) => { event.preventDefault(); closeInspector(); });
  panel.addEventListener('click', (event) => {
    if (event.target === panel && event.clientX < panel.getBoundingClientRect().left) closeInspector();
  });
  panel.addEventListener('close', () => {
    if (panel.open) return;
    panel.removeAttribute('data-closing');
    document.body.classList.remove('inspecting');
    app.render();
    const opener = drawerReturnSelector && document.querySelector(drawerReturnSelector);
    drawerReturnSelector = null;
    (opener || $('taskSearch')).focus({ preventScroll: true });
  });

  panel.querySelector('.inspector-tabs').addEventListener('click', (e) => {
    const b = e.target.closest('[data-pane]');
    if (b) selectPane(b.dataset.pane);
  });
  $('actionRail').addEventListener('click', (e) => {
    const b = e.target.closest('[data-action-id]');
    if (b) {
      const id = b.dataset.actionId;
      selectAction(id);
      $('actionRail').querySelector(`[data-action-id="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
    }
  });

  document.addEventListener('click', (e) => { if (e.target.closest('[data-open-pricing]')) openPricingModal(); });
  $('openPricingBtn').addEventListener('click', openPricingModal);
  $('closePricingBtn').addEventListener('click', () => $('pricingDialog').close());
  $('cancelPricingBtn').addEventListener('click', () => $('pricingDialog').close());
  $('resetPricingBtn').addEventListener('click', () => {
    clearCustomModelCfg(ui.data?.model);
    $('pricingDialog').close();
    app.render();
    showToast('Reset model pricing & context window to preset');
  });
  $('pricingForm').addEventListener('submit', (e) => {
    e.preventDefault();
    saveCustomModelCfg(ui.data?.model, {
      context_window: Number($('cfgContextWindow').value),
      input_per_1m: Number($('cfgInputRate').value),
      cached_input_per_1m: Number($('cfgCachedRate').value),
      cache_write_per_1m: Number($('cfgWriteRate').value),
      output_per_1m: Number($('cfgOutputRate').value),
    });
    $('pricingDialog').close();
    app.render();
    showToast('Updated model pricing & context window');
  });

  $('episode').addEventListener('change', (e) => selectTask(Number(e.target.value)));
  $('prevTask').addEventListener('click', () => {
    if (!ui.data) return;
    const shown = getVisibleRuns(ui.data.runs || [], getModelProfile(ui.data));
    const pool = shown.some((x) => x.index === ui.selected) ? shown : ui.data.runs || [];
    const i = pool.findIndex((x) => x.index === ui.selected);
    if (i > 0) selectTask(pool[i - 1].index);
  });
  $('nextTask').addEventListener('click', () => {
    if (!ui.data) return;
    const shown = getVisibleRuns(ui.data.runs || [], getModelProfile(ui.data));
    const pool = shown.some((x) => x.index === ui.selected) ? shown : ui.data.runs || [];
    const i = pool.findIndex((x) => x.index === ui.selected);
    if (i >= 0 && i < pool.length - 1) selectTask(pool[i + 1].index);
  });

  $('barMetricTabs').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-metric]');
    if (!btn) return;
    ui.barMetric = btn.dataset.metric;
    document.querySelectorAll('#barMetricTabs .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    const r = selectedRun();
    if (r) renderPerfChart(r);
  });
  $('followLiveBtn').addEventListener('click', () => {
    ui.followLive = !ui.followLive;
    if (ui.followLive) { ui.actionId = null; ui.frameGroupIdx = null; }
    const r = selectedRun();
    if (r) renderFrames(r);
  });
  $('frameSlider').addEventListener('input', (e) => {
    ui.followLive = false; ui.actionId = null; ui.frameGroupIdx = Number(e.target.value);
    const r = selectedRun();
    if (r) renderFrames(r);
  });
  $('framePrev').addEventListener('click', () => {
    ui.followLive = false; ui.actionId = null;
    const r = selectedRun();
    const groups = buildFrameGroups(r?.frames || []);
    if (!groups.length) return;
    const cur = ui.frameGroupIdx == null ? groups.length - 1 : ui.frameGroupIdx;
    ui.frameGroupIdx = Math.max(0, cur - 1);
    renderFrames(r);
  });
  $('frameNext').addEventListener('click', () => {
    ui.followLive = false; ui.actionId = null;
    const r = selectedRun();
    const groups = buildFrameGroups(r?.frames || []);
    if (!groups.length) return;
    const cur = ui.frameGroupIdx == null ? groups.length - 1 : ui.frameGroupIdx;
    ui.frameGroupIdx = Math.min(groups.length - 1, cur + 1);
    renderFrames(r);
  });
  $('frameLatest').addEventListener('click', () => {
    ui.followLive = true; ui.actionId = null; ui.frameGroupIdx = null;
    const r = selectedRun();
    if (r) renderFrames(r);
  });
  $('images').addEventListener('click', (e) => {
    const card = e.target.closest('[data-lightbox-src]');
    if (!card) return;
    $('lightboxImg').src = card.dataset.lightboxSrc;
    $('lightboxCaption').textContent = card.dataset.lightboxCap || '';
    $('lightbox').showModal();
  });
  $('lightbox').addEventListener('click', (e) => {
    if (e.target.closest('[data-close-lightbox]')) $('lightbox').close();
  });
  $('toolSearch').addEventListener('input', (e) => {
    ui.toolSearch = e.target.value;
    const r = selectedRun();
    if (r) renderCalls(r);
  });
  $('toggleCalls').addEventListener('click', () => {
    ui.showAllCalls = !ui.showAllCalls;
    const r = selectedRun();
    if (r) renderCalls(r);
  });
  $('reqFilter').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-filter]');
    if (!btn) return;
    ui.reqFilter = btn.dataset.filter;
    document.querySelectorAll('#reqFilter .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    const r = selectedRun();
    if (r) renderRequests(r, getModelProfile(ui.data));
  });
  $('more').addEventListener('click', () => {
    ui.showAllReqs = !ui.showAllReqs;
    const r = selectedRun();
    if (r) renderRequests(r, getModelProfile(ui.data));
  });
  $('copyAttempts').addEventListener('click', () => copyText($('attempts').textContent || '[]', 'Attempts JSON copied'));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && $('lightbox').open) { e.preventDefault(); $('lightbox').close(); return; }
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
    if (!$('inspector').open || $('lightbox').open) return;
    if (e.key === '[') $('prevTask').click();
    else if (e.key === ']') $('nextTask').click();
  });
}
