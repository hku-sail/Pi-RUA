import { icon, escapeHtml, formatDate, modelLabel } from './lib.js';

function fmtCompact(n) {
  if (n == null || Number.isNaN(Number(n))) return '—';
  const v = Number(n);
  if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (Math.abs(v) >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(Math.round(v));
}

function fmtShortDate(value) {
  if (!value) return '—';
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  return new Intl.DateTimeFormat('en-GB', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
    timeZone: 'Asia/Shanghai',
  }).format(d);
}

function runEnvKey(run) {
  if (run?.env_key) return String(run.env_key);
  const bench = String(run?.benchmark || 'unknown');
  const ts = String(run?.taskset || run?.settings?.taskset || '');
  if (!ts || ts === '—') return bench;
  return ts.includes('/') ? ts : `${bench}/${ts}`;
}

function runPassRate(run) {
  const st = run?.stats;
  if (!st) return null;
  if (typeof st.pass_rate === 'number' && Number.isFinite(st.pass_rate)) return st.pass_rate;
  if ((st.valid || 0) > 0) return (st.success || 0) / st.valid;
  return null;
}

function runTimestamp(run) {
  if (!run?.started_at) return 0;
  const t = Date.parse(run.started_at);
  return Number.isNaN(t) ? 0 : t;
}

function runTokensAndCache(run) {
  const st = run?.stats || {};
  const m = run?.metrics || {};
  const tokens =
    st.avg_tokens ??
    st.avg_total_tokens ??
    st.total_tokens ??
    m.avg_tokens ??
    m.total_tokens ??
    null;
  const rawCache =
    st.cache_hit_ratio ??
    st.cache_hit_rate ??
    m.cache_hit_ratio ??
    m.cache_hit_rate ??
    null;
  let cachePct = null;
  if (rawCache != null && Number.isFinite(Number(rawCache))) {
    const v = Number(rawCache);
    cachePct = v <= 1 ? Math.round(v * 100) : Math.round(v);
  }
  return { tokens, cachePct };
}

function statusClass(status, isRunning) {
  if (isRunning || status === 'running') return 'info';
  if (status === 'completed' || status === 'finished') return 'success';
  if (status === 'blocked' || status === 'aborted' || status === 'failed') return 'failed';
  return 'warning';
}

function statusLabel(run) {
  if (run.is_running) {
    const active = run.stats?.running || 0;
    return active ? `RUNNING (${active})` : 'RUNNING';
  }
  return String(run.status || 'unknown').toUpperCase().replace(/_/g, ' ');
}

function synthesizeEnvironments(runs) {
  const map = new Map();
  for (const run of runs || []) {
    const key = runEnvKey(run);
    let env = map.get(key);
    if (!env) {
      env = {
        env_key: key,
        benchmark: run.benchmark || key.split('/')[0] || 'unknown',
        taskset: run.taskset || run.settings?.taskset || '',
        run_count: 0,
        valid_run_count: 0,
        complete_run_count: 0,
        running_count: 0,
        best_pass_rate: null,
        best_run_id: null,
        models: [],
        protocols: [],
        latest_started_at: null,
        _modelSet: new Set(),
        _protoSet: new Set(),
      };
      map.set(key, env);
    }
    env.run_count += 1;
    const valid = run.stats?.valid || 0;
    const planned = run.stats?.planned || 0;
    if (valid > 0) env.valid_run_count += 1;
    if (planned > 0 && valid >= planned) env.complete_run_count += 1;
    if (run.is_running) env.running_count += 1;
    const rate = runPassRate(run);
    if (rate != null && (env.best_pass_rate == null || rate > env.best_pass_rate)) {
      env.best_pass_rate = rate;
      env.best_run_id = run.id;
    }
    if (run.settings?.model) env._modelSet.add(run.settings.model);
    if (run.settings?.protocol) env._protoSet.add(run.settings.protocol);
    if (run.started_at && (!env.latest_started_at || run.started_at > env.latest_started_at)) {
      env.latest_started_at = run.started_at;
    }
  }
  return [...map.values()]
    .map((e) => ({
      env_key: e.env_key,
      benchmark: e.benchmark,
      taskset: e.taskset,
      run_count: e.run_count,
      valid_run_count: e.valid_run_count,
      complete_run_count: e.complete_run_count,
      running_count: e.running_count,
      best_pass_rate: e.best_pass_rate,
      best_run_id: e.best_run_id,
      models: [...e._modelSet].sort(),
      protocols: [...e._protoSet].sort(),
      latest_started_at: e.latest_started_at,
    }))
    .sort((a, b) => (b.valid_run_count - a.valid_run_count) || (b.run_count - a.run_count) || a.env_key.localeCompare(b.env_key));
}

function methodFingerprintChips(run) {
  const s = run.settings || {};
  const chips = [];
  if (s.protocol) chips.push({ text: s.protocol, warn: false });
  if (s.sdk_tools_mode && s.sdk_tools_mode !== 'unknown' && s.sdk_tools_mode !== '—') {
    chips.push({ text: s.sdk_tools_mode, warn: false });
  }
  if (s.context_policy) chips.push({ text: `ctx=${s.context_policy}`, warn: false });
  if (s.crop_zoom) chips.push({ text: 'crop', warn: false });
  if (s.image_size) chips.push({ text: `${s.image_size}px`, warn: false });
  if (s.repeats != null && Number(s.repeats) > 0) chips.push({ text: `r${s.repeats}`, warn: false });
  if (s.oracle_assisted || run.oracle_assisted) chips.push({ text: 'oracle', warn: true });
  if (!chips.length) return '<span class="muted">—</span>';
  return `<div class="settings-chips bench-method-chips">${chips
    .map((c) => `<span class="setting-chip ${c.warn ? 'warn-chip' : ''}">${escapeHtml(c.text)}</span>`)
    .join('')}</div>`;
}

function deltaPillHtml(rate, baseRate, isBase) {
  if (isBase) return '<span class="delta-pill base">Baseline</span>';
  if (rate == null || baseRate == null) return '<span class="muted">—</span>';
  const diffPp = (rate - baseRate) * 100;
  if (Math.abs(diffPp) < 0.05) return '<span class="delta-pill neutral">0.0pp</span>';
  if (diffPp > 0) return `<span class="delta-pill good">+${diffPp.toFixed(1)}pp</span>`;
  return `<span class="delta-pill bad">${diffPp.toFixed(1)}pp</span>`;
}

export function filterAndSortBenchRuns(runs, benchState) {
  const st = benchState || {};
  const q = String(st.search || '').trim().toLowerCase();
  const filtered = (runs || []).filter((run) => {
    const valid = run.stats?.valid || 0;
    const planned = run.stats?.planned || 0;
    if (st.hideZeroValid && valid <= 0) return false;
    if (st.completeOnly && !(planned > 0 && valid === planned)) return false;
    if (st.model && st.model !== 'all' && (run.settings?.model || '') !== st.model) return false;
    if (st.protocol && st.protocol !== 'all' && (run.settings?.protocol || '') !== st.protocol) return false;
    if (q) {
      const s = run.settings || {};
      const hay = [
        run.name,
        run.label,
        run.tag,
        run.note,
        run.description,
        run.status,
        s.model,
        s.model_alias,
        s.reasoning_effort,
        s.protocol,
        s.sdk_tools_mode,
        s.context_policy,
        s.baseline,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const sortMode = st.sort || 'pass_desc';
  const compareByPass = (a, b) => {
    const ra = runPassRate(a);
    const rb = runPassRate(b);
    if ((ra == null) !== (rb == null)) return ra == null ? 1 : -1;
    if (ra != null && rb != null && Math.abs(rb - ra) > 1e-9) return rb - ra;
    const va = a.stats?.valid || 0;
    const vb = b.stats?.valid || 0;
    if (vb !== va) return vb - va;
    return runTimestamp(b) - runTimestamp(a);
  };

  if (sortMode === 'newest') {
    return [...filtered].sort((a, b) => runTimestamp(b) - runTimestamp(a));
  }
  if (sortMode === 'model') {
    const bestByModel = new Map();
    for (const r of filtered) {
      const m = r.settings?.model || 'Unknown model';
      const rate = runPassRate(r);
      const prev = bestByModel.get(m);
      if (rate != null && (prev == null || rate > prev)) bestByModel.set(m, rate);
    }
    return [...filtered].sort((a, b) => {
      const ma = a.settings?.model || 'Unknown model';
      const mb = b.settings?.model || 'Unknown model';
      if (ma !== mb) {
        const ba = bestByModel.get(ma);
        const bb = bestByModel.get(mb);
        if ((ba == null) !== (bb == null)) return ba == null ? 1 : -1;
        if (ba != null && bb != null && Math.abs(bb - ba) > 1e-9) return bb - ba;
        return ma.localeCompare(mb);
      }
      return compareByPass(a, b);
    });
  }
  return [...filtered].sort(compareByPass);
}

function renderRunRow(run, { checked, isBase, baseRate }) {
  const s = run.settings || {};
  const st = run.stats || {};
  const valid = st.valid || 0;
  const planned = st.planned || 0;
  const success = st.success || 0;
  const invalid = st.invalid || 0;
  const rate = runPassRate(run);
  const ratePct = rate != null ? rate * 100 : null;
  const { tokens, cachePct } = runTokensAndCache(run);

  const subParts = [];
  if (run.note) subParts.push(run.note);
  else if (run.description) subParts.push(run.description);

  const completenessText = planned > 0 ? `${valid}/${planned}` : `${valid} valid`;
  const modelText = s.model ? modelLabel(s.model) : '—';

  return `<tr class="${checked ? 'run-row-selected' : ''} ${isBase ? 'bench-row-baseline' : ''} ${run.archived_ui ? 'run-row-archived' : ''}" data-run-row="${escapeHtml(run.id)}">
    <td class="run-check-cell">
      <input type="checkbox" data-action="toggle-run-select" data-run-id="${escapeHtml(run.id)}" ${checked ? 'checked' : ''} aria-label="Select ${escapeHtml(run.name)}">
    </td>
    <td class="bench-pin-cell">
      <button type="button" class="pin-toggle ${run.pinned ? 'pinned' : ''}" data-action="toggle-run-pin" data-run-id="${escapeHtml(run.id)}" title="${run.pinned ? 'Unpin' : 'Pin run'}">${run.pinned ? '★' : '☆'}</button>
    </td>
    <td class="bench-exp-cell">
      <div class="run-title-row">
        <button type="button" class="link-button mono run-id-label" data-action="inspect-single-run" data-run-id="${escapeHtml(run.id)}" title="Open run episodes">${escapeHtml(run.name)}</button>
        ${isBase ? '<span class="bench-base-badge">BASELINE</span>' : ''}
        ${run.tag ? `<span class="run-tag-pill">${escapeHtml(run.tag)}</span>` : ''}
      </div>
      ${subParts.length ? `<div class="run-sub-meta bench-note-preview" title="${escapeHtml(subParts[0])}">${escapeHtml(subParts[0])}</div>` : ''}
    </td>
    <td class="bench-model-cell">
      <div class="mono bench-model-name" title="${escapeHtml(s.model || '')}">${escapeHtml(modelText)}</div>
      ${s.reasoning_effort ? `<div class="bench-effort-tag mono">effort=${escapeHtml(s.reasoning_effort)}</div>` : ''}
    </td>
    <td>${methodFingerprintChips(run)}</td>
    <td class="bench-status-cell">
      <div class="bench-status-stack">
        <span class="status-badge ${statusClass(run.status, run.is_running)}">${escapeHtml(statusLabel(run))}</span>
        <span class="bench-completeness mono">${escapeHtml(completenessText)}${invalid > 0 ? ` <span class="bench-inv-pill">${escapeHtml(invalid)} inv</span>` : ''}</span>
      </div>
    </td>
    <td class="bench-rate-cell">
      ${ratePct != null
        ? `<div class="bench-rate-top mono"><strong>${ratePct.toFixed(1)}%</strong><span class="muted">${escapeHtml(success)}/${escapeHtml(valid)}</span></div>
           <div class="bench-rate-bar" aria-hidden="true"><div class="bench-rate-fill ${ratePct >= 75 ? 'high' : ratePct >= 40 ? 'mid' : 'low'}" style="width:${Math.max(2, Math.min(100, ratePct))}%"></div></div>`
        : `<span class="muted mono">${st.running > 0 ? `${escapeHtml(st.running)} running` : '—'}</span>`}
    </td>
    <td class="bench-delta-cell nowrap">${deltaPillHtml(rate, baseRate, isBase)}</td>
    <td class="bench-tok-cell mono nowrap">
      ${tokens != null
        ? `<div>${escapeHtml(fmtCompact(tokens))}</div>${cachePct != null ? `<div class="bench-cache-sub">${cachePct}% cache</div>` : ''}`
        : '<span class="muted">—</span>'}
    </td>
    <td class="mono nowrap bench-date-cell">${escapeHtml(formatDate(run.started_at))}</td>
    <td class="nowrap bench-actions-cell">
      <div class="bench-row-actions">
        <button type="button" class="button small ${isBase ? 'base-active' : 'ghost'}" data-action="set-bench-baseline" data-run-id="${escapeHtml(run.id)}" title="${isBase ? 'Active baseline' : 'Set as comparison baseline'}">${isBase ? 'Base ✓' : 'Set Base'}</button>
        <button type="button" class="button small ghost" data-action="edit-run-meta" data-run-id="${escapeHtml(run.id)}">Comment</button>
        <button type="button" class="button small ghost" data-action="inspect-single-run" data-run-id="${escapeHtml(run.id)}">Open</button>
      </div>
    </td>
  </tr>`;
}

export function renderBenchmarksView(runs, environments, selectedRunIds, benchState = {}) {
  const allRuns = Array.isArray(runs) ? runs : [];
  const selectedIds = Array.isArray(selectedRunIds) ? selectedRunIds : [];
  const selectedSet = new Set(selectedIds);
  const st = {
    envKey: benchState.envKey || '',
    benchFilter: benchState.benchFilter || 'all',
    model: benchState.model || 'all',
    protocol: benchState.protocol || 'all',
    search: benchState.search || '',
    hideZeroValid: Boolean(benchState.hideZeroValid),
    completeOnly: Boolean(benchState.completeOnly),
    sort: benchState.sort || 'pass_desc',
    baselineId: benchState.baselineId || null,
  };

  const allEnvs =
    Array.isArray(environments) && environments.length
      ? environments
      : synthesizeEnvironments(allRuns);

  const benchmarks = [...new Set(allEnvs.map((e) => e.benchmark).filter(Boolean))].sort();
  const visibleEnvs =
    st.benchFilter && st.benchFilter !== 'all'
      ? allEnvs.filter((e) => e.benchmark === st.benchFilter)
      : allEnvs;

  const activeEnv =
    visibleEnvs.find((e) => e.env_key === st.envKey) ||
    allEnvs.find((e) => e.env_key === st.envKey) ||
    visibleEnvs[0] ||
    allEnvs[0] ||
    null;
  const activeEnvKey = activeEnv ? activeEnv.env_key : '';

  const envRunsAll = activeEnvKey
    ? allRuns.filter((r) => runEnvKey(r) === activeEnvKey)
    : allRuns;
  const activeEnvRuns = envRunsAll.filter((r) => !r.archived_ui);
  const envRuns = activeEnvRuns.length ? activeEnvRuns : envRunsAll;

  const modelCounts = new Map();
  const protoCounts = new Map();
  for (const r of envRuns) {
    if (r.settings?.model) modelCounts.set(r.settings.model, (modelCounts.get(r.settings.model) || 0) + 1);
    if (r.settings?.protocol) protoCounts.set(r.settings.protocol, (protoCounts.get(r.settings.protocol) || 0) + 1);
  }
  const modelsInEnv = [...modelCounts.keys()].sort();
  const protosInEnv = [...protoCounts.keys()].sort();

  const visibleRuns = filterAndSortBenchRuns(envRuns, st);

  const baselineRunInEnv = st.baselineId ? envRuns.find((r) => r.id === st.baselineId) : null;
  const baselineRunAny = st.baselineId ? allRuns.find((r) => r.id === st.baselineId) : null;
  const baseRate = baselineRunInEnv ? runPassRate(baselineRunInEnv) : null;

  const benchPillsHtml =
    benchmarks.length > 1
      ? `<div class="bench-pill-row" role="group" aria-label="Filter environments by benchmark">
          <button type="button" class="bench-pill ${st.benchFilter === 'all' ? 'active' : ''}" data-bench-filter="benchmark" data-benchmark="all" data-value="all" value="all" aria-pressed="${st.benchFilter === 'all'}">All benchmarks <span class="mono">${allEnvs.length}</span></button>
          ${benchmarks
            .map((b) => {
              const cnt = allEnvs.filter((e) => e.benchmark === b).length;
              const active = st.benchFilter === b;
              return `<button type="button" class="bench-pill ${active ? 'active' : ''}" data-bench-filter="benchmark" data-benchmark="${escapeHtml(b)}" data-value="${escapeHtml(b)}" value="${escapeHtml(b)}" aria-pressed="${active}">${escapeHtml(b)} <span class="mono">${cnt}</span></button>`;
            })
            .join('')}
        </div>`
      : '';

  const envCardsHtml = visibleEnvs.length
    ? `<div class="bench-env-grid">${visibleEnvs
        .map((env) => {
          const isActive = env.env_key === activeEnvKey;
          const bestPct =
            env.best_pass_rate != null && Number.isFinite(Number(env.best_pass_rate))
              ? `${Math.round(Number(env.best_pass_rate) * 100)}%`
              : null;
          const modelCount = Array.isArray(env.models) ? env.models.length : 0;
          return `<button type="button" class="bench-env-card ${isActive ? 'active' : ''}" data-action="select-bench-env" data-env-key="${escapeHtml(env.env_key)}" aria-pressed="${isActive}">
            <div class="bench-env-card-top">
              <span class="bench-env-key mono" title="${escapeHtml(env.env_key)}">${escapeHtml(env.env_key)}</span>
              ${bestPct != null
                ? `<span class="bench-best-badge mono">Best ${bestPct}</span>`
                : '<span class="bench-best-badge muted mono">No valid</span>'}
            </div>
            <div class="bench-env-card-mid mono">
              <span><strong>${escapeHtml(env.valid_run_count ?? 0)}</strong> valid / ${escapeHtml(env.run_count ?? 0)}</span>
              ${env.running_count > 0 ? `<span class="bench-live-tag">${escapeHtml(env.running_count)} live</span>` : ''}
            </div>
            <div class="bench-env-card-foot">
              <span>${modelCount} ${modelCount === 1 ? 'model' : 'models'}</span>
              <span class="mono">${escapeHtml(fmtShortDate(env.latest_started_at))}</span>
            </div>
          </button>`;
        })
        .join('')}</div>`
    : `<div class="card bench-empty-env"><div class="card-body muted">No benchmark environments discovered yet.</div></div>`;

  const selectedChipsHtml = selectedIds
    .map((id) => {
      const r = allRuns.find((x) => x.id === id);
      const label = r ? r.name : id;
      const isBase = st.baselineId && st.baselineId === id;
      return `<span class="selected-run-chip ${isBase ? 'is-baseline' : ''}">
        ${isBase ? '<span class="bench-chip-base">BASE</span>' : ''}
        <span class="mono">${escapeHtml(label)}</span>
        <button type="button" data-action="toggle-run-select" data-run-id="${escapeHtml(id)}" aria-label="Remove ${escapeHtml(label)}">×</button>
      </span>`;
    })
    .join('');

  const baselineChipHtml = baselineRunAny
    ? `<span class="bench-baseline-pill" title="Active comparison baseline">
        <span class="bench-baseline-label">Baseline:</span>
        <strong class="mono">${escapeHtml(baselineRunAny.name)}</strong>
        <button type="button" data-action="clear-bench-baseline" aria-label="Clear baseline" title="Clear baseline">×</button>
      </span>`
    : '';

  let tbodyHtml = '';
  if (!visibleRuns.length) {
    tbodyHtml = `<tr><td colspan="11"><div class="empty-state bench-empty-table">${icon('search')}<div>No runs match the current filters in <span class="mono">${escapeHtml(activeEnvKey || 'this view')}</span>.<br><span class="tertiary">Try clearing search, unchecking "Hide 0-valid" or "Complete only", or switching environments.</span></div></div></td></tr>`;
  } else if (st.sort === 'model') {
    const groups = [];
    const byModel = new Map();
    for (const run of visibleRuns) {
      const m = run.settings?.model || 'Unknown model';
      if (!byModel.has(m)) {
        const g = { model: m, runs: [] };
        byModel.set(m, g);
        groups.push(g);
      }
      byModel.get(m).runs.push(run);
    }
    tbodyHtml = groups
      .map((g) => {
        const rates = g.runs.map(runPassRate).filter((x) => x != null);
        const best = rates.length ? Math.max(...rates) : null;
        const headerRow = `<tr class="bench-group-row">
          <td colspan="11">
            <div class="bench-group-head">
              <strong class="mono">${escapeHtml(modelLabel(g.model))}</strong>
              <span class="bench-group-meta">${g.runs.length} ${g.runs.length === 1 ? 'run' : 'runs'}</span>
              ${best != null ? `<span class="bench-best-badge mono">Best ${(best * 100).toFixed(1)}%</span>` : ''}
            </div>
          </td>
        </tr>`;
        const rows = g.runs
          .map((run) =>
            renderRunRow(run, {
              checked: selectedSet.has(run.id),
              isBase: Boolean(st.baselineId && run.id === st.baselineId),
              baseRate,
            }),
          )
          .join('');
        return headerRow + rows;
      })
      .join('');
  } else {
    tbodyHtml = visibleRuns
      .map((run) =>
        renderRunRow(run, {
          checked: selectedSet.has(run.id),
          isBase: Boolean(st.baselineId && run.id === st.baselineId),
          baseRate,
        }),
      )
      .join('');
  }

  return `<header class="page-header">
      <div class="page-heading">
        <div class="eyebrow">${icon('compare')}BENCHMARK LEADERBOARD · SAME-ENVIRONMENT COMPARISON</div>
        <h1 class="page-title">Benchmarks</h1>
        <p class="page-subtitle">Rank and compare methods within the same <span class="mono">benchmark/taskset</span> environment. Pick a baseline to inspect pass-rate deltas and select up to 8 runs for side-by-side task &amp; trace comparison.</p>
      </div>
      <div class="page-actions">
        <button type="button" class="button" data-action="refresh-runs">${icon('refresh')}Refresh runs</button>
        <a class="button" href="#/runs">All Experiments →</a>
      </div>
    </header>

    <section class="bench-env-strip" aria-label="Benchmark environments">
      ${benchPillsHtml}
      ${envCardsHtml}
    </section>

    <div class="runs-compare-bar card bench-compare-bar">
      <div class="runs-compare-bar-inner">
        <div class="runs-compare-left">
          <strong>Selected (${selectedIds.length}/8):</strong>
          ${baselineChipHtml}
          <div class="selected-run-chips">${selectedChipsHtml || '<span class="muted">Check methods below or pick top 4 to compare side-by-side</span>'}</div>
        </div>
        <div class="runs-compare-actions">
          <button type="button" class="button small primary" data-action="compare-from-benchmarks" data-baseline-id="${escapeHtml(st.baselineId || '')}" ${selectedIds.length < 1 ? 'disabled' : ''}>Compare ${selectedIds.length} ${selectedIds.length === 1 ? 'method' : 'methods'} →</button>
          <button type="button" class="button small" data-action="select-top-bench-runs" data-env-key="${escapeHtml(activeEnvKey)}" ${visibleRuns.length ? '' : 'disabled'}>Pick top 4 in view</button>
          <button type="button" class="button small ghost" data-action="clear-selected-runs" ${selectedIds.length < 1 ? 'disabled' : ''}>Clear</button>
        </div>
      </div>
    </div>

    <div class="runs-filter-bar bench-filter-bar">
      <input class="filter-input" type="search" data-bench-filter="search" placeholder="Search run, method, tag, note…" value="${escapeHtml(st.search)}">
      <select class="filter-select" data-bench-filter="model" aria-label="Filter by model">
        <option value="all" ${st.model === 'all' ? 'selected' : ''}>All models (${modelsInEnv.length})</option>
        ${modelsInEnv
          .map((m) => `<option value="${escapeHtml(m)}" ${st.model === m ? 'selected' : ''}>${escapeHtml(modelLabel(m))} (${modelCounts.get(m)})</option>`)
          .join('')}
      </select>
      <select class="filter-select" data-bench-filter="protocol" aria-label="Filter by protocol">
        <option value="all" ${st.protocol === 'all' ? 'selected' : ''}>All protocols (${protosInEnv.length})</option>
        ${protosInEnv
          .map((p) => `<option value="${escapeHtml(p)}" ${st.protocol === p ? 'selected' : ''}>${escapeHtml(p)} (${protoCounts.get(p)})</option>`)
          .join('')}
      </select>
      <select class="filter-select" data-bench-filter="sort" aria-label="Sort leaderboard">
        <option value="pass_desc" ${st.sort === 'pass_desc' ? 'selected' : ''}>Highest pass rate</option>
        <option value="newest" ${st.sort === 'newest' ? 'selected' : ''}>Newest first</option>
        <option value="model" ${st.sort === 'model' ? 'selected' : ''}>Group by model</option>
      </select>
      <label class="bench-check"><input type="checkbox" data-bench-filter="hideZeroValid" ${st.hideZeroValid ? 'checked' : ''}> Hide 0-valid</label>
      <label class="bench-check"><input type="checkbox" data-bench-filter="completeOnly" ${st.completeOnly ? 'checked' : ''}> Complete only (valid=planned)</label>
      <span class="runs-count-meta muted">${visibleRuns.length} of ${envRuns.length} runs in <span class="mono">${escapeHtml(activeEnvKey || 'all')}</span></span>
    </div>

    <section class="card">
      <div class="table-wrap">
        <table class="runs-table bench-table">
          <thead>
            <tr>
              <th class="run-check-cell"></th>
              <th class="bench-pin-cell"></th>
              <th>Experiment / Tag / Note</th>
              <th>Model</th>
              <th>Method Fingerprint</th>
              <th>Completeness &amp; Status</th>
              <th>Valid Pass Rate</th>
              <th>Δ vs Baseline${baseRate == null ? '<div class="bench-th-hint">Pick a baseline</div>' : ''}</th>
              <th>Tokens / Cache</th>
              <th>Started</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${tbodyHtml}</tbody>
        </table>
      </div>
    </section>`;
}
