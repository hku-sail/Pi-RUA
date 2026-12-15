import { icon, escapeHtml, formatDuration, modelLabel } from './lib.js';
import { fmtCompact } from '../shared/format.js';
import {
  cellForRun,
  cellPassRate,
  computeVsBaselineCounts,
  fmtCachePct,
  fmtNum,
  fmtPct,
  methodColor,
  renderDeltaPill,
  renderPassRateBars,
  renderTaskMatrixRows,
  runIdOf,
  runSummaryOf,
} from '../shared/compare_matrix.js';
import { renderComparison } from './views-study.js';

function renderCompareState(title, bodyHtml, actionsHtml = '') {
  return `<header class="page-header">
      <div class="page-heading">
        <div class="eyebrow">${icon('compare')}CROSS-METHOD COMPARISON · DELTA VS BASELINE</div>
        <h1 class="page-title">${escapeHtml(title)}</h1>
      </div>
      ${actionsHtml ? `<div class="page-actions">${actionsHtml}</div>` : ''}
    </header>
    ${bodyHtml}`;
}

function renderHarnessDiffCard(compareData, runs, baseIdx, ui) {
  const allDiffs = Array.isArray(compareData.harness_diff) ? compareData.harness_diff : [];
  if (!allDiffs.length) return '';
  const changedDiffCount = allDiffs.filter((row) => Boolean(row.differs ?? row.changed)).length;
  const dq = ui.diffSearch.trim().toLowerCase();
  const visibleDiffs = allDiffs.filter((row) => {
    const isChanged = Boolean(row.differs ?? row.changed);
    if (ui.diffMode === 'changed' && !isChanged) return false;
    if (dq) {
      const vals = Array.isArray(row.values) ? row.values : Object.values(row.values || {});
      const hay = `${row.plane || ''} ${row.field || row.key || ''} ${vals.join(' ')}`.toLowerCase();
      if (!hay.includes(dq)) return false;
    }
    return true;
  });

  const diffRowsHtml = visibleDiffs
    .map((row) => {
      const isChanged = Boolean(row.differs ?? row.changed);
      const plane = row.plane || 'Resolved';
      const planeCls = String(plane).toLowerCase().includes('eff') ? 'effective' : 'resolved';
      const field = row.field || row.key || '—';
      const cells = runs
        .map((run, idx) => {
          const rid = runIdOf(run);
          const rawVal = Array.isArray(row.values) ? row.values[idx] : row.values?.[rid];
          const text =
            rawVal === null || rawVal === undefined || rawVal === ''
              ? '—'
              : typeof rawVal === 'object'
                ? JSON.stringify(rawVal)
                : String(rawVal);
          return `<td class="mono cmp-diff-val ${idx === baseIdx ? 'cmp-col-baseline' : ''}">${text === '—' ? '<span class="muted">—</span>' : escapeHtml(text)}</td>`;
        })
        .join('');
      return `<tr class="${isChanged ? 'cmp-diff-changed' : ''}">
        <td><span class="cmp-plane-badge ${planeCls}">${escapeHtml(plane)}</span></td>
        <td class="mono cmp-diff-field">${escapeHtml(field)}</td>
        ${cells}
      </tr>`;
    })
    .join('');

  return `<section class="card cmp-section">
    <div class="card-header cmp-card-header-wrap">
      <div class="card-title">${icon('protocol')}Method / Harness Diff <span class="card-meta mono">(${changedDiffCount} changed / ${allDiffs.length} fields)</span></div>
      <div class="cmp-header-controls">
        <input class="filter-input cmp-diff-search" type="search" data-compare-filter="diffSearch" placeholder="Filter fields or values…" value="${escapeHtml(ui.diffSearch)}">
        <div class="segmented" role="group" aria-label="Harness diff visibility">
          <button type="button" class="segment ${ui.diffMode === 'changed' ? 'active' : ''}" data-action="compare-diff-mode" data-mode="changed" aria-pressed="${ui.diffMode === 'changed'}">Changed only (${changedDiffCount})</button>
          <button type="button" class="segment ${ui.diffMode === 'all' ? 'active' : ''}" data-action="compare-diff-mode" data-mode="all" aria-pressed="${ui.diffMode === 'all'}">All fields (${allDiffs.length})</button>
        </div>
      </div>
    </div>
    <div class="table-wrap">
      <table class="cmp-diff-table">
        <thead>
          <tr>
            <th>Plane</th>
            <th>Field</th>
            ${runs
              .map((r, idx) => `<th class="${idx === baseIdx ? 'cmp-col-baseline' : ''}"><span class="cmp-th-method"><span class="cmp-color-dot" style="background:${methodColor(idx)}"></span><span class="mono">${escapeHtml(r.name || runIdOf(r))}</span>${idx === baseIdx ? '<span class="bench-base-badge">BASE</span>' : ''}</span></th>`)
              .join('')}
          </tr>
        </thead>
        <tbody>${diffRowsHtml || `<tr><td colspan="${runs.length + 2}" class="muted cmp-empty-row">${changedDiffCount === 0 && ui.diffMode === 'changed' ? 'All compared runs share identical harness settings. Switch to "All fields" to inspect.' : 'No fields match your search.'}</td></tr>`}</tbody>
      </table>
    </div>
  </section>`;
}

function renderSuiteBreakdownCard(compareData, runs, baseIdx, baseRunId) {
  const suites = Array.isArray(compareData.suites) ? compareData.suites : [];
  if (suites.length <= 1) return '';
  return `<section class="card cmp-section">
    <div class="card-header">
      <div class="card-title">${icon('layers')}Suite Breakdown</div>
      <span class="card-meta">${suites.length} suites · valid pass rate + Δ vs baseline</span>
    </div>
    <div class="table-wrap">
      <table class="cmp-suite-table">
        <thead>
          <tr>
            <th>Suite</th>
            ${runs
              .map((r, idx) => `<th class="num ${idx === baseIdx ? 'cmp-col-baseline' : ''}"><span class="cmp-th-method"><span class="cmp-color-dot" style="background:${methodColor(idx)}"></span><span class="mono">${escapeHtml(r.name || runIdOf(r))}</span>${idx === baseIdx ? '<span class="bench-base-badge">BASE</span>' : ''}</span></th>`)
              .join('')}
          </tr>
        </thead>
        <tbody>
          ${suites
            .map((suiteRow) => {
              const baseRate = cellPassRate(cellForRun(suiteRow, baseRunId, baseIdx));
              return `<tr>
                <td class="mono cmp-suite-name"><strong>${escapeHtml(suiteRow.suite || 'default')}</strong></td>
                ${runs
                  .map((r, idx) => {
                    const c = cellForRun(suiteRow, runIdOf(r), idx);
                    const isBase = idx === baseIdx;
                    if (!c || ((c.valid || 0) === 0 && (c.invalid || 0) === 0)) {
                      return `<td class="num muted ${isBase ? 'cmp-col-baseline' : ''}">—</td>`;
                    }
                    const rate = cellPassRate(c);
                    const tok = c.avg_tokens ?? c.total_tokens ?? null;
                    const rnd = c.avg_rounds ?? null;
                    const sub = [tok != null ? fmtCompact(tok) : '', rnd != null ? `${fmtNum(rnd, 1)}r` : ''].filter(Boolean).join(' · ');
                    return `<td class="num mono ${isBase ? 'cmp-col-baseline' : ''}">
                      <div><strong>${escapeHtml(c.success ?? 0)}/${escapeHtml(c.valid ?? 0)}</strong> (${rate != null ? `${Math.round(rate * 100)}%` : '—'}) ${renderDeltaPill(rate, baseRate, 'pp', { isBase })}</div>
                      ${sub ? `<div class="bench-cache-sub">${escapeHtml(sub)}</div>` : ''}
                    </td>`;
                  })
                  .join('')}
              </tr>`;
            })
            .join('')}
        </tbody>
      </table>
    </div>
  </section>`;
}

export function renderTraceCompare(compareData, compareUiState = {}, fallbackStudy = null) {
  const ui = {
    loading: Boolean(compareUiState.loading),
    error: compareUiState.error || null,
    taskFilter: compareUiState.taskFilter || 'all',
    diffMode: compareUiState.diffMode || 'changed',
    diffSearch: compareUiState.diffSearch || '',
    suiteFilter: compareUiState.suiteFilter || 'all',
  };

  if (ui.loading) {
    return renderCompareState(
      'Method Comparison',
      `<section class="card cmp-state-card"><div class="loading-panel"><div class="boot-spinner"></div><div><strong>Computing cross-method comparison…</strong></div><div class="muted">Aligning tasks, calculating deltas vs baseline, and diffing harness configurations.</div></div></section>`,
    );
  }

  if (ui.error) {
    return renderCompareState(
      'Method Comparison',
      `<section class="card cmp-state-card cmp-error-card"><div class="card-body"><h2 class="cmp-error-title">Could not load method comparison</h2><p class="muted">${escapeHtml(ui.error)}</p><div class="cmp-error-actions"><button type="button" class="button primary" data-action="go-benchmarks">Pick from Benchmarks</button><a class="button" href="#/runs">All Experiments</a></div></div></section>`,
    );
  }

  if (!compareData || !Array.isArray(compareData.runs) || !compareData.runs.length) {
    if (fallbackStudy && Array.isArray(fallbackStudy.aggregates) && fallbackStudy.aggregates.length) {
      return renderComparison(fallbackStudy);
    }
    return renderCompareState(
      'Method Comparison',
      `<section class="card cmp-state-card"><div class="empty-state">${icon('compare')}<div>No comparison runs selected yet.<br><span class="tertiary">Choose methods from the same benchmark environment to compare them head-to-head.</span></div></div></section>`,
      `<button type="button" class="button primary" data-action="go-benchmarks">Pick from Benchmarks</button>`,
    );
  }

  const runs = compareData.runs;
  let baseIdx = runs.findIndex((r) => Boolean(r.is_baseline) || (compareData.baseline_id && runIdOf(r) === compareData.baseline_id));
  if (baseIdx < 0) baseIdx = 0;

  const baseRun = runs[baseIdx];
  const baseRunId = runIdOf(baseRun);
  const summaries = runs.map((r, idx) => runSummaryOf(r, compareData, idx));
  const baseSummary = summaries[baseIdx];
  const tasks = Array.isArray(compareData.tasks) ? compareData.tasks : [];

  const envKeys = Array.isArray(compareData.env_keys) && compareData.env_keys.length
    ? compareData.env_keys
    : [
        ...new Set(
          runs
            .map((r) => {
              if (r.env_key) return r.env_key;
              if (r.taskset) return String(r.taskset).includes('/') ? String(r.taskset) : (r.benchmark ? `${r.benchmark}/${r.taskset}` : String(r.taskset));
              return r.benchmark || '';
            })
            .filter(Boolean),
        ),
      ];
  const primaryEnvKey = envKeys[0] || '';

  const headerHtml = `<header class="page-header">
    <div class="page-heading">
      <div class="eyebrow">${icon('compare')}CROSS-METHOD COMPARISON · DELTA VS BASELINE</div>
      <h1 class="page-title">Method Comparison</h1>
      <p class="page-subtitle">
        ${envKeys.length ? `<span class="mono">${escapeHtml(envKeys.join(' · '))}</span> · ` : ''}
        ${runs.length} ${runs.length === 1 ? 'method' : 'methods'} · Baseline: <strong class="mono">${escapeHtml(baseRun.name || baseRunId)}</strong>
      </p>
    </div>
    <div class="page-actions">
      <button type="button" class="button" data-action="go-benchmarks" data-env-key="${escapeHtml(primaryEnvKey)}">+ Pick from Benchmarks</button>
      <button type="button" class="button" data-action="copy-compare-cli">${icon('copy')}Copy ./exp compare CLI</button>
      <button type="button" class="button" data-action="export-compare-json">${icon('download')}Export JSON</button>
    </div>
  </header>`;

  const methodChipsHtml = runs
    .map((run, idx) => {
      const rid = runIdOf(run);
      const isBase = idx === baseIdx;
      return `<div class="cmp-method-chip ${isBase ? 'is-baseline' : ''}">
        <span class="cmp-color-dot" style="background:${methodColor(idx)}"></span>
        <span class="cmp-chip-name mono" title="${escapeHtml(run.name || rid)}">${escapeHtml(run.name || rid)}</span>
        ${run.tag ? `<span class="run-tag-pill">${escapeHtml(run.tag)}</span>` : ''}
        ${isBase
          ? '<span class="bench-base-badge">BASELINE</span>'
          : `<button type="button" class="cmp-set-base-btn" data-action="set-compare-baseline" data-run-id="${escapeHtml(rid)}" title="Set as baseline">Set Base</button>`}
        ${runs.length > 1
          ? `<button type="button" class="cmp-chip-remove" data-action="remove-selected-run" data-run-id="${escapeHtml(rid)}" aria-label="Remove ${escapeHtml(run.name || rid)}" title="Remove from comparison">×</button>`
          : ''}
      </div>`;
    })
    .join('');

  const methodsBarHtml = `<section class="card cmp-methods-bar">
    <div class="cmp-methods-bar-inner">
      <span class="cmp-methods-label">Compared methods (${runs.length}):</span>
      <div class="cmp-method-chips">${methodChipsHtml}</div>
    </div>
  </section>`;

  const warnings = Array.isArray(compareData.warnings) ? compareData.warnings : [];
  const warningsHtml = warnings.length
    ? `<div class="cmp-warnings" role="status">${warnings
        .map((w) => `<div class="cmp-warning-item">${icon('info')}<span>${escapeHtml(typeof w === 'string' ? w : w?.message || w?.text || JSON.stringify(w))}</span></div>`)
        .join('')}</div>`
    : '';

  const baseLinePct = baseSummary.passRate != null ? Math.max(0, Math.min(100, baseSummary.passRate * 100)) : null;
  const vsBaseCounts = computeVsBaselineCounts(runs, baseIdx, tasks);

  const h2hRowsHtml = runs
    .map((run, idx) => {
      const rid = runIdOf(run);
      const s = summaries[idx];
      const isBase = idx === baseIdx;
      const model = run.model || run.settings?.model || '';
      const protocol = run.protocol || run.settings?.protocol || '';
      const isOracle = Boolean(run.oracle_assisted || run.settings?.oracle_assisted);
      const cacheTxt = fmtCachePct(s.cacheHitRatio);
      const vs = vsBaseCounts[idx];
      const vsHtml = isBase
        ? '<span class="delta-pill base">Reference</span>'
        : `<div class="cmp-vs-pills mono">
            <span class="delta-pill good" title="Tasks improved vs baseline">+${vs.improved}</span>
            <span class="delta-pill bad" title="Tasks regressed vs baseline">-${vs.regressed}</span>
            <span class="delta-pill neutral" title="Tasks tied with baseline">=${vs.same}</span>
          </div>`;

      return `<tr class="${isBase ? 'bench-row-baseline' : ''}">
        <td class="cmp-h2h-method">
          <div class="run-title-row">
            <span class="cmp-color-dot" style="background:${methodColor(idx)}"></span>
            <strong class="mono run-id-label">${escapeHtml(run.name || rid)}</strong>
            ${isBase ? '<span class="bench-base-badge">BASELINE</span>' : ''}
            ${run.tag ? `<span class="run-tag-pill">${escapeHtml(run.tag)}</span>` : ''}
            ${isOracle ? '<span class="setting-chip warn-chip">oracle</span>' : ''}
          </div>
          <div class="cmp-h2h-sub">
            <span class="mono muted">${escapeHtml([model ? modelLabel(model) : '', protocol].filter(Boolean).join(' · ') || '—')}</span>
            <span class="cmp-h2h-inline-actions">
              ${!isBase ? `<button type="button" class="link-button" data-action="set-compare-baseline" data-run-id="${escapeHtml(rid)}">Set Base</button>` : ''}
              <button type="button" class="link-button muted" data-action="edit-run-meta" data-run-id="${escapeHtml(rid)}">Comment</button>
            </span>
          </div>
        </td>
        <td class="num mono">
          <strong>${fmtPct(s.passRate)}</strong>
          <div class="cmp-cell-sub muted">${s.success}/${s.valid} ${renderDeltaPill(s.passRate, baseSummary.passRate, 'pp', { isBase })}</div>
        </td>
        <td class="num mono">
          ${s.sharedAcc != null && s.sharedTasks > 0
            ? `<strong>${fmtPct(s.sharedAcc)}</strong><div class="cmp-cell-sub muted">${s.sharedTasks} tasks ${renderDeltaPill(s.sharedAcc, baseSummary.sharedAcc, 'pp', { isBase })}</div>`
            : '<span class="muted">—</span>'}
        </td>
        <td class="num">${vsHtml}</td>
        <td class="num mono ${s.invalid > 0 ? 'warning-text' : 'muted'}">${s.invalid}</td>
        <td class="num mono">${fmtNum(s.avgSteps, 1)} ${renderDeltaPill(s.avgSteps, baseSummary.avgSteps, 'lower_num', { isBase })}</td>
        <td class="num mono">${fmtNum(s.avgRounds, 1)} ${renderDeltaPill(s.avgRounds, baseSummary.avgRounds, 'lower_num', { isBase })}</td>
        <td class="num mono">
          <div>${fmtCompact(s.avgTokens)} ${renderDeltaPill(s.avgTokens, baseSummary.avgTokens, 'lower_tokens', { isBase })}</div>
          ${cacheTxt ? `<div class="bench-cache-sub">${cacheTxt} cache</div>` : ''}
        </td>
        <td class="num mono">${formatDuration(s.avgWallS)} ${renderDeltaPill(s.avgWallS, baseSummary.avgWallS, 'lower_dur', { isBase })}</td>
      </tr>`;
    })
    .join('');

  const overviewCardHtml = `<section class="card cmp-section">
    <div class="card-header">
      <div class="card-title">${icon('success')}Pass Rate vs Baseline</div>
      <span class="card-meta">${baseLinePct != null ? `Dashed line = baseline (${baseLinePct.toFixed(1)}%)` : 'Official valid-episode pass rate'}</span>
    </div>
    <div class="card-body">${renderPassRateBars(runs, summaries, baseIdx)}</div>
  </section>

  <section class="card cmp-section">
    <div class="card-header">
      <div class="card-title">${icon('compare')}Head-to-Head Summary</div>
      <span class="card-meta">Deltas computed vs ${escapeHtml(baseRun.name || baseRunId)} · lower is better for steps, rounds, tokens &amp; wall time</span>
    </div>
    <div class="table-wrap">
      <table class="cmp-h2h-table">
        <thead>
          <tr>
            <th>Method / Experiment</th>
            <th class="num">Valid Pass Rate</th>
            <th class="num">Shared-Task Macro Acc</th>
            <th class="num">vs Baseline Tasks</th>
            <th class="num">Invalid</th>
            <th class="num">Avg Steps</th>
            <th class="num">Avg Rounds</th>
            <th class="num">Avg Tokens / Cache</th>
            <th class="num">Avg Wall Time</th>
          </tr>
        </thead>
        <tbody>${h2hRowsHtml}</tbody>
      </table>
    </div>
  </section>`;

  const harnessDiffCardHtml = renderHarnessDiffCard(compareData, runs, baseIdx, ui);
  const suiteBreakdownHtml = renderSuiteBreakdownCard(compareData, runs, baseIdx, baseRunId);

  const suiteNames = [...new Set(tasks.map((t) => t.suite).filter(Boolean))];
  const { rowsHtml: matrixRowsHtml, counts, visibleCount, totalCount, orderedCols } = renderTaskMatrixRows({
    tasks,
    runs,
    baseIdx,
    taskFilter: ui.taskFilter,
    suiteFilter: ui.suiteFilter,
  });

  const suiteSelectHtml =
    suiteNames.length > 1
      ? `<select class="filter-select" data-compare-filter="suite" aria-label="Filter tasks by suite">
          <option value="all" ${ui.suiteFilter === 'all' ? 'selected' : ''}>All suites (${suiteNames.length})</option>
          ${suiteNames.map((s) => `<option value="${escapeHtml(s)}" ${ui.suiteFilter === s ? 'selected' : ''}>${escapeHtml(s)}</option>`).join('')}
        </select>`
      : '';

  const matrixCardHtml = `<section class="card cmp-section">
    <div class="card-header cmp-card-header-wrap">
      <div class="card-title">
        ${icon('episodes')}Task × Method Alignment Matrix
        <span class="card-meta mono">(${visibleCount} / ${totalCount} tasks · ${counts.disagreements} splits · +${counts.improved} / -${counts.regressed})</span>
      </div>
      <div class="cmp-header-controls">
        ${suiteSelectHtml}
        <div class="segmented" role="group" aria-label="Filter alignment matrix tasks">
          <button type="button" class="segment ${ui.taskFilter === 'all' ? 'active' : ''}" data-action="compare-task-filter" data-filter="all" aria-pressed="${ui.taskFilter === 'all'}">All (${counts.all})</button>
          <button type="button" class="segment ${ui.taskFilter === 'disagreements' ? 'active' : ''}" data-action="compare-task-filter" data-filter="disagreements" aria-pressed="${ui.taskFilter === 'disagreements'}">Disagreements (${counts.disagreements})</button>
          <button type="button" class="segment ${ui.taskFilter === 'improved' ? 'active' : ''}" data-action="compare-task-filter" data-filter="improved" aria-pressed="${ui.taskFilter === 'improved'}">Improved vs Base (${counts.improved})</button>
          <button type="button" class="segment ${ui.taskFilter === 'regressed' ? 'active' : ''}" data-action="compare-task-filter" data-filter="regressed" aria-pressed="${ui.taskFilter === 'regressed'}">Regressed vs Base (${counts.regressed})</button>
        </div>
      </div>
    </div>
    <div class="table-wrap cmp-matrix-wrap">
      <table class="cmp-matrix-table">
        <thead>
          <tr>
            <th class="cmp-sticky-col">Task</th>
            ${orderedCols
              .map(({ run, idx, isBase }) => `<th class="${isBase ? 'cmp-col-baseline' : ''}">
                <div class="cmp-th-method">
                  <span class="cmp-color-dot" style="background:${methodColor(idx)}"></span>
                  <span class="mono" title="${escapeHtml(run.name || runIdOf(run))}">${escapeHtml(run.name || runIdOf(run))}</span>
                  ${isBase ? '<span class="bench-base-badge">BASE</span>' : ''}
                </div>
              </th>`)
              .join('')}
          </tr>
        </thead>
        <tbody>${matrixRowsHtml}</tbody>
      </table>
    </div>
  </section>`;

  return `${headerHtml}${methodsBarHtml}${warningsHtml}${overviewCardHtml}${harnessDiffCardHtml}${suiteBreakdownHtml}${matrixCardHtml}`;
}
