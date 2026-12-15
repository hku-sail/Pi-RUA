import { escapeHtml, safeCssToken } from './html.js';
import { fmtCompact, fmtPct, formatDuration } from './format.js';

export const METHOD_COLORS = [
  '#a34f36', // warm terracotta (--brand)
  '#355f74', // slate blue (--info)
  '#2f674d', // forest green (--success)
  '#6b4e71', // muted plum (--purple)
  '#8f621f', // ochre (--warning)
  '#526d82', // cool slate
  '#8b5e3c', // sienna
  '#5b6d4e', // olive
];

export function methodColor(index) {
  return METHOD_COLORS[Math.abs(Number(index) || 0) % METHOD_COLORS.length];
}

export function fmtNum(val, decimals = 1) {
  if (val == null || Number.isNaN(Number(val))) return '—';
  return Number(val).toFixed(decimals);
}

export function fmtCachePct(raw) {
  if (raw == null || Number.isNaN(Number(raw))) return null;
  const v = Number(raw);
  return `${Math.round(v <= 1 ? v * 100 : v)}%`;
}

export function runIdOf(run) {
  return run?.id || run?.run_id || run?.name || '';
}

export function runSummaryOf(run, compareData, idx) {
  const s = run?.overall || run?.summary || run?.stats || compareData?.overall?.[idx] || run || {};
  const valid = Number(s.valid ?? run?.valid ?? 0);
  const success = Number(s.success ?? run?.success ?? 0);
  const invalid = Number(s.invalid ?? run?.invalid ?? 0);
  const planned = Number(s.planned ?? run?.planned ?? valid + invalid);
  const passRate =
    s.pass_rate != null
      ? Number(s.pass_rate)
      : s.success_rate != null
        ? Number(s.success_rate)
        : run?.pass_rate != null
          ? Number(run.pass_rate)
          : valid > 0
            ? success / valid
            : null;
  const sharedObj = run?.shared || compareData?.shared?.[idx] || {};
  const sharedTasks = Number(sharedObj.shared_tasks ?? run?.shared_tasks ?? 0);
  const sharedAcc =
    sharedObj.macro_success_rate ??
    sharedObj.macro_acc ??
    sharedObj.pass_rate ??
    run?.shared_macro_acc ??
    run?.shared_pass_rate ??
    null;

  return {
    valid,
    success,
    invalid,
    planned,
    passRate,
    sharedTasks,
    sharedAcc: sharedAcc != null ? Number(sharedAcc) : null,
    avgSteps: s.avg_steps ?? run?.avg_steps ?? null,
    avgRounds: s.avg_rounds ?? s.avg_model_calls ?? run?.avg_rounds ?? run?.avg_model_calls ?? null,
    avgTokens: s.avg_tokens ?? s.avg_total_tokens ?? run?.avg_tokens ?? null,
    cacheHitRatio: s.cache_hit_ratio ?? s.cache_hit_rate ?? run?.cache_hit_ratio ?? null,
    avgWallS:
      s.avg_wall_s ??
      s.avg_wall_seconds ??
      s.avg_elapsed_s ??
      s.avg_duration_s ??
      run?.avg_wall_s ??
      run?.avg_elapsed_s ??
      null,
  };
}

export function cellForRun(row, runId, idx) {
  if (Array.isArray(row?.cells)) {
    return row.cells.find((c) => c && c.run_id === runId) ?? row.cells[idx] ?? null;
  }
  if (row?.cells && typeof row.cells === 'object') return row.cells[runId] || null;
  if (row?.by_run && typeof row.by_run === 'object') return row.by_run[runId] || null;
  if (Array.isArray(row?.runs)) return row.runs[idx] || null;
  return null;
}

export function cellPassRate(cell) {
  if (!cell) return null;
  if (typeof cell.pass_rate === 'number' && Number.isFinite(cell.pass_rate)) return cell.pass_rate;
  if (typeof cell.success_rate === 'number' && Number.isFinite(cell.success_rate)) return cell.success_rate;
  if ((cell.valid || 0) > 0) return (cell.success || 0) / cell.valid;
  return null;
}

export function classifyCellVsBaseline(cell, baseCell, isBase) {
  if (isBase) return 'baseline';
  const pre = cell?.delta_vs_baseline || cell?.vs_baseline;
  if (pre && pre !== 'na') return String(pre);
  const r = cellPassRate(cell);
  const br = cellPassRate(baseCell);
  if (r == null || br == null) return 'unknown';
  if (r > br + 1e-6) return 'improved';
  if (r < br - 1e-6) return 'regressed';
  return 'same';
}

export function computeTaskRowFlags(taskRow, runs, baseIdx) {
  const baseRunId = runIdOf(runs[baseIdx]);
  const baseCell = cellForRun(taskRow, baseRunId, baseIdx);
  const rates = [];
  let anyImproved = false;
  let anyRegressed = false;

  runs.forEach((run, idx) => {
    const rid = runIdOf(run);
    const cell = cellForRun(taskRow, rid, idx);
    const r = cellPassRate(cell);
    if (r != null) rates.push(r);
    if (idx !== baseIdx) {
      const rel = classifyCellVsBaseline(cell, baseCell, false);
      if (rel === 'improved') anyImproved = true;
      if (rel === 'regressed') anyRegressed = true;
    }
  });

  const disagreement =
    typeof taskRow.disagreement === 'boolean'
      ? taskRow.disagreement
      : typeof taskRow.has_disagreement === 'boolean'
        ? taskRow.has_disagreement
        : rates.length > 1 && Math.max(...rates) - Math.min(...rates) > 1e-6;

  return {
    disagreement,
    improved:
      typeof taskRow.has_improved === 'boolean'
        ? taskRow.has_improved
        : typeof taskRow.any_improved === 'boolean'
          ? taskRow.any_improved
          : anyImproved,
    regressed:
      typeof taskRow.has_regressed === 'boolean'
        ? taskRow.has_regressed
        : typeof taskRow.any_regressed === 'boolean'
          ? taskRow.any_regressed
          : anyRegressed,
  };
}

export function computeVsBaselineCounts(runs, baseIdx, tasks) {
  const baseRunId = runIdOf(runs[baseIdx]);
  return runs.map((run, idx) => {
    if (idx === baseIdx) return null;
    if (
      typeof run.improved_tasks === 'number' &&
      typeof run.regressed_tasks === 'number' &&
      typeof run.tied_tasks === 'number'
    ) {
      return { improved: run.improved_tasks, regressed: run.regressed_tasks, same: run.tied_tasks };
    }
    if (run.vs_baseline && typeof run.vs_baseline === 'object') {
      return {
        improved: Number(run.vs_baseline.improved ?? run.vs_baseline.wins ?? 0),
        regressed: Number(run.vs_baseline.regressed ?? run.vs_baseline.losses ?? 0),
        same: Number(run.vs_baseline.same ?? run.vs_baseline.tied ?? run.vs_baseline.equal ?? 0),
      };
    }
    let improved = 0;
    let regressed = 0;
    let same = 0;
    const rid = runIdOf(run);
    for (const t of tasks || []) {
      const rel = classifyCellVsBaseline(cellForRun(t, rid, idx), cellForRun(t, baseRunId, baseIdx), false);
      if (rel === 'improved') improved += 1;
      else if (rel === 'regressed') regressed += 1;
      else if (rel === 'same') same += 1;
    }
    return { improved, regressed, same };
  });
}

export function cellStatusInfo(cell) {
  if (!cell) return { code: '—', cls: 'neutral' };
  const raw = String(cell.outcome || cell.status || '').toLowerCase();
  const valid = Number(cell.valid || 0);
  const success = Number(cell.success || 0);
  const invalid = Number(cell.invalid || 0);
  const running = Number(cell.running || 0);

  if (raw === 'pass' || raw === 'passed' || raw === 'success') return { code: 'PASS', cls: 'success' };
  if (raw === 'partial' || raw === 'part') return { code: 'PART', cls: 'warning' };
  if (raw === 'fail' || raw === 'failed' || raw === 'failure') return { code: 'FAIL', cls: 'failed' };
  if (raw === 'invalid' || raw === 'inv') return { code: 'INV', cls: 'warning' };
  if (raw === 'running' || raw === 'run') return { code: 'RUN', cls: 'info' };

  if (valid > 0) {
    if (success === valid) return { code: 'PASS', cls: 'success' };
    if (success > 0) return { code: 'PART', cls: 'warning' };
    return { code: 'FAIL', cls: 'failed' };
  }
  if (running > 0) return { code: 'RUN', cls: 'info' };
  if (invalid > 0) return { code: 'INV', cls: 'warning' };
  return { code: '—', cls: 'neutral' };
}

export function renderDeltaPill(val, base, kind, { isBase = false } = {}) {
  if (isBase) return '';
  if (val == null || base == null || Number.isNaN(Number(val)) || Number.isNaN(Number(base))) return '';
  const d = Number(val) - Number(base);
  if (kind === 'pp') {
    const pp = d * 100;
    if (Math.abs(pp) < 0.05) return '<span class="delta-pill neutral">0.0pp</span>';
    return `<span class="delta-pill ${pp > 0 ? 'good' : 'bad'}">${pp > 0 ? '+' : ''}${pp.toFixed(1)}pp</span>`;
  }
  if (kind === 'lower_num') {
    if (Math.abs(d) < 0.05) return '<span class="delta-pill neutral">0</span>';
    return `<span class="delta-pill ${d < 0 ? 'good' : 'bad'}">${d > 0 ? '+' : ''}${d.toFixed(1)}</span>`;
  }
  if (kind === 'lower_tokens') {
    if (Math.abs(d) < 1) return '<span class="delta-pill neutral">0</span>';
    const sign = d > 0 ? '+' : '-';
    return `<span class="delta-pill ${d < 0 ? 'good' : 'bad'}">${sign}${escapeHtml(fmtCompact(Math.abs(d)))}</span>`;
  }
  if (kind === 'lower_dur') {
    if (Math.abs(d) < 0.5) return '<span class="delta-pill neutral">0s</span>';
    const sign = d > 0 ? '+' : '-';
    return `<span class="delta-pill ${d < 0 ? 'good' : 'bad'}">${sign}${escapeHtml(formatDuration(Math.abs(d)))}</span>`;
  }
  return '';
}

export function renderPassRateBars(runs, summaries, baseIdx) {
  const baseSummary = summaries[baseIdx] || {};
  const baseLinePct = baseSummary.passRate != null ? Math.max(0, Math.min(100, baseSummary.passRate * 100)) : null;
  const rowsHtml = runs
    .map((run, idx) => {
      const s = summaries[idx] || {};
      const isBase = idx === baseIdx;
      const pct = s.passRate != null ? Math.max(0, Math.min(100, s.passRate * 100)) : null;
      const color = methodColor(idx);
      const label = run.name || runIdOf(run);
      return `<div class="cmp-bar-row ${isBase ? 'is-baseline' : ''}">
        <div class="cmp-bar-label">
          <span class="cmp-color-dot" style="background:${color}"></span>
          <span class="mono cmp-bar-name" title="${escapeHtml(label)}">${escapeHtml(label)}</span>
          ${isBase ? '<span class="bench-base-badge">BASE</span>' : ''}
        </div>
        <div class="cmp-bar-track">
          ${baseLinePct != null ? `<div class="cmp-baseline-line" style="left:${baseLinePct.toFixed(2)}%" title="Baseline ${baseLinePct.toFixed(1)}%"></div>` : ''}
          ${pct != null ? `<div class="cmp-bar-fill" style="width:${Math.max(1.5, pct).toFixed(2)}%;background:${color}"></div>` : ''}
        </div>
        <div class="cmp-bar-val mono">
          <strong>${pct != null ? `${pct.toFixed(1)}%` : '—'}</strong>
          <span class="muted">(${escapeHtml(s.success ?? 0)}/${escapeHtml(s.valid ?? 0)})</span>
          ${isBase ? '<span class="delta-pill base">Base</span>' : renderDeltaPill(s.passRate, baseSummary.passRate, 'pp')}
        </div>
      </div>`;
    })
    .join('');

  return `<div class="cmp-bar-chart">
    ${rowsHtml}
    <div class="cmp-bar-row cmp-bar-axis-row" aria-hidden="true">
      <div></div>
      <div class="cmp-bar-axis mono"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
      <div></div>
    </div>
  </div>`;
}

export function renderMatrixCell(cell, { runId, taskId, isBase, rel, actionName = 'open-compare-episode' } = {}) {
  if (!cell) {
    return `<td class="cmp-cell cmp-cell-empty ${isBase ? 'cmp-cell-baseline' : ''}"><span class="muted">—</span></td>`;
  }

  const toneClass = isBase
    ? 'cmp-cell-baseline'
    : rel === 'improved'
      ? 'cmp-cell-improved'
      : rel === 'regressed'
        ? 'cmp-cell-regressed'
        : '';

  const stInfo = cellStatusInfo(cell);
  const valid = Number(cell.valid || 0);
  const success = Number(cell.success || 0);
  const ratioTxt = valid > 0 ? `${success}/${valid}` : cell.invalid > 0 ? `0/0 (${cell.invalid} inv)` : '';

  const steps = cell.avg_steps ?? cell.steps ?? null;
  const rounds = cell.avg_rounds ?? cell.rounds ?? cell.model_rounds ?? null;
  const tokens = cell.avg_tokens ?? cell.total_tokens ?? cell.tokens ?? null;
  const metaParts = [];
  if (steps != null) metaParts.push(`${fmtNum(steps, Number.isInteger(Number(steps)) ? 0 : 1)} st`);
  if (rounds != null) metaParts.push(`${fmtNum(rounds, Number.isInteger(Number(rounds)) ? 0 : 1)} r`);
  if (tokens != null) metaParts.push(fmtCompact(tokens));
  const metaLine = metaParts.length ? `<div class="cmp-cell-meta mono">${escapeHtml(metaParts.join(' · '))}</div>` : '';

  const episodes = Array.isArray(cell.episodes) ? cell.episodes : [];
  const hasTrace = cell.has_trace !== false && episodes.length > 0;
  const clsSafe = safeCssToken(stInfo.cls, 'neutral');

  if (episodes.length > 1) {
    const pills = episodes
      .map((ep, i) => {
        const epId = ep.id || ep.episode_id || ep.episode || '';
        const repLabel = ep.repeat != null ? `r${ep.repeat}` : `r${i}`;
        const rawOut = String(ep.outcome || ep.status || '').toLowerCase();
        const epOk = rawOut === 'pass' || rawOut === 'passed' || rawOut === 'success' || ep.success === true;
        const epInv = rawOut === 'invalid' || rawOut === 'inv' || ep.invalid === true;
        const epRun = rawOut === 'running' || rawOut === 'pending';
        const mark = epOk ? '✓' : epInv ? '!' : epRun ? '·' : '✗';
        const pillCls = epOk ? 'pass' : epInv ? 'invalid' : epRun ? 'running' : 'fail';
        const canOpen = Boolean(epId) && ep.has_trace !== false && cell.has_trace !== false;
        if (!canOpen) {
          return `<span class="cmp-repeat-pill ${pillCls} disabled mono">${escapeHtml(repLabel)} ${mark}</span>`;
        }
        return `<button type="button" class="cmp-repeat-pill ${pillCls} mono" data-action="${escapeHtml(actionName)}" data-id="${escapeHtml(epId)}" data-task="${escapeHtml(taskId)}" data-run-id="${escapeHtml(runId)}" title="Open ${escapeHtml(epId)}">${escapeHtml(repLabel)} ${mark}</button>`;
      })
      .join('');

    return `<td class="cmp-cell ${toneClass}">
      <div class="cmp-cell-static">
        <div class="cmp-cell-top">
          <span class="status-badge ${clsSafe}">${escapeHtml(stInfo.code)}</span>
          ${ratioTxt ? `<span class="cmp-cell-ratio mono">${escapeHtml(ratioTxt)}</span>` : ''}
        </div>
        ${metaLine}
        <div class="cmp-repeat-pills">${pills}</div>
      </div>
    </td>`;
  }

  const singleEp = episodes[0] || null;
  const singleEpId = singleEp?.id || singleEp?.episode_id || singleEp?.episode || cell.episode_id || '';
  const clickable = Boolean(singleEpId) && hasTrace && singleEp?.has_trace !== false;

  if (clickable) {
    return `<td class="cmp-cell ${toneClass}">
      <button type="button" class="cmp-cell-btn" data-action="${escapeHtml(actionName)}" data-id="${escapeHtml(singleEpId)}" data-task="${escapeHtml(taskId)}" data-run-id="${escapeHtml(runId)}" title="Inspect trajectory for ${escapeHtml(taskId)}">
        <div class="cmp-cell-top">
          <span class="status-badge ${clsSafe}">${escapeHtml(stInfo.code)}</span>
          ${ratioTxt ? `<span class="cmp-cell-ratio mono">${escapeHtml(ratioTxt)}</span>` : ''}
        </div>
        ${metaLine}
      </button>
    </td>`;
  }

  return `<td class="cmp-cell ${toneClass} cmp-cell-muted">
    <div class="cmp-cell-static">
      <div class="cmp-cell-top">
        <span class="status-badge ${clsSafe}">${escapeHtml(stInfo.code)}</span>
        ${ratioTxt ? `<span class="cmp-cell-ratio mono">${escapeHtml(ratioTxt)}</span>` : ''}
      </div>
      ${metaLine}
    </div>
  </td>`;
}

export function renderTaskMatrixRows({
  tasks,
  runs,
  baseIdx,
  taskFilter = 'all',
  suiteFilter = 'all',
  actionName = 'open-compare-episode',
}) {
  const baseRunId = runIdOf(runs[baseIdx]);
  const suiteFiltered =
    suiteFilter && suiteFilter !== 'all'
      ? tasks.filter((t) => (t.suite || 'default') === suiteFilter)
      : tasks;
  const annotated = suiteFiltered.map((t) => ({ row: t, flags: computeTaskRowFlags(t, runs, baseIdx) }));
  const counts = {
    all: annotated.length,
    disagreements: annotated.filter((x) => x.flags.disagreement).length,
    improved: annotated.filter((x) => x.flags.improved).length,
    regressed: annotated.filter((x) => x.flags.regressed).length,
  };
  const visible = annotated.filter((x) => {
    if (taskFilter === 'disagreements') return x.flags.disagreement;
    if (taskFilter === 'improved') return x.flags.improved;
    if (taskFilter === 'regressed') return x.flags.regressed;
    return true;
  });
  const orderedCols = [
    { run: runs[baseIdx], idx: baseIdx, isBase: true },
    ...runs.map((run, idx) => ({ run, idx, isBase: false })).filter((c) => c.idx !== baseIdx),
  ];

  const rowsHtml = visible.length
    ? visible
        .map(({ row, flags }) => {
          const baseCell = cellForRun(row, baseRunId, baseIdx);
          const badges = [];
          if (flags.disagreement) badges.push('<span class="cmp-micro-badge split">split</span>');
          if (flags.improved) badges.push('<span class="cmp-micro-badge good">improved</span>');
          if (flags.regressed) badges.push('<span class="cmp-micro-badge bad">regressed</span>');

          const cellsHtml = orderedCols
            .map(({ run, idx, isBase }) => {
              const rid = runIdOf(run);
              const cell = cellForRun(row, rid, idx);
              const rel = classifyCellVsBaseline(cell, baseCell, isBase);
              return renderMatrixCell(cell, { runId: rid, taskId: row.task, isBase, rel, actionName });
            })
            .join('');

          return `<tr class="${flags.disagreement ? 'cmp-split-row' : ''}">
            <td class="cmp-sticky-col">
              <div class="cmp-task-id mono" title="${escapeHtml(row.task)}">${escapeHtml(row.task)}</div>
              <div class="cmp-task-meta">
                ${row.suite ? `<span class="setting-chip">${escapeHtml(row.suite)}</span>` : ''}
                ${row.max_steps != null ? `<span class="mono muted">max ${escapeHtml(row.max_steps)}</span>` : ''}
                ${badges.join('')}
              </div>
            </td>
            ${cellsHtml}
          </tr>`;
        })
        .join('')
    : `<tr><td colspan="${orderedCols.length + 1}" class="muted cmp-empty-row">No tasks match the "${escapeHtml(taskFilter)}" filter.</td></tr>`;

  return { rowsHtml, counts, visibleCount: visible.length, totalCount: annotated.length, orderedCols };
}

export function renderCompactOutcomeBadge(cell) {
  const info = cellStatusInfo(cell);
  const valid = Number(cell?.valid || 0);
  const success = Number(cell?.success || 0);
  const rate = cellPassRate(cell);
  const detail = valid > 1 ? ` ${success}/${valid}` : rate != null && valid > 0 ? '' : '';
  return `<span class="status-badge ${safeCssToken(info.cls, 'neutral')}">${escapeHtml(info.code)}${escapeHtml(detail)}</span>`;
}

export { fmtPct };
