import {
  $,
  computeAggregateCost,
  describeBatch,
  duration,
  esc,
  fmt,
  fmtCompact,
  fmtPct,
  fmtUsd,
  formatModelLabel,
  getModelProfile,
  setMarkup,
  shellQuote,
  suiteLabel,
  titleFor,
} from './utils.js';
import { fetchJson } from '../shared/api.js';
import { renderCompactOutcomeBadge, renderDeltaPill } from '../shared/compare_matrix.js';
import { copyText, hub, ui } from './state.js';

export function ensureDefaultCompareIds(updateCompareSelectionBar) {
  hub.compareIds = hub.compareIds.filter((id) => ui.batches.some((b) => b.id === id));
  if (hub.compareIds.length >= 2) return;
  const pool = ui.batches.filter((b) => !b.archived_ui);
  const primaries = pool.filter((b) => !b.is_original);
  const seed = primaries.length >= 2 ? primaries.slice(0, 2) : pool.slice(0, 2);
  hub.compareIds = seed.map((b) => b.id);
  if (updateCompareSelectionBar) updateCompareSelectionBar();
}

export function renderCompareSlotPickers() {
  const host = $('compareSlotPickers');
  if (!host) return;
  const opts = (selectedId) =>
    ui.batches
      .map((b) => `<option value="${esc(b.id)}" ${b.id === selectedId ? 'selected' : ''}>${esc(describeBatch(b))} · ${esc(b.name)}</option>`)
      .join('');

  host.innerHTML = hub.compareIds
    .map(
      (bid, idx) => `
      <div class="cmp-slot">
        <span class="cmp-slot-tag">${idx === 0 ? 'Baseline' : `Run #${idx + 1}`}</span>
        <select class="select select-sm cmp-slot-select" data-cmp-slot="${idx}">${opts(bid)}</select>
        ${hub.compareIds.length > 2 ? `<button type="button" class="icon-btn cmp-slot-rm" data-cmp-rm="${idx}" aria-label="Remove run">×</button>` : ''}
      </div>`,
    )
    .join('');

  $('compareAddSlotBtn').disabled = hub.compareIds.length >= 4 || ui.batches.length <= hub.compareIds.length;
  const traceBtn = $('compareTraceBtn');
  if (traceBtn) {
    const names = hub.compareIds
      .map((id) => ui.batches.find((b) => b.id === id))
      .filter((b) => b && !b.is_original)
      .map((b) => b.name)
      .filter(Boolean);
    const traceReady = Boolean(ui.traceIndex.available && ui.traceIndex.watchMode);
    traceBtn.hidden = !traceReady || !names.length;
    if (names.length) {
      traceBtn.href = `/trace?runs=${encodeURIComponent(names.join(','))}#/compare`;
    }
  }
}

function fmtCostDelta(val, base) {
  if (val == null || base == null) return '';
  const d = val - base;
  if (Math.abs(d) < 1e-6) return '<span class="delta-chip neutral">0</span>';
  const cls = d < 0 ? 'good' : 'bad';
  return `<span class="delta-chip ${cls}">${d < 0 ? '-' : '+'}${esc(fmtUsd(Math.abs(d)))}</span>`;
}

export async function loadAndRenderCompare() {
  renderCompareSlotPickers();
  const content = $('compareContent');
  if (hub.compareIds.length < 2) {
    setMarkup(content, '<section class="card"><div class="card-body"><div class="empty-box">Select at least 2 experiments to compare side-by-side.</div></div></section>');
    return;
  }

  setMarkup(content, '<section class="card"><div class="card-body"><div class="empty-box">Computing cross-run comparison &amp; config diff…</div></div></section>');
  try {
    const qs = encodeURIComponent(hub.compareIds.join(','));
    hub.compareData = await fetchJson(`/api/compare?batch_ids=${qs}`, { cache: 'no-store', timeoutMs: 30000 });
    renderCompareTables();
  } catch (e) {
    setMarkup(content, `<section class="card"><div class="card-body"><div class="empty-box">Comparison failed: ${esc(e.message)}</div></div></section>`);
  }
}

export function renderCompareTables() {
  const cmp = hub.compareData;
  const host = $('compareContent');
  if (!cmp || !host) return;
  const bs = cmp.batches || [];
  const base = bs[0];
  const costs = bs.map((b) => computeAggregateCost(b.metrics, null, getModelProfile(b)));

  const headRows = bs
    .map((b, i) => {
      const m = b.metrics || {};
      const c = costs[i].cost;
      return `<tr>
        <td>
          <div class="cmp-run-head">
            <span class="cmp-slot-tag">${i === 0 ? 'Baseline' : `Run #${i + 1}`}</span>
            <button type="button" class="hub-open-btn" data-open-bid="${esc(b.id)}">${esc(describeBatch({ id: b.id, name: b.name }))}</button>
          </div>
          <div class="mono muted" style="font-size:11px;">${esc(formatModelLabel(b.model))} · ${esc(b.baseline || 'default')}</div>
        </td>
        <td class="num">
          <strong>${b.pass_rate != null ? fmtPct(b.pass_rate) : '—'}</strong>
          <small class="mono muted">(${b.success}/${b.valid})</small>
          ${i > 0 ? renderDeltaPill(b.pass_rate, base.pass_rate, 'pp') : ''}
        </td>
        <td class="num mono">${b.invalid}</td>
        <td class="num mono">${fmt(b.avg_steps, 1)} ${i > 0 ? renderDeltaPill(b.avg_steps, base.avg_steps, 'lower_num') : ''}</td>
        <td class="num mono">${fmtCompact(m.context_peak)}</td>
        <td class="num mono">${fmtCompact(m.input_tokens)} / ${fmtCompact(m.output_tokens)}</td>
        <td class="num mono">${fmtPct(m.cache_hit_ratio)}</td>
        <td class="num mono">${fmtUsd(c)} ${i > 0 ? fmtCostDelta(c, costs[0].cost) : ''}</td>
        <td class="num mono">${duration(b.avg_elapsed_s)}</td>
      </tr>`;
    })
    .join('');

  const suiteRows = (cmp.suites || [])
    .map(
      (s) => `<tr>
        <td><strong>${esc(suiteLabel(s.suite))}</strong> <small class="mono muted">${esc(s.suite)}</small></td>
        ${bs
          .map((b, i) => {
            const sb = s.by_batch[b.id];
            if (!sb) return '<td class="num muted">—</td>';
            const r = sb.valid ? sb.success / sb.valid : null;
            const baseSb = s.by_batch[base.id];
            const baseR = baseSb?.valid ? baseSb.success / baseSb.valid : null;
            return `<td class="num mono"><strong>${r != null ? fmtPct(r, 0) : '—'}</strong> <span class="muted">(${sb.success}/${sb.valid})</span> ${i > 0 ? renderDeltaPill(r, baseR, 'pp') : ''}</td>`;
          })
          .join('')}
      </tr>`,
    )
    .join('');

  const allTasks = cmp.tasks || [];
  const splitsCount = allTasks.filter((t) => t.disagreement).length;
  const shownTasks = hub.compareDisagreeOnly ? allTasks.filter((t) => t.disagreement) : allTasks;

  const taskRows = shownTasks
    .map(
      (t) => `<tr class="${t.disagreement ? 'cmp-split-row' : ''}">
        <td>
          <div class="cmp-task-title"><strong>${esc(titleFor({ task: t.task }))}</strong>${t.disagreement ? '<span class="split-pill">Split</span>' : ''}</div>
          <div class="mono muted" style="font-size:11px;">${esc(t.task)} · ${esc(suiteLabel(t.suite))}</div>
        </td>
        ${bs
          .map((b) => {
            const cell = t.cells[b.id];
            if (!cell) return '<td class="muted">—</td>';
            const c = computeAggregateCost(cell, null, getModelProfile(b)).cost;
            return `<td>
              <button type="button" class="cmp-cell-btn" data-cmp-open-bid="${esc(b.id)}" data-cmp-open-idx="${esc(cell.index)}" title="Open this task in Live Monitor">
                ${renderCompactOutcomeBadge(cell)}
                <span class="cmp-cell-meta mono">${cell.steps != null ? `${esc(cell.steps)} st` : '—'} · ${fmtCompact(cell.total_tokens)} · ${fmtUsd(c)}</span>
              </button>
            </td>`;
          })
          .join('')}
      </tr>`,
    )
    .join('');

  const allDiffs = cmp.config_diff || [];
  const changedCnt = allDiffs.filter((d) => d.changed).length;
  const dq = hub.compareDiffSearch.trim().toLowerCase();
  const shownDiffs = allDiffs.filter((d) => {
    if (hub.compareDiffOnly && !d.changed) return false;
    if (dq && !`${d.key} ${JSON.stringify(d.values)}`.toLowerCase().includes(dq)) return false;
    return true;
  });

  const fmtCfgVal = (v) => {
    if (v === undefined || v === null) return '<span class="muted">—</span>';
    if (typeof v === 'object') return esc(JSON.stringify(v));
    return esc(String(v));
  };

  const diffRows = shownDiffs
    .map(
      (d) => `<tr class="${d.changed ? 'cfg-diff-changed' : ''}">
        <td class="mono cfg-key-col">${esc(d.key)}</td>
        ${d.values.map((v) => `<td class="mono cfg-val-col"><div class="cfg-val-scroll">${fmtCfgVal(v)}</div></td>`).join('')}
      </tr>`,
    )
    .join('');

  host.innerHTML = `
    <section class="card table-card">
      <div class="card-header">
        <div class="card-title-group"><h2 class="card-title">Head-to-head summary</h2><span class="card-meta">Deltas computed vs Baseline</span></div>
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Experiment</th><th class="num">Pass Rate</th><th class="num">Invalid</th><th class="num">Avg Steps</th>
              <th class="num">Peak Ctx</th><th class="num">Cum In / Out</th><th class="num">Cache Hit</th><th class="num">Est. Cost</th><th class="num">Avg Dur</th>
            </tr>
          </thead>
          <tbody>${headRows}</tbody>
        </table>
      </div>
    </section>

    ${cmp.suites?.length > 1 ? `
    <section class="card table-card">
      <div class="card-header"><div class="card-title-group"><h2 class="card-title">Suite breakdown</h2></div></div>
      <div class="table-scroll">
        <table class="data-table">
          <thead><tr><th>Suite</th>${bs.map((b, i) => `<th class="num">${i === 0 ? 'Baseline · ' : `#${i + 1} · `}${esc(describeBatch({ id: b.id, name: b.name }))}</th>`).join('')}</tr></thead>
          <tbody>${suiteRows}</tbody>
        </table>
      </div>
    </section>` : ''}

    <section class="card table-card">
      <div class="card-header">
        <div class="card-title-group">
          <h2 class="card-title">Task-by-task matrix</h2>
          <span class="pill-count">${shownTasks.length}/${allTasks.length} tasks · ${splitsCount} splits</span>
        </div>
        <div class="segmented segmented-xs" id="cmpTaskFilter" role="group">
          <button type="button" class="seg-btn ${!hub.compareDisagreeOnly ? 'active' : ''}" data-cmp-split="all">All tasks (${allTasks.length})</button>
          <button type="button" class="seg-btn ${hub.compareDisagreeOnly ? 'active' : ''}" data-cmp-split="splits">Disagreements only (${splitsCount})</button>
        </div>
      </div>
      <div class="table-scroll">
        <table class="data-table cmp-matrix-table">
          <thead><tr><th>Task</th>${bs.map((b, i) => `<th>${i === 0 ? 'Baseline · ' : `#${i + 1} · `}${esc(describeBatch({ id: b.id, name: b.name }))}</th>`).join('')}</tr></thead>
          <tbody>${taskRows || '<tr><td colspan="5"><div class="empty-box">No disagreements — all selected runs have identical task verdicts!</div></td></tr>'}</tbody>
        </table>
      </div>
    </section>

    <section class="card table-card">
      <div class="card-header">
        <div class="card-title-group">
          <h2 class="card-title">Config Diff</h2>
          <span class="pill-count">${changedCnt} changed / ${allDiffs.length} keys</span>
        </div>
        <div class="filter-bar">
          <input id="cmpDiffSearchInput" class="input input-xs" type="search" placeholder="Filter config keys…" value="${esc(hub.compareDiffSearch)}">
          <div class="segmented segmented-xs" id="cmpDiffFilter" role="group">
            <button type="button" class="seg-btn ${hub.compareDiffOnly ? 'active' : ''}" data-cmp-diff="changed">Changed only (${changedCnt})</button>
            <button type="button" class="seg-btn ${!hub.compareDiffOnly ? 'active' : ''}" data-cmp-diff="all">All keys (${allDiffs.length})</button>
          </div>
        </div>
      </div>
      <div class="table-scroll">
        <table class="data-table cfg-diff-table">
          <thead><tr><th class="cfg-key-th">Config Key</th>${bs.map((b, i) => `<th>${i === 0 ? 'Baseline · ' : `#${i + 1} · `}${esc(b.name)}</th>`).join('')}</tr></thead>
          <tbody>${diffRows || '<tr><td colspan="5"><div class="empty-box">Configurations match on all checked keys.</div></td></tr>'}</tbody>
        </table>
      </div>
    </section>
  `;
}

export function bindCompareEvents({ updateHash, updateCompareSelectionBar, openMonitor }) {
  $('compareSlotPickers')?.addEventListener('change', (e) => {
    const sel = e.target.closest('[data-cmp-slot]');
    if (!sel) return;
    hub.compareIds[Number(sel.dataset.cmpSlot)] = sel.value;
    hub.compareIds = [...new Set(hub.compareIds)];
    updateHash();
    updateCompareSelectionBar();
    loadAndRenderCompare();
  });
  $('compareSlotPickers')?.addEventListener('click', (e) => {
    const rm = e.target.closest('[data-cmp-rm]');
    if (!rm) return;
    hub.compareIds.splice(Number(rm.dataset.cmpRm), 1);
    updateHash();
    updateCompareSelectionBar();
    loadAndRenderCompare();
  });
  $('compareAddSlotBtn')?.addEventListener('click', () => {
    const next = ui.batches.find((b) => !hub.compareIds.includes(b.id));
    if (!next) return;
    hub.compareIds.push(next.id);
    updateHash();
    updateCompareSelectionBar();
    loadAndRenderCompare();
  });
  $('compareSwapBtn')?.addEventListener('click', () => {
    if (hub.compareIds.length < 2) return;
    [hub.compareIds[0], hub.compareIds[1]] = [hub.compareIds[1], hub.compareIds[0]];
    updateHash();
    loadAndRenderCompare();
  });
  $('compareCopyCliBtn')?.addEventListener('click', () => {
    const names = hub.compareIds.map((id) => shellQuote(ui.batches.find((b) => b.id === id)?.name || id));
    copyText(`./exp compare ${names.join(' ')}`, 'Copied ./exp compare command');
  });

  $('compareContent')?.addEventListener('click', (e) => {
    const openBtn = e.target.closest('[data-open-bid]');
    if (openBtn) { openMonitor(openBtn.dataset.openBid); return; }
    const cellBtn = e.target.closest('[data-cmp-open-bid]');
    if (cellBtn) {
      openMonitor(cellBtn.dataset.cmpOpenBid, { subView: 'tasks', openTaskIndex: Number(cellBtn.dataset.cmpOpenIdx) });
      return;
    }
    const splitBtn = e.target.closest('[data-cmp-split]');
    if (splitBtn) {
      hub.compareDisagreeOnly = splitBtn.dataset.cmpSplit === 'splits';
      renderCompareTables();
      return;
    }
    const diffBtn = e.target.closest('[data-cmp-diff]');
    if (diffBtn) {
      hub.compareDiffOnly = diffBtn.dataset.cmpDiff === 'changed';
      renderCompareTables();
    }
  });

  $('compareContent')?.addEventListener('input', (e) => {
    if (e.target.id === 'cmpDiffSearchInput') {
      hub.compareDiffSearch = e.target.value;
      const pos = e.target.selectionStart;
      renderCompareTables();
      const inp = $('cmpDiffSearchInput');
      if (inp) { inp.focus(); inp.setSelectionRange(pos, pos); }
    }
  });
}
