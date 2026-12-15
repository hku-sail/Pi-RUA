import {
  $,
  computeAggregateCost,
  describeBatch,
  esc,
  fmtCompact,
  fmtPct,
  fmtUsd,
  formatModelLabel,
  getModelProfile,
  relativeTime,
  setMarkup,
  stateText,
} from './utils.js';
import { fetchJson } from '../shared/api.js';
import { app, hub, showToast, ui } from './state.js';

function batchCost(b) {
  return computeAggregateCost(b, null, getModelProfile(b));
}

function visibleHubBatches() {
  const q = hub.search.trim().toLowerCase();
  const list = (ui.batches || []).filter((b) => {
    if (!hub.showHidden && (b.is_original || b.archived_ui)) return false;
    if (hub.bench !== 'all' && (b.benchmark || 'eval') !== hub.bench) return false;
    if (hub.taskset !== 'all' && (b.taskset || '') !== hub.taskset) return false;
    if (hub.filter === 'live' && !b.live) return false;
    if (hub.filter === 'pinned' && !b.pinned) return false;
    if (hub.filter === 'official' && (b.tag || '').toLowerCase() !== 'official') return false;
    if (hub.filter === 'pilot' && (b.tag || '').toLowerCase() !== 'pilot') return false;
    if (q) {
      const hay = `${b.name || ''} ${describeBatch(b)} ${b.model || ''} ${b.protocol || ''} ${b.benchmark || ''} ${b.taskset || ''} ${b.tag || ''} ${b.note || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const sorted = [...list];
  const passRate = (b) => (b.valid > 0 ? b.success / b.valid : -1);
  if (hub.sort === 'newest') sorted.sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
  else if (hub.sort === 'pass_desc') sorted.sort((a, b) => passRate(b) - passRate(a) || (b.valid || 0) - (a.valid || 0));
  else if (hub.sort === 'tokens_desc') sorted.sort((a, b) => (b.total_tokens || 0) - (a.total_tokens || 0));
  else if (hub.sort === 'cost_desc') sorted.sort((a, b) => (batchCost(b).cost || 0) - (batchCost(a).cost || 0));
  else {
    sorted.sort(
      (a, b) =>
        (b.live ? 1 : 0) - (a.live ? 1 : 0) ||
        (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) ||
        (b.updated_at || 0) - (a.updated_at || 0),
    );
  }
  return sorted;
}

export function updateCompareSelectionBar() {
  hub.compareIds = hub.compareIds.filter((id) => ui.batches.some((b) => b.id === id));
  const n = hub.compareIds.length;
  const badge = $('navCompareCount');
  if (badge) {
    badge.textContent = String(n);
    badge.hidden = n === 0;
  }
  const bar = $('hubCompareBar');
  if (!bar) return;
  bar.hidden = n === 0;
  if (!n) return;
  $('hubCompareLabel').textContent = `${n} run${n === 1 ? '' : 's'} selected${n < 2 ? ' (pick at least 2)' : ''}`;
  $('hubCompareGoBtn').disabled = n < 2;
  $('hubCompareGoBtn').textContent = n >= 2 ? `Compare selected (${n}) →` : 'Compare selected →';
  const traceBtn = $('hubCompareTraceBtn');
  if (traceBtn) {
    const names = hub.compareIds
      .map((id) => ui.batches.find((b) => b.id === id))
      .filter((b) => b && !b.is_original)
      .map((b) => b.name)
      .filter(Boolean);
    const traceReady = Boolean(ui.traceIndex.available && ui.traceIndex.watchMode);
    traceBtn.hidden = !traceReady || n < 2 || names.length < 2;
    if (names.length >= 2) {
      traceBtn.href = `/trace?runs=${encodeURIComponent(names.join(','))}#/compare`;
    }
  }
  const pills = hub.compareIds
    .map((id) => {
      const b = ui.batches.find((x) => x.id === id);
      return `<span class="compare-sel-pill">${esc(describeBatch(b) || id)} <button type="button" data-uncheck-cmp="${esc(id)}" aria-label="Remove">×</button></span>`;
    })
    .join('');
  setMarkup($('hubComparePills'), pills);
}

export function renderHub() {
  const allPrimary = (ui.batches || []).filter((b) => !b.is_original);
  const navCnt = $('navHubCount');
  if (navCnt) navCnt.textContent = String(allPrimary.length);

  const modeBadge = $('hubControlModeBadge');
  if (modeBadge) {
    modeBadge.textContent = ui.controlMode === 'strict_readonly'
      ? 'Strict read-only mode'
      : 'Metadata-only safe mode (Tag / Note / Pin)';
  }

  const benches = [...new Set(allPrimary.map((b) => b.benchmark || 'eval'))].sort();
  const benchSel = $('hubBenchFilter');
  if (benchSel) {
    const prev = hub.bench;
    benchSel.innerHTML =
      `<option value="all">All benchmarks (${benches.length})</option>` +
      benches.map((bn) => `<option value="${esc(bn)}" ${bn === prev ? 'selected' : ''}>${esc(bn)}</option>`).join('');
  }

  const tasksetPool = hub.bench === 'all' ? allPrimary : allPrimary.filter((b) => (b.benchmark || 'eval') === hub.bench);
  const tasksets = [...new Set(tasksetPool.map((b) => b.taskset).filter(Boolean))].sort();
  if (hub.taskset !== 'all' && !tasksets.includes(hub.taskset)) hub.taskset = 'all';
  const tasksetSel = $('hubTasksetFilter');
  if (tasksetSel) {
    const prev = hub.taskset;
    tasksetSel.innerHTML =
      `<option value="all">All tasksets${tasksets.length ? ` (${tasksets.length})` : ''}</option>` +
      tasksets.map((ts) => `<option value="${esc(ts)}" ${ts === prev ? 'selected' : ''}>${esc(ts)}</option>`).join('');
  }

  const benchTraceBtn = $('hubBenchmarksTraceBtn');
  if (benchTraceBtn) {
    benchTraceBtn.hidden = !(ui.traceIndex.available && ui.traceIndex.watchMode);
    if (hub.taskset !== 'all') {
      benchTraceBtn.href = `/trace#/benchmarks?env=${encodeURIComponent(hub.taskset)}`;
      benchTraceBtn.textContent = `Benchmarks (${hub.taskset}) ↗`;
    } else {
      benchTraceBtn.href = '/trace#/benchmarks';
      benchTraceBtn.textContent = 'Benchmarks in Trace ↗';
    }
  }

  const liveRuns = allPrimary.filter((b) => b.live);
  const judgedRuns = allPrimary.filter((b) => (b.valid || 0) > 0);
  const bestRun = judgedRuns.reduce((best, b) => {
    const r = b.success / b.valid;
    return !best || r > best.rate ? { rate: r, run: b } : best;
  }, null);
  let sumTokens = 0, sumIn = 0, sumCached = 0, sumCost = 0, hasTok = false, hasCost = false;
  for (const b of allPrimary) {
    if (b.total_tokens != null) { sumTokens += b.total_tokens; hasTok = true; }
    if (b.input_tokens != null && b.cached_tokens != null) { sumIn += b.input_tokens; sumCached += b.cached_tokens; }
    const c = batchCost(b).cost;
    if (c != null) { sumCost += c; hasCost = true; }
  }
  const avgCache = sumIn > 0 ? sumCached / sumIn : null;

  setMarkup($('hubSummaryStrip'), `
    <div class="tele-card">
      <div class="tele-head"><span>Tracked experiments</span><span class="mono">${allPrimary.filter((b) => b.pinned).length} pinned</span></div>
      <div class="tele-val">${allPrimary.length}</div>
      <div class="tele-sub">${ui.onlineWatch ? `Watching ${esc(ui.watchRoots.map((p) => p.split('/').pop()).join(', ') || 'work_dirs')}` : 'Static registered runs'}</div>
    </div>
    <div class="tele-card ${liveRuns.length ? 'ok' : ''}">
      <div class="tele-head"><span>Live running</span>${liveRuns.length ? '<span class="live-pulse-dot"></span>' : '<span class="mono">idle</span>'}</div>
      <div class="tele-val">${liveRuns.length}</div>
      <div class="tele-sub">${liveRuns.length ? esc(liveRuns[0].name) : 'Start via ./exp launch to stream live'}</div>
    </div>
    <div class="tele-card">
      <div class="tele-head"><span>Best pass rate</span><span class="mono">${bestRun ? `${bestRun.run.success}/${bestRun.run.valid}` : '—'}</span></div>
      <div class="tele-val">${bestRun ? fmtPct(bestRun.rate) : '—'}</div>
      <div class="tele-sub">${bestRun ? esc(describeBatch(bestRun.run)) : 'No completed tasks yet'}</div>
    </div>
    <div class="tele-card">
      <div class="tele-head"><span>Combined tokens</span><span class="mono">${avgCache != null ? fmtPct(avgCache) + ' cache' : '—'}</span></div>
      <div class="tele-val">${hasTok ? fmtCompact(sumTokens) : '—'}</div>
      <div class="tele-sub">Across ${allPrimary.length} tracked run${allPrimary.length === 1 ? '' : 's'}</div>
    </div>
    <button type="button" class="tele-card tele-card-btn" data-open-pricing title="Edit token unit pricing">
      <div class="tele-head"><span>Combined Est. Cost</span><span class="rate-chip">Pricing ✎</span></div>
      <div class="tele-val">${hasCost ? fmtUsd(sumCost) : '—'}</div>
      <div class="tele-sub">Estimated from active model rates</div>
    </button>
  `);

  const shown = visibleHubBatches();
  $('hubTableCount').textContent = `${shown.length} run${shown.length === 1 ? '' : 's'}`;
  updateCompareSelectionBar();

  const readonlyMode = ui.controlMode === 'strict_readonly';
  const rowsHtml = shown
    .map((b) => {
      const checked = hub.compareIds.includes(b.id);
      const valid = b.valid || 0;
      const planned = b.planned || 0;
      const succ = b.success || 0;
      const inv = b.invalid || 0;
      const rate = valid > 0 ? succ / valid : null;
      const cost = batchCost(b).cost;
      const stCls = b.live
        ? 'running'
        : b.state === 'finished' || b.state === 'completed'
          ? 'success'
          : b.state === 'aborted' || b.state === 'blocked' || b.state === 'needs_review'
            ? 'failure'
            : 'neutral';
      const stLabel = b.live ? `Live (${b.running_tasks || 0} active)` : stateText(b.state);
      const progText = planned > 0 ? `${valid + inv}/${planned}${inv ? ` · ${inv} inv` : ''}` : '—';
      const tagLower = (b.tag || '').toLowerCase();
      const tagCls =
        tagLower === 'official' || tagLower === 'baseline'
          ? 'tag-official'
          : tagLower === 'pilot'
            ? 'tag-pilot'
            : tagLower === 'aborted'
              ? 'tag-aborted'
              : '';

      return `<tr class="hub-row ${b.live ? 'row-live' : ''} ${b.pinned ? 'row-pinned' : ''} ${b.archived_ui ? 'row-muted' : ''}" data-hub-bid="${esc(b.id)}">
        <td class="hub-col-chk">
          <input type="checkbox" class="hub-cmp-chk" data-cmp-id="${esc(b.id)}" ${checked ? 'checked' : ''} aria-label="Select ${esc(b.name)} for comparison">
        </td>
        <td class="hub-col-pin">
          ${b.is_original || readonlyMode
            ? '<span class="muted">—</span>'
            : `<button type="button" class="pin-btn-inline ${b.pinned ? 'pinned' : ''}" data-pin-bid="${esc(b.id)}" title="${b.pinned ? 'Unpin' : 'Pin to top'}" aria-pressed="${Boolean(b.pinned)}">${b.pinned ? '★' : '☆'}</button>`}
        </td>
        <td>
          <div class="hub-exp-cell">
            <div class="hub-exp-title-row">
              <button type="button" class="hub-open-btn" data-open-bid="${esc(b.id)}" title="${esc(describeBatch(b))}">${esc(describeBatch(b))}</button>
              ${b.tag ? `<span class="tag-pill ${tagCls}">${esc(b.tag)}</span>` : ''}
              ${b.archived_ui ? '<span class="tag-pill">hidden</span>' : ''}
            </div>
            <div class="hub-exp-sub mono" title="${esc(b.name)}">${esc(b.name)}</div>
            ${b.note ? `<div class="hub-exp-note" title="${esc(b.note)}">${esc(b.note)}</div>` : ''}
          </div>
        </td>
        <td>
          <div class="hub-model-cell">
            <span class="bench-pill">${esc(b.benchmark || 'eval')}</span>
            <strong>${esc(formatModelLabel(b.model))}</strong>
            <small class="mono">${esc(b.protocol || 'default')}${b.concurrency > 1 ? ` · c${b.concurrency}` : ''}</small>
            ${b.taskset ? `<small class="mono muted" title="${esc(b.taskset)}">${esc(b.taskset)}</small>` : ''}
          </div>
        </td>
        <td>
          <div class="hub-state-cell">
            <span class="status-badge ${stCls}">${b.live ? '<span class="live-pulse-dot"></span>' : ''}${esc(stLabel)}</span>
            <small class="mono muted">${esc(progText)}</small>
          </div>
        </td>
        <td>
          <div class="hub-pass-cell">
            <div class="hub-pass-num"><strong>${rate != null ? fmtPct(rate) : '—'}</strong> <small class="mono">${valid ? `${succ}/${valid}` : ''}</small></div>
            <div class="step-bar"><div class="step-bar-fill hub-pass-fill" style="width:${rate != null ? (rate * 100).toFixed(1) : 0}%"></div></div>
          </div>
        </td>
        <td class="num mono">
          <div>${fmtCompact(b.total_tokens)}</div>
          <small class="muted">${b.cache_hit_ratio != null ? fmtPct(b.cache_hit_ratio) + ' cache' : '—'}</small>
        </td>
        <td class="num mono">${fmtUsd(cost)}</td>
        <td class="num mono muted" title="${b.updated_at ? new Date(b.updated_at * 1000).toISOString() : ''}">${relativeTime(b.updated_at)}</td>
        <td class="actions-col">
          <div class="hub-row-actions">
            <button type="button" class="btn btn-primary btn-xs" data-open-bid="${esc(b.id)}">Monitor</button>
            <button type="button" class="btn btn-ghost btn-xs" data-logs-bid="${esc(b.id)}" title="Open live logs">Logs</button>
            ${b.is_original || readonlyMode ? '' : `<button type="button" class="btn btn-ghost btn-xs" data-edit-bid="${esc(b.id)}" title="Edit tag & note">Edit</button>`}
          </div>
        </td>
      </tr>`;
    })
    .join('');

  setMarkup(
    $('hubTableBody'),
    rowsHtml ||
      `<tr><td colspan="10"><div class="empty-box">${allPrimary.length ? 'No experiments match these filters.' : 'No experiments in work_dirs yet. Open Recipes or run <code>./exp launch</code> to start one.'}</div></td></tr>`,
  );
}

export async function saveMetaPatch(bid, patch, onSaved) {
  try {
    await fetchJson(`/api/batches/${encodeURIComponent(bid)}/meta`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
      timeoutMs: 15000,
    });
    await app.pollBatches();
    if (bid === ui.batchId) await app.refresh();
    renderHub();
    if (onSaved) onSaved();
    return true;
  } catch (e) {
    showToast(`Metadata save failed: ${e.message}`);
    return false;
  }
}

export function openMetaDialog(bid) {
  const baseBid = String(bid || '').replace(/-raw$/, '');
  const b = ui.batches.find((x) => x.id === baseBid);
  if (!b) return;
  hub.editingBatchId = baseBid;
  $('metaDialogTitle').textContent = `Metadata · ${describeBatch(b)}`;
  $('metaDialogSub').textContent = `${b.name} · Saved to work_dirs/registry_tags.json`;
  $('metaTagInput').value = b.tag || '';
  $('metaNoteInput').value = b.note || '';
  $('metaPinnedInput').checked = Boolean(b.pinned);
  $('metaHiddenInput').checked = Boolean(b.archived_ui);
  $('metaDialog').showModal();
}

export function bindHubTableEvents({ setView, openMonitor, renderMonitorMeta }) {
  $('hubRefreshBtn')?.addEventListener('click', async () => {
    await app.pollBatches();
    renderHub();
    showToast('Refreshed work_dirs runs');
  });
  $('hubSearch')?.addEventListener('input', (e) => { hub.search = e.target.value; renderHub(); });
  $('hubStateFilter')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-hub-filter]');
    if (!btn) return;
    hub.filter = btn.dataset.hubFilter;
    document.querySelectorAll('#hubStateFilter .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    renderHub();
  });
  $('hubBenchFilter')?.addEventListener('change', (e) => { hub.bench = e.target.value; renderHub(); });
  $('hubTasksetFilter')?.addEventListener('change', (e) => { hub.taskset = e.target.value; renderHub(); });
  $('hubSort')?.addEventListener('change', (e) => { hub.sort = e.target.value; renderHub(); });
  $('hubShowHidden')?.addEventListener('change', (e) => { hub.showHidden = e.target.checked; renderHub(); });

  $('hubTableBody')?.addEventListener('click', (e) => {
    const openBtn = e.target.closest('[data-open-bid]');
    if (openBtn) { openMonitor(openBtn.dataset.openBid); return; }
    const logsBtn = e.target.closest('[data-logs-bid]');
    if (logsBtn) { openMonitor(logsBtn.dataset.logsBid, { subView: 'logs' }); return; }
    const editBtn = e.target.closest('[data-edit-bid]');
    if (editBtn) { openMetaDialog(editBtn.dataset.editBid); return; }
    const pinBtn = e.target.closest('[data-pin-bid]');
    if (pinBtn) {
      const bid = pinBtn.dataset.pinBid;
      const b = ui.batches.find((x) => x.id === bid);
      if (b) saveMetaPatch(bid, { pinned: !b.pinned }, renderMonitorMeta);
    }
  });

  $('hubTableBody')?.addEventListener('change', (e) => {
    const chk = e.target.closest('[data-cmp-id]');
    if (!chk) return;
    const id = chk.dataset.cmpId;
    if (chk.checked) {
      if (hub.compareIds.length >= 4) {
        chk.checked = false;
        showToast('Compare supports up to 4 runs at a time');
        return;
      }
      if (!hub.compareIds.includes(id)) hub.compareIds.push(id);
    } else {
      hub.compareIds = hub.compareIds.filter((x) => x !== id);
    }
    updateCompareSelectionBar();
  });

  $('hubComparePills')?.addEventListener('click', (e) => {
    const rm = e.target.closest('[data-uncheck-cmp]');
    if (!rm) return;
    hub.compareIds = hub.compareIds.filter((x) => x !== rm.dataset.uncheckCmp);
    renderHub();
  });
  $('hubCompareClearBtn')?.addEventListener('click', () => { hub.compareIds = []; renderHub(); });
  $('hubCompareGoBtn')?.addEventListener('click', () => setView('compare'));

  $('closeMetaBtn')?.addEventListener('click', () => $('metaDialog').close());
  $('cancelMetaBtn')?.addEventListener('click', () => $('metaDialog').close());
  $('metaTagPresets')?.addEventListener('click', (e) => {
    const b = e.target.closest('[data-tag-preset]');
    if (b) $('metaTagInput').value = b.dataset.tagPreset;
  });
  $('metaForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!hub.editingBatchId) return;
    const ok = await saveMetaPatch(
      hub.editingBatchId,
      {
        tag: $('metaTagInput').value,
        note: $('metaNoteInput').value,
        pinned: $('metaPinnedInput').checked,
        archived_ui: $('metaHiddenInput').checked,
      },
      renderMonitorMeta,
    );
    if (ok) {
      $('metaDialog').close();
      showToast('Experiment metadata saved');
    }
  });
}
