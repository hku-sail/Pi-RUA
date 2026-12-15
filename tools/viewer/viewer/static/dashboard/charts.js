import {
  $,
  buildFrameGroups,
  computeUsageCost,
  countLabel,
  esc,
  fmt,
  fmtCompact,
  fmtPct,
  fmtUsd,
  getModelProfile,
  requestLabel,
  setMarkup,
  shortExchangeId,
  usageTokens,
} from './utils.js';
import { app, showToast, ui } from './state.js';
export { focusRequestRow, renderPerfChart, renderTokenChart } from './charts_perf.js';

/* Interactive Chart Tooltip Helper */
export function showChartTooltip(evt, html) {
  const tip = $('chartTooltip');
  tip.innerHTML = html;
  tip.hidden = false;
  tip.style.left = '0px';
  tip.style.top = '0px';
  const origin = tip.getBoundingClientRect();
  const pad = 14;
  let vx = evt.clientX + pad;
  let vy = evt.clientY - origin.height / 2;
  if (vx + origin.width > window.innerWidth - 10) vx = evt.clientX - origin.width - pad;
  if (vx < 10) vx = 10;
  if (vy < 10) vy = 10;
  if (vy + origin.height > window.innerHeight - 10) vy = window.innerHeight - origin.height - 10;
  tip.style.left = `${(vx - origin.left).toFixed(1)}px`;
  tip.style.top = `${(vy - origin.top).toFixed(1)}px`;
}

export function hideChartTooltip() {
  const tip = $('chartTooltip');
  if (tip) tip.hidden = true;
}

/* Jump from chart point to matching Traj frame (in Live Monitor) or Request Row (in Requests tab) */
export function syncTrajToRequest(r, req) {
  if (!r || !req) return;
  ui.highlightedReqId = req.id;
  const exShort = shortExchangeId(req.exchange_id);
  const groups = buildFrameGroups(r.frames || []);
  let matchedIdx = -1;
  if (exShort) {
    matchedIdx = groups.findIndex((g) => g.batch_id === exShort);
  }
  if (matchedIdx < 0 && req.started_at != null && groups.length) {
    let bestDelta = Infinity;
    groups.forEach((g, idx) => {
      if (g.timestamp == null) return;
      const delta = Math.abs(g.timestamp - req.started_at);
      if (delta < bestDelta) {
        bestDelta = delta;
        matchedIdx = idx;
      }
    });
  }
  if (matchedIdx >= 0) {
    ui.followLive = false;
    ui.actionId = null;
    ui.frameGroupIdx = matchedIdx;
    app.renderFrames(r);
    showToast(`Synced trajectory to ${requestLabel(req.id)}${exShort ? ` (${exShort})` : ''}`);
  }
  renderLiveCharts(r, getModelProfile(ui.data));
}

/* ============================================================================
 * ONLINE LIVE CHARTS (Context Usage, Cumulative In/Out + Cost, Cache Hit Rate)
 * ============================================================================ */
export function renderLiveContextChart(r, profile) {
  const rows = r.requests || [];
  const host = $('liveContextChart');
  if (!host) return;
  if (!rows.length) {
    $('ctxChartMeta').textContent = 'Waiting for first model request';
    host.innerHTML = '<div class="empty-box">No model requests recorded yet</div>';
    return;
  }

  const items = rows.map((q, idx) => {
    const t = usageTokens(q.usage);
    const inp = t?.inp ?? null;
    const cached = t?.cached ?? 0;
    const uncached = inp != null ? Math.max(0, inp - cached) : null;
    return { q, idx, inp, cached, uncached };
  });

  const maxInp = Math.max(1000, ...items.map((d) => d.inp || 0));
  const ctxWin = profile.context_window;
  const showWinLine = Boolean(ctxWin && maxInp >= ctxWin * 0.35);
  const maxY = showWinLine ? Math.max(maxInp * 1.08, ctxWin * 1.04) : maxInp * 1.12;
  const lastKnown = [...items].reverse().find((d) => d.inp != null);
  const lastPct = lastKnown && ctxWin ? fmtPct(lastKnown.inp / ctxWin) : '—';
  $('ctxChartMeta').textContent = lastKnown
    ? `Now ${fmtCompact(lastKnown.inp)} (${lastPct}) · Peak ${fmtCompact(r.metrics?.context_peak)}`
    : `${countLabel(rows.length, 'attempt')} · waiting for usage`;

  const W = 540, H = 152;
  const ml = 46, mr = 10, mt = 10, mb = 22;
  const pw = W - ml - mr;
  const ph = H - mt - mb;
  const yOf = (v) => mt + ph - (v / maxY) * ph;

  const gridLines = [0, 0.5, 1].map((t) => {
    const y = mt + ph * (1 - t);
    return `<line class="chart-grid-line" x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" />
      <text class="chart-axis-text" x="${ml - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtCompact(maxY * t))}</text>`;
  }).join('');

  const winLineHtml = showWinLine
    ? `<line x1="${ml}" y1="${yOf(ctxWin).toFixed(1)}" x2="${W - mr}" y2="${yOf(ctxWin).toFixed(1)}" stroke="var(--danger)" stroke-width="1.2" stroke-dasharray="4 3" />
       <text x="${W - mr - 2}" y="${(yOf(ctxWin) - 3).toFixed(1)}" text-anchor="end" fill="var(--danger)" font-size="9.5" font-family="var(--font-mono)">Window ${esc(fmtCompact(ctxWin))}</text>`
    : '';

  const slot = pw / items.length;
  const barW = Math.max(3, Math.min(18, slot * 0.72));
  const xTickEvery = Math.max(1, Math.ceil(items.length / 7));

  const bars = items.map((d, i) => {
    const x = ml + i * slot + (slot - barW) / 2;
    const isActive = ui.highlightedReqId === d.q.id;
    const tick = (i === items.length - 1 || (i % xTickEvery === 0 && items.length - 1 - i >= Math.ceil(xTickEvery * 0.6)))
      ? `<text class="chart-axis-text" x="${(x + barW / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle">#${i + 1}</text>`
      : '';
    if (d.inp == null) {
      const stubH = !d.q.complete && !d.q.error ? 14 : 5;
      const stubFill = d.q.error ? 'var(--danger)' : 'var(--info)';
      return `<rect class="chart-bar ${isActive ? 'active' : ''}" data-i="${i}" x="${x.toFixed(1)}" y="${(mt + ph - stubH).toFixed(1)}" width="${barW.toFixed(1)}" height="${stubH}" rx="2" fill="${stubFill}" opacity="0.6" />${tick}`;
    }
    const hTotal = Math.max(2, (d.inp / maxY) * ph);
    const hCached = d.cached > 0 ? Math.min(hTotal, (d.cached / maxY) * ph) : 0;
    const hUncached = Math.max(0, hTotal - hCached);
    const yCached = mt + ph - hCached;
    const yUncached = yCached - hUncached;
    return `<g class="chart-bar-group ${isActive ? 'active' : ''}" data-i="${i}" style="cursor:pointer">
      ${hCached > 0 ? `<rect x="${x.toFixed(1)}" y="${yCached.toFixed(1)}" width="${barW.toFixed(1)}" height="${hCached.toFixed(1)}" rx="1.5" fill="var(--chart-cache)" opacity="0.92" />` : ''}
      ${hUncached > 0 ? `<rect x="${x.toFixed(1)}" y="${yUncached.toFixed(1)}" width="${barW.toFixed(1)}" height="${hUncached.toFixed(1)}" rx="1.5" fill="var(--brand)" opacity="0.88" />` : ''}
      <rect x="${(x - 1).toFixed(1)}" y="${mt}" width="${(barW + 2).toFixed(1)}" height="${ph}" fill="transparent" />
    </g>${tick}`;
  }).join('');

  host.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${gridLines}${winLineHtml}${bars}</svg>`;

  host.querySelectorAll('[data-i]').forEach((el) => {
    const i = Number(el.dataset.i);
    const d = items[i];
    const hitPct = d.inp && d.cached != null ? fmtPct(d.cached / d.inp) : '—';
    const occPct = d.inp && ctxWin ? fmtPct(d.inp / ctxWin) : '—';
    el.addEventListener('mousemove', (evt) => {
      showChartTooltip(evt, `
        <div class="tt-head">Round #${i + 1} · ${esc(requestLabel(d.q.id))}</div>
        <div class="tt-row"><span>Context Input</span><span>${fmt(d.inp, 0)} (${occPct})</span></div>
        <div class="tt-row"><span>Cached Input</span><span>${fmt(d.cached, 0)} (${hitPct})</span></div>
        <div class="tt-row"><span>New Uncached</span><span>${fmt(d.uncached, 0)}</span></div>
        ${d.q.tools?.length ? `<div class="tt-row"><span>Tools</span><span>${esc(d.q.tools.slice(0, 3).join(', '))}</span></div>` : ''}
        <div class="tt-hint">Click to sync trajectory frame</div>
      `);
    });
    el.addEventListener('mouseleave', hideChartTooltip);
    el.addEventListener('click', () => syncTrajToRequest(r, d.q));
  });
}

export function renderLiveIoChart(r, profile) {
  const rows = r.requests || [];
  const host = $('liveIoChart');
  if (!host) return;
  let cumIn = 0;
  let cumCached = 0;
  let cumOut = 0;
  let cumReason = 0;
  let cumCost = 0;
  let cumSaved = 0;
  const series = [];

  rows.forEach((q, idx) => {
    const t = usageTokens(q.usage);
    if (!t) return;
    cumIn += t.inp || 0;
    cumCached += t.cached || 0;
    cumOut += t.out || 0;
    cumReason += t.reasoning || 0;
    const { cost, saved } = computeUsageCost(q.usage, profile);
    cumCost += cost || 0;
    cumSaved += saved || 0;
    series.push({
      q, idx, cumIn, cumCached, cumOut, cumReason, cumCost, cumSaved,
      stepIn: t.inp, stepOut: t.out, stepCached: t.cached,
    });
  });

  if (!series.length) {
    $('ioChartMeta').textContent = 'Waiting for token usage';
    host.innerHTML = '<div class="empty-box">No cumulative token data yet</div>';
    return;
  }

  $('ioChartMeta').textContent = `In ${fmtCompact(cumIn)} · Out ${fmtCompact(cumOut)} · ${fmtUsd(cumCost)}`;

  const W = 540, H = 152;
  const ml = 46, mr = 46, mt = 10, mb = 22;
  const pw = W - ml - mr;
  const ph = H - mt - mb;
  const maxIn = Math.max(1, cumIn);
  const maxOut = Math.max(1, cumOut);

  const xOf = (i) => ml + (series.length === 1 ? pw / 2 : (i / (series.length - 1)) * pw);
  const yIn = (v) => mt + ph - (v / maxIn) * ph;
  const yOut = (v) => mt + ph - (v / maxOut) * ph;

  const gridLines = [0, 0.5, 1].map((t) => {
    const y = mt + ph * (1 - t);
    return `<line class="chart-grid-line" x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" />
      <text class="chart-axis-text" x="${ml - 5}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtCompact(maxIn * t))}</text>
      <text class="chart-axis-text chart-axis-out" x="${W - mr + 5}" y="${(y + 3.5).toFixed(1)}" text-anchor="start">${esc(fmtCompact(maxOut * t))}</text>`;
  }).join('');

  const inPts = series.map((d, i) => `${xOf(i).toFixed(1)},${yIn(d.cumIn).toFixed(1)}`);
  const cachePts = series.map((d, i) => `${xOf(i).toFixed(1)},${yIn(d.cumCached).toFixed(1)}`);
  const outPts = series.map((d, i) => `${xOf(i).toFixed(1)},${yOut(d.cumOut).toFixed(1)}`);
  const baseY = (mt + ph).toFixed(1);
  const firstX = xOf(0).toFixed(1);
  const lastX = xOf(series.length - 1).toFixed(1);

  const xTickEvery = Math.max(1, Math.ceil(series.length / 7));
  const xTicks = series.map((d, i) =>
    (i === series.length - 1 || (i % xTickEvery === 0 && series.length - 1 - i >= Math.ceil(xTickEvery * 0.6)))
      ? `<text class="chart-axis-text" x="${xOf(i).toFixed(1)}" y="${H - 5}" text-anchor="middle">#${d.idx + 1}</text>`
      : ''
  ).join('');

  const hitSlot = pw / Math.max(1, series.length);
  const hitRects = series.map((d, i) => {
    const cx = xOf(i);
    const rx = Math.max(ml, cx - hitSlot / 2);
    const rw = Math.min(W - mr - rx, hitSlot);
    return `<rect class="io-hit" data-i="${i}" x="${rx.toFixed(1)}" y="${mt}" width="${Math.max(4, rw).toFixed(1)}" height="${ph}" fill="transparent" style="cursor:pointer" />`;
  }).join('');

  host.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">
    <defs>
      <linearGradient id="gradLiveIn" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--chart-total)" stop-opacity="0.22" />
        <stop offset="100%" stop-color="var(--chart-total)" stop-opacity="0.01" />
      </linearGradient>
      <linearGradient id="gradLiveCache" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--chart-cache)" stop-opacity="0.20" />
        <stop offset="100%" stop-color="var(--chart-cache)" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${gridLines}
    <polygon points="${firstX},${baseY} ${inPts.join(' ')} ${lastX},${baseY}" fill="url(#gradLiveIn)" />
    <polygon points="${firstX},${baseY} ${cachePts.join(' ')} ${lastX},${baseY}" fill="url(#gradLiveCache)" />
    <polyline points="${inPts.join(' ')}" fill="none" stroke="var(--chart-total)" stroke-width="2" />
    <polyline points="${cachePts.join(' ')}" fill="none" stroke="var(--chart-cache)" stroke-width="1.5" stroke-dasharray="4 2" />
    <polyline points="${outPts.join(' ')}" fill="none" stroke="var(--info)" stroke-width="2" />
    <line id="ioCross" class="chart-crosshair" x1="0" y1="${mt}" x2="0" y2="${mt + ph}" visibility="hidden" />
    <circle id="ioDotIn" r="3.8" fill="var(--chart-total)" stroke="var(--surface-1)" stroke-width="1.5" visibility="hidden" />
    <circle id="ioDotOut" r="3.8" fill="var(--info)" stroke="var(--surface-1)" stroke-width="1.5" visibility="hidden" />
    ${xTicks}
    ${hitRects}
  </svg>`;

  const cross = host.querySelector('#ioCross');
  const dotIn = host.querySelector('#ioDotIn');
  const dotOut = host.querySelector('#ioDotOut');

  host.querySelectorAll('.io-hit').forEach((el) => {
    const i = Number(el.dataset.i);
    const d = series[i];
    const cx = xOf(i);
    el.addEventListener('mousemove', (evt) => {
      cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
      dotIn.setAttribute('cx', cx); dotIn.setAttribute('cy', yIn(d.cumIn)); dotIn.setAttribute('visibility', 'visible');
      dotOut.setAttribute('cx', cx); dotOut.setAttribute('cy', yOut(d.cumOut)); dotOut.setAttribute('visibility', 'visible');
      showChartTooltip(evt, `
        <div class="tt-head">Cumulative @ #${d.idx + 1} · ${esc(requestLabel(d.q.id))}</div>
        <div class="tt-row"><span>Cum Input</span><span>${fmt(d.cumIn, 0)} (Cached ${fmtCompact(d.cumCached)})</span></div>
        <div class="tt-row"><span>Cum Output</span><span>${fmt(d.cumOut, 0)} (Reason ${fmtCompact(d.cumReason)})</span></div>
        <div class="tt-row"><span>This Round In / Out</span><span>${fmtCompact(d.stepIn)} / ${fmtCompact(d.stepOut)}</span></div>
        <div class="tt-row"><span>Cum Cost (Saved)</span><span>${fmtUsd(d.cumCost)} (${fmtUsd(d.cumSaved)})</span></div>
        <div class="tt-hint">Click to sync trajectory frame</div>
      `);
    });
    el.addEventListener('mouseleave', () => {
      cross.setAttribute('visibility', 'hidden');
      dotIn.setAttribute('visibility', 'hidden');
      dotOut.setAttribute('visibility', 'hidden');
      hideChartTooltip();
    });
    el.addEventListener('click', () => syncTrajToRequest(r, d.q));
  });
}

export function renderLiveCacheChart(r) {
  const rows = r.requests || [];
  const host = $('liveCacheChart');
  if (!host) return;
  const series = [];
  rows.forEach((q, idx) => {
    const t = usageTokens(q.usage);
    if (!t || !t.inp || t.cached == null) return;
    series.push({ q, idx, ratio: t.cached / t.inp, cached: t.cached, inp: t.inp });
  });

  if (!series.length) {
    $('cacheChartMeta').textContent = 'No cache read data reported';
    host.innerHTML = '<div class="empty-box">Provider did not report cached_tokens</div>';
    return;
  }

  const m = r.metrics || {};
  $('cacheChartMeta').textContent = `Overall ${fmtPct(m.cache_hit_ratio)} · Last 5: ${fmtPct(m.recent_cache_hit_ratio)}`;

  const W = 540, H = 132;
  const ml = 42, mr = 12, mt = 10, mb = 22;
  const pw = W - ml - mr;
  const ph = H - mt - mb;
  const xOf = (i) => ml + (series.length === 1 ? pw / 2 : (i / (series.length - 1)) * pw);
  const yOf = (ratio) => mt + ph - Math.max(0, Math.min(1, ratio)) * ph;

  const gridLines = [0, 0.5, 1].map((t) => {
    const y = mt + ph * (1 - t);
    const isWarn = t === 0.5;
    return `<line class="chart-grid-line" x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" ${isWarn ? 'stroke-dasharray="3 3" stroke="var(--warning)" opacity="0.65"' : ''} />
      <text class="chart-axis-text" x="${ml - 5}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${Math.round(t * 100)}%</text>`;
  }).join('');

  const pts = series.map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.ratio).toFixed(1)}`);
  const baseY = (mt + ph).toFixed(1);
  const firstX = xOf(0).toFixed(1);
  const lastX = xOf(series.length - 1).toFixed(1);

  const dots = series.map((d, i) => {
    const isDrop = i > 0 && d.ratio < 0.5;
    const fill = isDrop ? 'var(--danger)' : 'var(--chart-cache)';
    const rSize = isDrop || ui.highlightedReqId === d.q.id ? 4 : 2.8;
    return `<circle class="cache-pt" data-i="${i}" cx="${xOf(i).toFixed(1)}" cy="${yOf(d.ratio).toFixed(1)}" r="${rSize}" fill="${fill}" stroke="var(--surface-1)" stroke-width="1.2" style="cursor:pointer" />`;
  }).join('');

  const xTickEvery = Math.max(1, Math.ceil(series.length / 7));
  const xTicks = series.map((d, i) =>
    (i === series.length - 1 || (i % xTickEvery === 0 && series.length - 1 - i >= Math.ceil(xTickEvery * 0.6)))
      ? `<text class="chart-axis-text" x="${xOf(i).toFixed(1)}" y="${H - 5}" text-anchor="middle">#${d.idx + 1}</text>`
      : ''
  ).join('');

  host.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">
    <defs>
      <linearGradient id="gradHit" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--chart-cache)" stop-opacity="0.22" />
        <stop offset="100%" stop-color="var(--chart-cache)" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${gridLines}
    <polygon points="${firstX},${baseY} ${pts.join(' ')} ${lastX},${baseY}" fill="url(#gradHit)" />
    <polyline points="${pts.join(' ')}" fill="none" stroke="var(--chart-cache)" stroke-width="2" />
    ${dots}
    ${xTicks}
  </svg>`;

  host.querySelectorAll('.cache-pt').forEach((el) => {
    const i = Number(el.dataset.i);
    const d = series[i];
    el.addEventListener('mousemove', (evt) => {
      showChartTooltip(evt, `
        <div class="tt-head">Cache Hit @ #${d.idx + 1} · ${esc(requestLabel(d.q.id))}</div>
        <div class="tt-row"><span>Hit Rate</span><span>${fmtPct(d.ratio)}</span></div>
        <div class="tt-row"><span>Cached / Input</span><span>${fmt(d.cached, 0)} / ${fmt(d.inp, 0)}</span></div>
        <div class="tt-hint">Click to sync trajectory frame</div>
      `);
    });
    el.addEventListener('mouseleave', hideChartTooltip);
    el.addEventListener('click', () => syncTrajToRequest(r, d.q));
  });
}

export function renderLiveCharts(r, profile) {
  renderLiveContextChart(r, profile);
  renderLiveIoChart(r, profile);
  renderLiveCacheChart(r);
}

/* ============================================================================
 * LIVE TRAJECTORY PHYSICAL TELEMETRY SPARKLINE (EEF Z, Delta-EEF, Gripper)
 * ============================================================================ */
export function renderTrajTelemetry(r, currentStep) {
  const box = $('trajTelemetryBox');
  if (!box) return;
  const pts = (r.telemetry || []).filter((t) => Array.isArray(t.eef_pos) && t.eef_pos.length >= 3);
  if (pts.length < 2) {
    box.hidden = true;
    return;
  }
  box.hidden = false;

  const zs = pts.map((p) => p.eef_pos[2]);
  const zMin = Math.min(...zs);
  const zMax = Math.max(...zs);
  const zSpan = Math.max(0.01, zMax - zMin);

  let activeIdx = pts.length - 1;
  if (currentStep != null) {
    let bestD = Infinity;
    pts.forEach((p, idx) => {
      if (p.step == null) return;
      const d = Math.abs(p.step - currentStep);
      if (d <= bestD) { bestD = d; activeIdx = idx; }
    });
  }
  const active = pts[activeIdx];
  const prev = activeIdx > 0 ? pts[activeIdx - 1] : null;
  const deltaMm = prev
    ? Math.hypot(
        active.eef_pos[0] - prev.eef_pos[0],
        active.eef_pos[1] - prev.eef_pos[1],
        active.eef_pos[2] - prev.eef_pos[2]
      ) * 1000
    : null;

  const W = 420, H = 56, ml = 6, mr = 6, mt = 6, mb = 12;
  const pw = W - ml - mr;
  const ph = H - mt - mb;
  const xOf = (i) => ml + (i / (pts.length - 1)) * pw;
  const yOf = (z) => mt + ph - ((z - zMin) / zSpan) * ph;
  const zLine = pts.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.eef_pos[2]).toFixed(1)}`).join(' ');

  const gripRects = pts.map((p, i) => {
    const x = xOf(i);
    const nextX = i < pts.length - 1 ? xOf(i + 1) : W - mr;
    const closed = (p.gripper != null && p.gripper < 0.5) || p.gripper_cmd === 0 || p.gripper_cmd === 'close';
    return `<rect x="${x.toFixed(1)}" y="${H - 7}" width="${Math.max(2, nextX - x).toFixed(1)}" height="5" fill="${closed ? 'var(--brand)' : 'var(--chart-cache)'}" opacity="0.82" />`;
  }).join('');

  const cx = xOf(activeIdx).toFixed(1);
  const cy = yOf(active.eef_pos[2]).toFixed(1);
  const gripLabel = active.gripper != null ? `${(active.gripper * 100).toFixed(0)}%` : (active.gripper_cmd ?? '—');
  const errLabel = active.pos_err_m != null ? `${(active.pos_err_m * 1000).toFixed(1)}mm err` : '';

  setMarkup(box, `
    <div class="traj-tele-head">
      <span>EEF Z trajectory <small class="mono">(${zMin.toFixed(2)}m – ${zMax.toFixed(2)}m)</small></span>
      <span class="mono">pos (${active.eef_pos.map((v) => v.toFixed(2)).join(', ')}) · Δ${deltaMm != null ? deltaMm.toFixed(0) + 'mm' : '—'} · grip ${esc(gripLabel)}${errLabel ? ' · ' + esc(errLabel) : ''}</span>
    </div>
    <svg class="traj-tele-svg" viewBox="0 0 ${W} ${H}">
      <polyline points="${zLine}" fill="none" stroke="var(--info)" stroke-width="1.8" />
      <line x1="${cx}" y1="${mt}" x2="${cx}" y2="${H - 9}" stroke="var(--brand)" stroke-width="1" stroke-dasharray="2 2" />
      <circle cx="${cx}" cy="${cy}" r="3.5" fill="var(--brand)" stroke="var(--surface-1)" stroke-width="1.2" />
      ${gripRects}
    </svg>
  `);
}
