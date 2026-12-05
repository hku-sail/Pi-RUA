import { $, countLabel, duration, esc, fmt, fmtCompact, requestLabel, usageTokens } from './utils.js';
import { app, selectedRun, ui } from './state.js';
import { getModelProfile } from './utils.js';
import { hideChartTooltip, showChartTooltip } from './charts.js';

export function focusRequestRow(reqId) {
  if (!reqId) return;
  ui.highlightedReqId = reqId;
  ui.reqFilter = 'all';
  ui.showAllReqs = true;
  document.querySelectorAll('#reqFilter .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.filter === 'all');
  });
  document.querySelectorAll('#perfChart .chart-bar').forEach((bar) => {
    bar.classList.toggle('active', bar.dataset.reqId === reqId);
  });
  const r = selectedRun();
  if (r) app.renderRequests(r, getModelProfile(ui.data));
  const tr = document.querySelector(`#requests tr[data-req-id="${CSS.escape(reqId)}"]`);
  if (tr) tr.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

export function renderPerfChart(r) {
  const rows = r.requests || [];
  const host = $('perfChart');
  if (!host) return;
  if (!rows.length) {
    $('barChartMeta').textContent = 'No requests recorded';
    host.innerHTML = '<div class="empty-box">No model requests yet</div>';
    return;
  }

  const metric = ui.barMetric;
  const items = rows.map((q, idx) => {
    const t = usageTokens(q.usage);
    let val = null;
    if (metric === 'speed') val = q.effective_output_tokens_per_s;
    else if (metric === 'latency') val = q.elapsed_s;
    else if (metric === 'context') val = t?.inp ?? null;
    return { q, idx, val, t };
  });

  const validVals = items.map((d) => d.val).filter((v) => v != null && Number.isFinite(v));
  const maxVal = Math.max(metric === 'context' ? 1000 : 1, ...validVals);
  const fmtY = (v) => (metric === 'context' ? fmtCompact(v) : metric === 'latency' ? `${v.toFixed(1)}s` : fmt(v, 0));

  $('barChartMeta').textContent = `${countLabel(rows.length, 'attempt')} · Scale max ${fmtY(maxVal)}${metric === 'speed' ? ' token/s' : ''} · Select a bar to view the request`;

  const W = 640, H = 196;
  const ml = 48, mr = 12, mt = 10, mb = 24;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const y = mt + ph * (1 - t);
    return `<line class="chart-grid-line" x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" />
      <text class="chart-axis-text" x="${ml - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtY(maxVal * t))}</text>`;
  }).join('');

  const slot = pw / items.length;
  const barW = Math.max(2, Math.min(18, slot * 0.72));
  const xTickEvery = Math.max(1, Math.ceil(items.length / 8));

  const bars = items.map((d, i) => {
    const x = ml + i * slot + (slot - barW) / 2;
    const hasError = Boolean(d.q.error);
    const hasRetry = (d.q.retry_count || 0) > 0;
    const fill = hasError ? 'var(--danger)' : hasRetry ? 'var(--warning)' : metric === 'latency' ? 'var(--info)' : metric === 'context' ? 'var(--purple)' : 'var(--brand)';
    const h = d.val == null ? (hasError ? 6 : 2) : Math.max(3, (d.val / maxVal) * ph);
    const y = mt + ph - h;
    const isActive = ui.highlightedReqId === d.q.id;
    const showTick = i === items.length - 1 || (i % xTickEvery === 0 && items.length - 1 - i >= Math.ceil(xTickEvery * 0.6));
    const tick = showTick
      ? `<text class="chart-axis-text" x="${(x + barW / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle">#${i + 1}</text>`
      : '';
    return `<rect class="chart-bar ${isActive ? 'active' : ''}" data-idx="${i}" data-req-id="${esc(d.q.id)}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${fill}" opacity="${d.val == null && !hasError ? 0.3 : 0.9}" />${tick}`;
  }).join('');

  host.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${gridLines}${bars}</svg>`;

  host.querySelectorAll('.chart-bar').forEach((el) => {
    const idx = Number(el.dataset.idx);
    const { q, t } = items[idx];
    el.addEventListener('mousemove', (evt) => {
      showChartTooltip(evt, `
        <div class="tt-head">#${idx + 1} · ${esc(requestLabel(q.id))}</div>
        <div class="tt-row"><span>Status</span><span>${q.error ? `Error (${esc(q.http_status ?? 'No status')})` : q.complete ? 'Complete' : 'In progress'}</span></div>
        <div class="tt-row"><span>Output rate</span><span>${fmt(q.effective_output_tokens_per_s)} tok/s</span></div>
        <div class="tt-row"><span>Request latency</span><span>${duration(q.elapsed_s)}</span></div>
        <div class="tt-row"><span>TTFT</span><span>${duration(q.timing?.first_content_s)}</span></div>
        <div class="tt-row"><span>Input / cached</span><span>${fmtCompact(t?.inp)} / ${fmtCompact(t?.cached)}</span></div>
        <div class="tt-row"><span>Output / retries</span><span>${fmtCompact(t?.out)} / ${esc(q.retry_count ?? 0)}</span></div>
        ${q.tools?.length ? `<div class="tt-row"><span>Tools</span><span>${esc(q.tools.slice(0, 3).join(', '))}</span></div>` : ''}
        <div class="tt-hint">Select to view the request</div>
      `);
    });
    el.addEventListener('mouseleave', hideChartTooltip);
    el.addEventListener('click', () => focusRequestRow(q.id));
  });
}

export function renderTokenChart(r) {
  const rows = r.requests || [];
  const host = $('tokenChart');
  if (!host) return;
  let cumTotal = 0;
  let cumCached = 0;
  const series = [];

  rows.forEach((q, idx) => {
    const u = q.usage || {};
    const tok = usageTokens(u);
    const t = u.total_tokens ?? (tok && tok.inp != null && tok.out != null ? tok.inp + tok.out : null);
    if (t != null) {
      cumTotal += t;
      cumCached += tok?.cached || 0;
      series.push({ q, idx, cumTotal, cumCached, stepIn: tok?.inp ?? null, stepOut: tok?.out ?? null, stepCached: tok?.cached ?? null });
    }
  });

  if (!series.length) {
    $('tokenChartMeta').textContent = 'No usage reported';
    host.innerHTML = '<div class="empty-box">No token usage reported</div>';
    return;
  }

  const cacheShare = cumTotal > 0 ? ((cumCached / cumTotal) * 100).toFixed(1) : '0.0';
  $('tokenChartMeta').textContent = `${fmtCompact(cumTotal)} tokens · ${cacheShare}% cached reads`;

  const W = 640, H = 196;
  const ml = 52, mr = 14, mt = 10, mb = 24;
  const pw = W - ml - mr;
  const ph = H - mt - mb;
  const maxY = Math.max(1, cumTotal);
  const xOf = (i) => ml + (series.length === 1 ? pw / 2 : (i / (series.length - 1)) * pw);
  const yOf = (v) => mt + ph - (v / maxY) * ph;

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const y = mt + ph * (1 - t);
    return `<line class="chart-grid-line" x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" />
      <text class="chart-axis-text" x="${ml - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtCompact(maxY * t))}</text>`;
  }).join('');

  const totalPts = series.map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.cumTotal).toFixed(1)}`);
  const cachePts = series.map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.cumCached).toFixed(1)}`);
  const baseY = (mt + ph).toFixed(1);
  const firstX = xOf(0).toFixed(1);
  const lastX = xOf(series.length - 1).toFixed(1);

  const xTickEvery = Math.max(1, Math.ceil(series.length / 7));
  const xTicks = series.map((d, i) =>
    i === series.length - 1 || (i % xTickEvery === 0 && series.length - 1 - i >= Math.ceil(xTickEvery * 0.6))
      ? `<text class="chart-axis-text" x="${xOf(i).toFixed(1)}" y="${H - 6}" text-anchor="middle">#${d.idx + 1}</text>`
      : '',
  ).join('');

  const hitSlot = pw / Math.max(1, series.length);
  const hitRects = series.map((d, i) => {
    const cx = xOf(i);
    const rx = Math.max(ml, cx - hitSlot / 2);
    const rw = Math.min(W - mr - rx, hitSlot);
    return `<rect class="token-hit" data-i="${i}" x="${rx.toFixed(1)}" y="${mt}" width="${Math.max(4, rw).toFixed(1)}" height="${ph}" fill="transparent" style="cursor:pointer" />`;
  }).join('');

  host.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">
    <defs>
      <linearGradient id="gradTotal" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--chart-total)" stop-opacity="0.28" />
        <stop offset="100%" stop-color="var(--chart-total)" stop-opacity="0.01" />
      </linearGradient>
      <linearGradient id="gradCache" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--chart-cache)" stop-opacity="0.24" />
        <stop offset="100%" stop-color="var(--chart-cache)" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${gridLines}
    <polygon points="${firstX},${baseY} ${totalPts.join(' ')} ${lastX},${baseY}" fill="url(#gradTotal)" />
    <polygon points="${firstX},${baseY} ${cachePts.join(' ')} ${lastX},${baseY}" fill="url(#gradCache)" />
    <polyline points="${totalPts.join(' ')}" fill="none" stroke="var(--chart-total)" stroke-width="2" />
    <polyline points="${cachePts.join(' ')}" fill="none" stroke="var(--chart-cache)" stroke-width="1.6" stroke-dasharray="4 2" />
    <line id="tokCrosshair" class="chart-crosshair" x1="0" y1="${mt}" x2="0" y2="${mt + ph}" visibility="hidden" />
    <circle id="tokDotTotal" r="4" fill="var(--chart-total)" stroke="var(--surface-1)" stroke-width="1.5" visibility="hidden" />
    <circle id="tokDotCache" r="3.5" fill="var(--chart-cache)" stroke="var(--surface-1)" stroke-width="1.5" visibility="hidden" />
    ${xTicks}
    ${hitRects}
  </svg>`;

  const crosshair = host.querySelector('#tokCrosshair');
  const dotTotal = host.querySelector('#tokDotTotal');
  const dotCache = host.querySelector('#tokDotCache');

  host.querySelectorAll('.token-hit').forEach((el) => {
    const i = Number(el.dataset.i);
    const d = series[i];
    const cx = xOf(i);
    el.addEventListener('mousemove', (evt) => {
      crosshair.setAttribute('x1', cx); crosshair.setAttribute('x2', cx); crosshair.setAttribute('visibility', 'visible');
      dotTotal.setAttribute('cx', cx); dotTotal.setAttribute('cy', yOf(d.cumTotal)); dotTotal.setAttribute('visibility', 'visible');
      dotCache.setAttribute('cx', cx); dotCache.setAttribute('cy', yOf(d.cumCached)); dotCache.setAttribute('visibility', 'visible');
      showChartTooltip(evt, `
        <div class="tt-head">#${d.idx + 1} · ${esc(requestLabel(d.q.id))}</div>
        <div class="tt-row"><span>Total tokens to date</span><span>${fmt(d.cumTotal, 0)}</span></div>
        <div class="tt-row"><span>Cached reads to date</span><span>${fmt(d.cumCached, 0)}</span></div>
        <div class="tt-row"><span>Request input / cached</span><span>${fmt(d.stepIn, 0)} / ${fmt(d.stepCached, 0)}</span></div>
        <div class="tt-row"><span>Request output</span><span>${fmt(d.stepOut, 0)}</span></div>
        <div class="tt-hint">Select to view the request</div>
      `);
    });
    el.addEventListener('mouseleave', () => {
      crosshair.setAttribute('visibility', 'hidden');
      dotTotal.setAttribute('visibility', 'hidden');
      dotCache.setAttribute('visibility', 'hidden');
      hideChartTooltip();
    });
    el.addEventListener('click', () => focusRequestRow(d.q.id));
  });
}
