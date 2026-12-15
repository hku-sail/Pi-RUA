import { escapeHtml as esc, safeHref } from './lib.js';

const num = (x) => (Number.isFinite(x) ? x.toFixed(2) : '—');
const vec = (x) => (Array.isArray(x) ? x.map(num).join(', ') : '—');
const details = (label, value) =>
  `<details><summary>${esc(label)}</summary><pre>${esc(typeof value === 'string' ? value : JSON.stringify(value, null, 2))}</pre></details>`;

function point(p, color, label) {
  if (!Array.isArray(p) || p.length !== 2 || !p.every(Number.isFinite)) return '';
  return `<g stroke="${color}" fill="none" stroke-width="1.5"><title>${esc(label)} (${vec(p)})</title><circle cx="${p[0]}" cy="${p[1]}" r="5"/><path d="M${p[0] - 9},${p[1]}h18 M${p[0]},${p[1] - 9}v18"/></g>`;
}

function picture(episode, sample, prediction, requested, title) {
  const frame = episode.frames.find((f) => f.index === sample?.frame);
  const imgHref = safeHref(frame?.external_image);
  if (!imgHref) return '<p>No matching image recorded</p>';
  const rawSize = Number(episode.calibration?.protocol?.camera_size);
  const size = Number.isFinite(rawSize) && rawSize > 0 ? rawSize : 256;
  return `<figure><figcaption>${esc(title)} · frame ${esc(sample.frame)}</figcaption><svg viewBox="0 0 ${size} ${size}" role="img" aria-label="${esc(title)}"><image href="${esc(imgHref)}" width="${size}" height="${size}"/>${point(requested, '#ffd166', 'Requested-delta prediction')}${point(prediction, '#52c9ff', 'Actual-motion prediction')}${point(sample.pixel, '#ff647c', 'Model annotation')}</svg><p>Model annotation (${vec(sample.pixel)}) px</p><button class="button small" data-action="conversation-frame" data-frame="${esc(sample.frame)}">View frame and action</button> <a href="${esc(imgHref)}" target="_blank" rel="noopener">Original image</a></figure>`;
}

export function calibrationTab(episode) {
  const c = episode.calibration;
  if (!c) return '';
  const records = c.records || [];
  const verified = records.some((r) => r.verified);

  const cards = records
    .map((r, i) => {
      let body = '';
      if (r.kind === 'fit') {
        const m = r.mapping;
        body = `<p>Fit RMSE <strong>${num(m?.fit_rmse_pixels)} px</strong> · condition number ${num(m?.condition)}.</p><p>Local mapping Δpixel = J × Δworld (px/m)</p><table><thead><tr><th></th><th>World X</th><th>World Y</th><th>World Z</th></tr></thead><tbody>${(m?.J_pixels_per_meter || []).map((row, j) => `<tr><th>${j ? 'v down' : 'u right'}</th>${row.map((v) => `<td>${num(v)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
      } else if (r.kind === 'prediction') {
        body = `<p>Pre-action prediction submitted. Requested delta (${vec(r.prediction?.requested_delta)}) m → predicted pixel (${vec(r.prediction?.predicted_pixel)}) px.</p>`;
      } else if (r.sample) {
        const before = r.prediction
          ? [...records.slice(0, i)].reverse().find((x) => x.sample && x.sample.xyz?.every((v, j) => Math.abs(v - r.prediction.xyz?.[j]) < 1e-8))?.sample
          : null;
        body = `<div class="cal-images">${before ? picture(episode, before, null, null, 'Before action') : ''}${picture(episode, r.sample, r.predicted_pixel_using_actual_motion, r.prediction?.predicted_pixel, 'After action / current observation')}</div>`;
        if (r.error_pixels !== undefined) {
          body += `<p class="cal-error">Verification error <strong>${num(r.error_pixels)} px</strong> · ${r.error_pixels <= 6 ? 'Within 6 px threshold' : 'Exceeds 6 px threshold'}</p>`;
        }
        const action = episode.frames.find((f) => f.index === r.sample.frame)?.action;
        body += `<p>EEF world (${vec(r.sample.xyz)}) m${action ? ` · requested delta (${vec(action.command?.delta)}) m · actual delta (${vec(action.feedback?.actual_delta)}) m` : ''}</p>`;
        const offline = c.offline?.rows?.find(
          (x) => x.frame === r.sample.frame && x.purpose === r.purpose && x.model_pixel?.every((v, j) => v === r.sample.pixel[j]),
        );
        if (offline) {
          body += `<details class="cal-offline"><summary>Offline projection check${offline.label_motion_error_px !== undefined ? ` · label error ${num(offline.label_motion_error_px)} px / mapping error ${num(offline.mapping_motion_error_px)} px` : ''}</summary><pre>${esc(JSON.stringify(offline, null, 2))}</pre></details>`;
        }
      }
      const kindLabel = ({ fit: 'Fit mapping', prediction: 'Pre-action prediction', mark: 'Annotated pixel' })[r.kind] || r.kind;
      return `<article class="card cal-record"><h3>${i + 1}. ${esc(kindLabel)} ${esc(r.purpose || '')}</h3><p>action_index ${esc(r.action_index ?? '—')} · simulation_steps ${esc(r.simulation_steps ?? '—')} · verified: ${Boolean(r.verified)}</p>${body}${details('Raw record', r)}</article>`;
    })
    .join('');

  return `<div class="calibration"><section class="card cal-record"><h2>${records.length ? (verified ? 'Calibration verified' : 'Calibration not verified') : 'Baseline: no explicit pixel calibration recorded'}</h2><p>${records.length && !verified ? 'Calibration thresholds were not met. Inspect Trajectory and Events for model behavior; official simulator verdict governs task success.' : 'Recorded inputs and calibration records for this run.'}</p><p>Image size ${esc(c.protocol?.camera_size ?? '—')} × ${esc(c.protocol?.camera_size ?? '—')}. <span style="color:#ff647c">Red: model annotation</span> · <span style="color:#52c9ff">Blue: actual-motion prediction</span> · <span style="color:#ffd166">Yellow: pre-action prediction</span>.</p></section>${cards}<section class="card cal-record"><h2>Launch context &amp; recorded inputs</h2><p>Saved developer instructions, task prompt, tool definitions, and frozen experiment protocol.</p>${details('Developer instructions', c.instructions)}${details('User prompt', c.prompt)}${details('Tool definitions', c.tools)}${details('Frozen protocol', c.protocol)}</section></div>`;
}
