import { icon, escapeHtml, safeCssToken, formatVector, formatNumber } from './lib.js';
import { evidenceForFrame, toolReceipt } from './step-location.js';
import {
  analyzeEpisodeTrajectory,
  frameStage,
  locatePinsForCamera,
  stageTone,
} from './trajectory-analysis.js';

export { analyzeEpisodeTrajectory, frameStage, locatePinsForCamera, stageTone };

export function renderEpisodeQualityBar(episode, analysis = analyzeEpisodeTrajectory(episode)) {
  const s = analysis.summary;
  if (!s.frameCount) {
    if (episode.format !== 'work_dir') return '';
    return `<div class="quality-ribbon empty" aria-label="Trajectory quality summary"><span class="quality-flag warning">${icon('info')}No recorded frames</span>${!episode.video ? '<span class="quality-flag warning">No rollout video</span>' : ''}<span class="quality-note">This episode terminated before recording camera observations.</span></div>`;
  }

  const metrics = [];
  if (s.physicalCount > 0) {
    const breakdown = [
      s.moveCount ? `${s.moveCount} move` : '',
      s.graspCount ? `${s.graspCount} grasp` : '',
      s.releaseCount ? `${s.releaseCount} release` : '',
      s.holdCount ? `${s.holdCount} hold` : '',
    ]
      .filter(Boolean)
      .join(' · ');
    metrics.push(`<span class="quality-stat"><span class="quality-k">Physical</span><strong class="mono">${s.physicalCount}</strong><small>${escapeHtml(breakdown)}</small></span>`);
  }
  if (s.pathLengthM !== null) {
    metrics.push(`<span class="quality-stat"><span class="quality-k">EEF Path</span><strong class="mono">${s.pathLengthM.toFixed(2)} m</strong></span>`);
  }
  if (s.moveCount > 0 && s.maxPosErrorMm !== null) {
    const reached = s.moveCount - s.unreachedMoves;
    metrics.push(`<span class="quality-stat"><span class="quality-k">Move Reach</span><strong class="mono">${reached}/${s.moveCount}</strong><small>max ${s.maxPosErrorMm.toFixed(1)} mm</small></span>`);
  }
  if (s.minGripper !== null && s.maxGripper !== null) {
    metrics.push(`<span class="quality-stat"><span class="quality-k">Gripper</span><strong class="mono">${s.minGripper.toFixed(2)}–${s.maxGripper.toFixed(2)}</strong></span>`);
  }
  metrics.push(`<span class="quality-stat"><span class="quality-k">Dual-Cam</span><strong class="mono">${s.dualCamCount}/${s.frameCount}</strong></span>`);

  const flags = [];
  if (s.unreachedMoves > 0) flags.push(`<span class="quality-flag warning">${s.unreachedMoves} unreached</span>`);
  if (s.repeatedTargets > 0) flags.push(`<span class="quality-flag warning">${s.repeatedTargets} repeated target${s.repeatedTargets > 1 ? 's' : ''}</span>`);
  if (s.lowMotionCount > 0) flags.push(`<span class="quality-flag neutral">${s.lowMotionCount} low motion</span>`);
  if (s.invalidLocates > 0) flags.push(`<span class="quality-flag danger">${s.invalidLocates} invalid locate</span>`);
  if (s.ended === false) flags.push('<span class="quality-flag neutral">ended=false</span>');

  return `<div class="quality-ribbon" aria-label="Trajectory telemetry summary"><div class="quality-stats">${metrics.join('')}</div>${flags.length ? `<div class="quality-flags">${flags.join('')}</div>` : ''}</div>`;
}

function frameX(index, count, width = 600, pad = 10) {
  if (count <= 1) return width / 2;
  return pad + (index / (count - 1)) * (width - pad * 2);
}

function telemetryReadoutText(point) {
  if (!point) return 'No frame selected';
  const parts = [];
  if (point.z !== null) parts.push(`Z ${point.z.toFixed(3)} m`);
  if (point.deltaMm !== null) parts.push(`Δ ${point.deltaMm.toFixed(1)} mm`);
  if (point.deltaRotDeg !== null && point.deltaRotDeg >= 1) parts.push(`Δrot ${point.deltaRotDeg.toFixed(1)}°`);
  if (point.gripper !== null) {
    const cmd = point.gripperCmd !== null ? ` / cmd ${point.gripperCmd.toFixed(2)}` : '';
    parts.push(`Grip ${point.gripper.toFixed(2)}${cmd}`);
  }
  if (point.posErrorMm !== null) parts.push(`Err ${point.posErrorMm.toFixed(1)} mm`);
  return parts.length ? parts.join(' · ') : `${point.stage} (no EEF telemetry on this frame)`;
}

export function renderTelemetryStrip(episode, current, analysis = analyzeEpisodeTrajectory(episode)) {
  const { points, summary } = analysis;
  if (!summary.hasTelemetry || points.length < 2) return '';

  const W = 600;
  const H = 96;
  const pad = 10;
  const count = points.length;

  const zMin = summary.minZ ?? 0;
  const zMax = summary.maxZ ?? 1;
  const zSpan = Math.max(0.02, zMax - zMin);
  const zY = (z) => 29 - ((z - zMin) / zSpan) * 23;
  const zCoords = points.filter((p) => p.z !== null).map((p) => [frameX(p.position, count, W, pad), zY(p.z), p]);
  const zPath = zCoords.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const zArea =
    zCoords.length >= 2
      ? `${zPath} L${zCoords[zCoords.length - 1][0].toFixed(1)},30 L${zCoords[0][0].toFixed(1)},30 Z`
      : '';

  const maxDelta = Math.max(25, summary.maxDeltaMm ?? 25);
  const barW = Math.max(3, Math.min(12, ((W - pad * 2) / Math.max(1, count)) * 0.56));
  const deltaBars = points
    .map((p) => {
      if (p.deltaMm === null) return '';
      const x = frameX(p.position, count, W, pad);
      const bh = Math.max(1.5, Math.min(20, (p.deltaMm / maxDelta) * 20));
      const fill = p.poseReached === false ? 'var(--warning)' : p.lowMotion ? '#b9aa96' : 'var(--info)';
      return `<rect x="${(x - barW / 2).toFixed(1)}" y="${(58 - bh).toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="1" fill="${fill}" opacity="${p.lowMotion ? '0.65' : '0.85'}"/>`;
    })
    .join('');

  const gY = (g) => 82 - Math.max(0, Math.min(1, g)) * 17;
  const gActualCoords = points.filter((p) => p.gripper !== null).map((p) => [frameX(p.position, count, W, pad), gY(p.gripper), p]);
  const gCmdCoords = points.filter((p) => p.gripperCmd !== null).map((p) => [frameX(p.position, count, W, pad), gY(p.gripperCmd), p]);
  const gActualPath = gActualCoords.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const gCmdPath = gCmdCoords.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');

  const holdBands = gActualCoords
    .map(([x, , p]) =>
      p.gripper >= 0.06 && p.gripper <= 0.85
        ? `<rect x="${(x - barW * 0.7).toFixed(1)}" y="63" width="${(barW * 1.4).toFixed(1)}" height="20" fill="var(--success)" opacity="0.12"/>`
        : '',
    )
    .join('');

  const eventTicks = points
    .map((p) => {
      const x = frameX(p.position, count, W, pad);
      if (p.stage === 'grasp') return `<circle cx="${x.toFixed(1)}" cy="90.5" r="3" fill="var(--success)"/>`;
      if (p.stage === 'release') return `<circle cx="${x.toFixed(1)}" cy="90.5" r="3" fill="var(--purple)"/>`;
      if (p.stage === 'locate') {
        const bad = p.locate?.geometry?.valid === false;
        return `<rect x="${(x - 2.2).toFixed(1)}" y="88.3" width="4.4" height="4.4" transform="rotate(45 ${x.toFixed(1)} 90.5)" fill="${bad ? 'var(--danger)' : 'var(--info)'}"/>`;
      }
      if (p.poseReached === false) {
        return `<polygon points="${x.toFixed(1)},87.5 ${(x - 2.6).toFixed(1)},93 ${(x + 2.6).toFixed(1)},93" fill="var(--warning)"/>`;
      }
      return '';
    })
    .join('');

  const curIdx = Number.isInteger(current) && current >= 0 && current < count ? current : 0;
  const curX = frameX(curIdx, count, W, pad);
  const curPoint = Number.isInteger(current) ? points[current] : null;

  return `<div class="telemetry-strip" id="telemetry-strip" data-count="${count}">
    <div class="telemetry-header">
      <div class="telemetry-legend">
        <span class="tleg"><i class="tleg-dot brand"></i>Z height</span>
        <span class="tleg"><i class="tleg-dot info"></i>ΔEEF</span>
        <span class="tleg"><i class="tleg-dot success"></i>Gripper</span>
        <span class="tleg"><i class="tleg-dot warning"></i>Unreached</span>
      </div>
      <span class="telemetry-readout mono" id="telemetry-readout">${escapeHtml(telemetryReadoutText(curPoint))}</span>
    </div>
    <div class="telemetry-canvas" data-telemetry-seek="true" title="Click anywhere on telemetry tracks to jump to that frame">
      <svg class="telemetry-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">
        <line x1="${pad}" y1="32.5" x2="${W - pad}" y2="32.5" stroke="var(--hairline)" stroke-width="0.7"/>
        <line x1="${pad}" y1="60.5" x2="${W - pad}" y2="60.5" stroke="var(--hairline)" stroke-width="0.7"/>
        <line x1="${pad}" y1="84.5" x2="${W - pad}" y2="84.5" stroke="var(--hairline)" stroke-width="0.7"/>
        ${zArea ? `<path d="${zArea}" fill="var(--brand)" opacity="0.09"/>` : ''}
        ${zPath ? `<path d="${zPath}" fill="none" stroke="var(--brand)" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>` : ''}
        ${deltaBars}
        ${holdBands}
        ${gCmdPath ? `<path d="${gCmdPath}" fill="none" stroke="var(--ink-tertiary)" stroke-width="1" stroke-dasharray="3 2" opacity="0.65"/>` : ''}
        ${gActualPath ? `<path d="${gActualPath}" fill="none" stroke="var(--success)" stroke-width="1.5" stroke-linejoin="round"/>` : ''}
        ${eventTicks}
        <line id="telemetry-cursor" x1="${curX.toFixed(1)}" y1="2" x2="${curX.toFixed(1)}" y2="${H - 2}" stroke="var(--brand-hover)" stroke-width="1.5" ${curPoint ? '' : 'opacity="0"'}/>
      </svg>
    </div>
  </div>`;
}

export function syncTelemetryStrip(episode, current) {
  const strip = document.getElementById('telemetry-strip');
  if (!strip || !episode) return;
  const analysis = analyzeEpisodeTrajectory(episode);
  const count = analysis.points.length;
  const hasFrame = Number.isInteger(current) && current >= 0 && current < count;
  const cursor = document.getElementById('telemetry-cursor');
  if (cursor) {
    if (hasFrame) {
      const x = frameX(current, count, 600, 10).toFixed(1);
      cursor.setAttribute('x1', x);
      cursor.setAttribute('x2', x);
      cursor.setAttribute('opacity', '1');
    } else {
      cursor.setAttribute('opacity', '0');
    }
  }
  const readout = document.getElementById('telemetry-readout');
  if (readout) {
    readout.textContent = telemetryReadoutText(hasFrame ? analysis.points[current] : null);
  }
}

function projectBounds(coords) {
  const xs = coords.map((c) => c[0]);
  const ys = coords.map((c) => c[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const span = Math.max(0.08, maxX - minX, maxY - minY) * 1.18;
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  return { minX: cx - span / 2, maxX: cx + span / 2, minY: cy - span / 2, maxY: cy + span / 2, span };
}

function lerpColor(t) {
  const r = Math.round(148 + (166 - 148) * t);
  const g = Math.round(138 + (83 - 138) * t);
  const b = Math.round(124 + (56 - 124) * t);
  return `rgb(${r},${g},${b})`;
}

function renderProjectionSvg(points, current, axisA, axisB, labelA, labelB, idSuffix) {
  const valid = points.filter((p) => p.pos);
  const allCoords = [];
  for (const p of valid) {
    allCoords.push([p.pos[axisA], p.pos[axisB]]);
    if (p.targetPos) allCoords.push([p.targetPos[axisA], p.targetPos[axisB]]);
  }
  const locatePts = points
    .filter((p) => p.locate?.geometry?.valid && Array.isArray(p.locate.geometry.point_xyz))
    .map((p) => ({ pos: p.locate.geometry.point_xyz, framePos: p.position }));
  for (const lp of locatePts) allCoords.push([lp.pos[axisA], lp.pos[axisB]]);

  const bounds = projectBounds(allCoords);
  const W = 230;
  const H = 176;
  const padL = 24;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const mapX = (v) => padL + ((v - bounds.minX) / bounds.span) * plotW;
  const mapY = (v) => padT + plotH - ((v - bounds.minY) / bounds.span) * plotH;

  const grid = [0.25, 0.5, 0.75]
    .map((f) => {
      const gx = (padL + f * plotW).toFixed(1);
      const gy = (padT + f * plotH).toFixed(1);
      return `<line x1="${gx}" y1="${padT}" x2="${gx}" y2="${padT + plotH}" stroke="var(--hairline)" stroke-width="0.6" stroke-dasharray="2 2"/>
      <line x1="${padL}" y1="${gy}" x2="${padL + plotW}" y2="${gy}" stroke="var(--hairline)" stroke-width="0.6" stroke-dasharray="2 2"/>`;
    })
    .join('');

  const segs = [];
  for (let i = 1; i < valid.length; i += 1) {
    const a = valid[i - 1];
    const b = valid[i];
    const t = valid.length > 1 ? i / (valid.length - 1) : 1;
    segs.push(`<line x1="${mapX(a.pos[axisA]).toFixed(1)}" y1="${mapY(a.pos[axisB]).toFixed(1)}" x2="${mapX(b.pos[axisA]).toFixed(1)}" y2="${mapY(b.pos[axisB]).toFixed(1)}" stroke="${lerpColor(t)}" stroke-width="2" stroke-linecap="round"/>`);
  }

  const targetOverlay = valid
    .filter((p) => p.targetPos)
    .map((p) => {
      const ax = mapX(p.pos[axisA]);
      const ay = mapY(p.pos[axisB]);
      const tx = mapX(p.targetPos[axisA]);
      const ty = mapY(p.targetPos[axisB]);
      const stroke = p.poseReached === false ? 'var(--warning)' : 'var(--ink-tertiary)';
      return `<line x1="${ax.toFixed(1)}" y1="${ay.toFixed(1)}" x2="${tx.toFixed(1)}" y2="${ty.toFixed(1)}" stroke="${stroke}" stroke-width="1" stroke-dasharray="2.5 2" opacity="0.75"/>
      <circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="2.7" fill="none" stroke="${stroke}" stroke-width="1.1"/>`;
    })
    .join('');

  const locateOverlay = locatePts
    .map((lp) => {
      const lx = mapX(lp.pos[axisA]);
      const ly = mapY(lp.pos[axisB]);
      return `<g class="spatial-point" data-action="select-frame" data-frame="${lp.framePos}" tabindex="0" role="button" aria-label="Locate point at Frame ${lp.framePos}">
      <rect x="${(lx - 3).toFixed(1)}" y="${(ly - 3).toFixed(1)}" width="6" height="6" transform="rotate(45 ${lx.toFixed(1)} ${ly.toFixed(1)})" fill="none" stroke="var(--info)" stroke-width="1.3"/>
    </g>`;
    })
    .join('');

  const orderedValid = [...valid].sort((a, b) => {
    const rank = (p) => (p.stage === 'grasp' || p.stage === 'release' ? 2 : p.poseReached === false ? 1 : 0);
    return rank(a) - rank(b) || a.position - b.position;
  });
  const firstPos = valid[0]?.position;
  const nodes = orderedValid
    .map((p) => {
      const isStart = p.position === firstPos;
      const x = mapX(p.pos[axisA]);
      const y = mapY(p.pos[axisB]);
      let fill = isStart ? 'var(--ink)' : 'var(--surface-1)';
      let stroke = isStart ? 'var(--ink)' : 'var(--brand)';
      let r = isStart ? 3.5 : 2.8;
      if (p.stage === 'grasp') { fill = 'var(--success)'; stroke = 'var(--success)'; r = 4.2; }
      else if (p.stage === 'release') { fill = 'var(--surface-1)'; stroke = 'var(--purple)'; r = 4.2; }
      else if (p.poseReached === false) { fill = 'var(--warning)'; stroke = 'var(--warning)'; r = 3.2; }
      return `<circle class="spatial-node" data-action="select-frame" data-frame="${p.position}" data-spatial-frame="${p.position}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1.4"><title>Frame ${escapeHtml(p.frameId)}${p.step !== null ? ` · Step ${escapeHtml(p.step)}` : ''} · ${escapeHtml(p.stage)}</title></circle>`;
    })
    .join('');

  const cur = Number.isInteger(current) ? points[current] : null;
  const curPos = cur?.pos || null;
  const cx = curPos ? mapX(curPos[axisA]).toFixed(1) : '0';
  const cy = curPos ? mapY(curPos[axisB]).toFixed(1) : '0';

  return `<figure class="spatial-panel">
    <figcaption class="spatial-caption"><span>${labelA}–${labelB} ${idSuffix === 'xy' ? 'Top-down' : 'Side elevation'}</span><span class="mono">${(bounds.span * 100).toFixed(0)} cm box</span></figcaption>
    <svg class="spatial-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="EEF ${labelA}${labelB} trajectory projection">
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" rx="4" fill="var(--surface-2)" stroke="var(--hairline)" stroke-width="0.9"/>
      ${grid}
      ${targetOverlay}
      ${segs.join('')}
      ${locateOverlay}
      ${nodes}
      <g id="spatial-cursor-${idSuffix}" data-min-x="${bounds.minX}" data-min-y="${bounds.minY}" data-span="${bounds.span}" data-axis-a="${axisA}" data-axis-b="${axisB}" ${curPos ? '' : 'opacity="0"'}>
        <circle cx="${cx}" cy="${cy}" r="7.5" fill="var(--brand)" opacity="0.16"/>
        <circle cx="${cx}" cy="${cy}" r="4.5" fill="none" stroke="var(--brand-hover)" stroke-width="2"/>
      </g>
      <text x="${padL + plotW / 2}" y="${H - 5}" text-anchor="middle" class="spatial-axis-label">${labelA} (m)</text>
      <text x="10" y="${padT + plotH / 2}" text-anchor="middle" transform="rotate(-90 10 ${padT + plotH / 2})" class="spatial-axis-label">${labelB} (m)</text>
    </svg>
  </figure>`;
}

export function renderSpatialPathCard(episode, current, analysis = analyzeEpisodeTrajectory(episode)) {
  const { points, summary } = analysis;
  if (!summary.hasSpatial) return '';
  const cur = Number.isInteger(current) ? points[current] : null;
  const posText = cur?.pos ? `EEF [${cur.pos.map((v) => v.toFixed(3)).join(', ')}] m` : 'No EEF pose on this frame';
  return `<section class="card spatial-card" id="spatial-path-card">
    <div class="card-header">
      <div class="card-title">${icon('activity')}3D EEF Path Projection</div>
      <span class="card-meta mono" id="spatial-readout">${escapeHtml(posText)} · path ${summary.pathLengthM.toFixed(2)} m</span>
    </div>
    <div class="spatial-grid">
      ${renderProjectionSvg(points, current, 0, 1, 'X', 'Y', 'xy')}
      ${renderProjectionSvg(points, current, 0, 2, 'X', 'Z', 'xz')}
    </div>
    <div class="spatial-legend">
      <span><i class="sleg-swatch start"></i>Start → End</span>
      <span><i class="sleg-swatch target"></i>Target vs Actual</span>
      <span><i class="sleg-swatch grasp"></i>Grasp</span>
      <span><i class="sleg-swatch release"></i>Release</span>
      <span><i class="sleg-swatch locate"></i>Locate 3D</span>
      <span class="spatial-hint">Click any point to jump</span>
    </div>
  </section>`;
}

export function syncSpatialPath(episode, current) {
  const card = document.getElementById('spatial-path-card');
  if (!card || !episode) return;
  const analysis = analyzeEpisodeTrajectory(episode);
  const point = Number.isInteger(current) ? analysis.points[current] : null;
  const pos = point?.pos || null;
  for (const suffix of ['xy', 'xz']) {
    const g = document.getElementById(`spatial-cursor-${suffix}`);
    if (!g) continue;
    if (!pos) {
      g.setAttribute('opacity', '0');
      continue;
    }
    const minX = Number(g.dataset.minX);
    const minY = Number(g.dataset.minY);
    const span = Number(g.dataset.span) || 1;
    const axisA = Number(g.dataset.axisA);
    const axisB = Number(g.dataset.axisB);
    const x = (24 + ((pos[axisA] - minX) / span) * (230 - 24 - 14)).toFixed(1);
    const y = (14 + (176 - 14 - 22) - ((pos[axisB] - minY) / span) * (176 - 14 - 22)).toFixed(1);
    g.setAttribute('opacity', '1');
    g.querySelectorAll('circle').forEach((c) => {
      c.setAttribute('cx', x);
      c.setAttribute('cy', y);
    });
  }
  const readout = document.getElementById('spatial-readout');
  if (readout) {
    const posText = pos ? `EEF [${pos.map((v) => v.toFixed(3)).join(', ')}] m` : 'No EEF pose on this frame';
    readout.textContent = `${posText} · path ${analysis.summary.pathLengthM.toFixed(2)} m`;
  }
}

export function locateOverlayMarkup(frame, cameraSlot, analysis, enabled = true) {
  if (!enabled || !frame) return '';
  const pins = locatePinsForCamera(frame, cameraSlot, analysis);
  if (!pins.length) return '';

  const marks = pins
    .map((pin) => {
      const color = pin.valid ? '#0d9488' : '#dc2626';
      const dash = pin.valid ? '' : 'stroke-dasharray="2.5 2"';
      const cx = pin.xPct.toFixed(2);
      const cy = pin.yPct.toFixed(2);
      const tagLeft = pin.xPct > 78 ? (pin.xPct - 18).toFixed(2) : (pin.xPct + 3.2).toFixed(2);
      const tagTop = pin.yPct < 14 ? (pin.yPct + 6).toFixed(2) : (pin.yPct - 3.5).toFixed(2);
      return `<g>
      <circle cx="${cx}" cy="${cy}" r="${pin.isSelf ? '4.6' : '3.4'}" fill="none" stroke="#fff" stroke-width="1.35" opacity="0.92"/>
      <circle cx="${cx}" cy="${cy}" r="${pin.isSelf ? '4.6' : '3.4'}" fill="none" stroke="${color}" stroke-width="0.9" ${dash}/>
      ${pin.isSelf ? '' : `<line x1="${(pin.xPct - 5.2).toFixed(2)}" y1="${cy}" x2="${(pin.xPct - 1.8).toFixed(2)}" y2="${cy}" stroke="${color}" stroke-width="0.9"/>
      <line x1="${(pin.xPct + 1.8).toFixed(2)}" y1="${cy}" x2="${(pin.xPct + 5.2).toFixed(2)}" y2="${cy}" stroke="${color}" stroke-width="0.9"/>
      <line x1="${cx}" y1="${(pin.yPct - 5.2).toFixed(2)}" x2="${cx}" y2="${(pin.yPct - 1.8).toFixed(2)}" stroke="${color}" stroke-width="0.9"/>
      <line x1="${cx}" y1="${(pin.yPct + 1.8).toFixed(2)}" x2="${cx}" y2="${(pin.yPct + 5.2).toFixed(2)}" stroke="${color}" stroke-width="0.9"/>`}
      <rect x="${tagLeft}" y="${(Number(tagTop) - 3.6).toFixed(2)}" width="15" height="5.4" rx="1.2" fill="rgba(250,249,245,0.92)" stroke="${color}" stroke-width="0.45"/>
      <text x="${(Number(tagLeft) + 7.5).toFixed(2)}" y="${(Number(tagTop) + 0.1).toFixed(2)}" text-anchor="middle" font-size="3.1" font-family="monospace" font-weight="700" fill="${color}">${escapeHtml(pin.label)}</text>
    </g>`;
    })
    .join('');

  const summary = pins.map((p) => `${p.label}(r${p.row},c${p.col})${p.valid ? '' : ' !'}`).join(' · ');
  return `<svg class="camera-overlay-svg" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${marks}</svg><span class="camera-pin-badge mono">${escapeHtml(summary)}</span>`;
}

export function renderFrameContextSidebar(episode, current, analysis = analyzeEpisodeTrajectory(episode)) {
  const frame = Number.isInteger(current) ? episode.frames?.[current] : null;
  if (!frame) return '<div class="context-empty">Select a frame to inspect the paired Assistant decision and tool output.</div>';
  const link = evidenceForFrame(episode, current);
  const messages = episode.conversation?.messages || [];
  const byIdx = new Map(messages.map((m) => [m.index, m]));

  const pairedCmd = frame.paired_command || null;
  const decisionMsg = pairedCmd ? byIdx.get(pairedCmd.assistant_index) : link ? byIdx.get(link.assistant_index) : null;
  const receiptMsg = link ? toolReceipt(episode, link) : null;
  const point = analysis.points[current];

  const blocks = [];
  if (decisionMsg) {
    const title = pairedCmd
      ? `Paired ${pairedCmd.name} · Assistant #${decisionMsg.index + 1}`
      : `${link?.name || 'Decision'} · Assistant #${decisionMsg.index + 1}`;
    const thinking = decisionMsg.thinking
      ? `<details class="context-fold" open><summary>Reasoning (${decisionMsg.thinking.length} chars)</summary><div class="context-prose">${escapeHtml(decisionMsg.thinking.slice(0, 1400))}${decisionMsg.thinking.length > 1400 ? '…' : ''}</div></details>`
      : '';
    const text = decisionMsg.content?.trim()
      ? `<div class="context-prose">${escapeHtml(decisionMsg.content.slice(0, 800))}${decisionMsg.content.length > 800 ? '…' : ''}</div>`
      : '';
    const argsObj = pairedCmd?.arguments ?? link?.arguments;
    const cmdBriefParts = [];
    const tPose = argsObj?.targets?.[0]?.pose;
    if (Array.isArray(tPose) && tPose.length >= 3) cmdBriefParts.push(`target [${tPose.slice(0, 3).map((v) => Number(v).toFixed(3)).join(', ')}]`);
    if (argsObj?.profile) cmdBriefParts.push(`profile ${argsObj.profile}`);
    if (argsObj?.max_steps != null) cmdBriefParts.push(`max ${argsObj.max_steps} steps`);
    if (argsObj?.steps != null) cmdBriefParts.push(`${argsObj.steps} steps`);
    if (argsObj?.position_tolerance_m != null) cmdBriefParts.push(`tol ${(Number(argsObj.position_tolerance_m) * 1000).toFixed(0)} mm`);
    const cmdBrief = cmdBriefParts.length ? `<div class="context-brief mono">${escapeHtml(cmdBriefParts.join(' · '))}</div>` : '';
    const argsBlock = argsObj
      ? `<details class="context-fold" ${!thinking && !text ? 'open' : ''}><summary>Tool call arguments</summary><pre class="context-json">${escapeHtml(JSON.stringify(argsObj, null, 2))}</pre></details>`
      : '';
    blocks.push(`<div class="context-card">
      <div class="context-card-head"><span class="context-role assistant">DECISION</span><strong>${escapeHtml(title)}</strong></div>
      ${cmdBrief}${thinking}${text}${argsBlock}
      <button class="button small ghost" data-action="linked-scroll-message" data-target="conversation-message-${escapeHtml(decisionMsg.index)}">${icon('message')}Jump to Message #${escapeHtml(decisionMsg.index + 1)}</button>
    </div>`);
  }

  if (point?.locate) {
    const g = point.locate.geometry || {};
    const vals = Array.isArray(g.reprojection_errors_px)
      ? g.reprojection_errors_px
      : g.reprojection_errors_px && typeof g.reprojection_errors_px === 'object'
        ? Object.values(g.reprojection_errors_px)
        : [];
    const reprojText = vals.length ? `${vals.map((v) => Number(v).toFixed(2)).join(' / ')} px` : '—';
    blocks.push(`<div class="context-card">
      <div class="context-card-head"><span class="context-role tool">LOCATE</span><strong>${g.valid === false ? 'Geometry invalid' : 'Triangulated 3D point'}</strong></div>
      <dl class="context-dl">
        <dt>3D Point</dt><dd class="mono">${escapeHtml(formatVector(g.point_xyz))}</dd>
        <dt>Ray angle</dt><dd class="mono">${typeof g.ray_angle_deg === 'number' ? `${g.ray_angle_deg.toFixed(1)}°` : '—'}</dd>
        <dt>Reproj err</dt><dd class="mono">${escapeHtml(reprojText)}</dd>
        ${g.reasons?.length ? `<dt>Reasons</dt><dd class="danger-text mono">${escapeHtml(g.reasons.join(', '))}</dd>` : ''}
      </dl>
    </div>`);
  }

  if (receiptMsg) {
    blocks.push(`<div class="context-card">
      <div class="context-card-head"><span class="context-role tool">RECEIPT</span><strong>Tool #${escapeHtml(receiptMsg.index + 1)} · ${escapeHtml(link?.name || 'tool')}</strong></div>
      <details class="context-fold"><summary>Raw receipt (${String(receiptMsg.content || '').length} chars)</summary><pre class="context-json">${escapeHtml(String(receiptMsg.content || '').slice(0, 2200))}</pre></details>
    </div>`);
  }

  if (!blocks.length) {
    return '<div class="context-empty">No linked conversation message for this frame.</div>';
  }
  return `<div class="context-stack">${blocks.join('')}</div>`;
}

export function renderVideoActionBar(episode, analysis = analyzeEpisodeTrajectory(episode)) {
  const totalSteps = Math.max(episode.steps || 0, analysis.summary.maxStep || 0);
  const actionFrames = analysis.points.filter((p) => p.step !== null && (p.isPhysical || p.position === 0 || p.position === analysis.points.length - 1));
  if (!episode.video || !totalSteps || !actionFrames.length) return '';

  const ticks = actionFrames
    .map((p) => {
      const ratio = Math.max(0, Math.min(1, p.step / totalSteps));
      const tone = safeCssToken(p.poseReached === false ? 'warning' : stageTone(p.stage));
      const label = `S${p.step} · ${p.stage}`;
      return `<button class="video-tick ${tone}" style="left:${(ratio * 100).toFixed(2)}%" data-action="video-seek-step" data-ratio="${ratio.toFixed(6)}" data-step="${escapeHtml(p.step)}" data-frame="${p.position}" title="${escapeHtml(label)} (Frame ${escapeHtml(p.frameId)})"></button>`;
    })
    .join('');

  const chips = actionFrames
    .map((p) => {
      const ratio = Math.max(0, Math.min(1, p.step / totalSteps));
      const tone = safeCssToken(p.poseReached === false ? 'warning' : stageTone(p.stage));
      const extra =
        p.posErrorMm !== null && p.poseReached === false
          ? ` · ${p.posErrorMm.toFixed(0)}mm`
          : p.stage === 'grasp' && p.gripper !== null
            ? ` · g${p.gripper.toFixed(2)}`
            : '';
      return `<button class="video-action-chip ${tone}" data-action="video-seek-step" data-ratio="${ratio.toFixed(6)}" data-step="${escapeHtml(p.step)}" data-frame="${p.position}"><span class="mono">S${escapeHtml(p.step)}</span><span>${escapeHtml(p.stage)}${escapeHtml(extra)}</span></button>`;
    })
    .join('');

  return `<div class="video-sync-panel" id="video-sync-panel" data-total-steps="${totalSteps}">
    <div class="video-sync-controls">
      <div class="segmented" role="group" aria-label="Playback speed">
        ${[0.5, 1, 1.5, 2].map((rate) => `<button class="segment ${rate === 1 ? 'active' : ''}" data-action="video-rate" data-rate="${rate}">${rate}×</button>`).join('')}
      </div>
      <button class="button small ghost" id="video-loop-toggle" data-action="video-toggle-loop" aria-pressed="false">${icon('refresh')}Loop ±2s around selected step</button>
      <span class="video-sync-status mono" id="video-sync-status">Click any physical step to seek · ${formatNumber(totalSteps)} total sim steps</span>
    </div>
    <div class="video-tick-rail" aria-label="Physical action timeline markers">${ticks}</div>
    <div class="video-action-chips">${chips}</div>
  </div>`;
}
