import { escapeHtml, raw, safeCssToken, safeHref, toHtmlString } from '../shared/html.js';
import { formatDate, formatDuration, formatNumber, formatVector, modelLabel } from '../shared/format.js';
import { toast } from '../shared/api.js';

export {
  escapeHtml,
  formatDate,
  formatDuration,
  formatNumber,
  formatVector,
  modelLabel,
  raw,
  safeCssToken,
  safeHref,
  toHtmlString,
  toast,
};

export const ICONS = {
  overview: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  episodes: '<path d="M4 5h16M4 12h16M4 19h16"/><circle cx="7" cy="5" r="1"/><circle cx="15" cy="12" r="1"/><circle cx="10" cy="19" r="1"/>',
  compare: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  protocol: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>',
  database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  checkCircle: '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
  xCircle: '<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6M15 9l-6 6"/>',
  chevronRight: '<path d="m9 18 6-6-6-6"/>',
  chevronLeft: '<path d="m15 18-6-6 6-6"/>',
  arrowLeft: '<path d="m15 18-6-6 6-6M9 12h12"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/>',
  play: '<path d="m8 5 11 7-11 7z"/>',
  pause: '<path d="M9 5v14M15 5v14"/>',
  skipBack: '<path d="M6 5v14M18 6l-9 6 9 6z"/>',
  skipForward: '<path d="M18 5v14M6 6l9 6-9 6z"/>',
  video: '<rect x="3" y="5" width="14" height="14" rx="2"/><path d="m17 10 4-2v8l-4-2z"/>',
  camera: '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3z"/><circle cx="12" cy="13" r="4"/>',
  tool: '<path d="M14.7 6.3a4 4 0 0 0-5-5L7.5 4.5l3 3-4 4-3-3-2.2 2.2a4 4 0 0 0 5 5L12 9.5l3 3-4 4-3-3"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  activity: '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
  success: '<path d="M4 17 9 12l4 3 7-9"/><path d="M15 6h5v5"/>',
  robot: '<rect x="4" y="7" width="16" height="13" rx="3"/><path d="M12 3v4M8 12h.01M16 12h.01M8 16h8"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.01"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4M4 19h16"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h4"/>',
  link: '<path d="M10 13a5 5 0 0 0 7.5.5l2-2a5 5 0 0 0-7-7l-1.2 1.2M14 11a5 5 0 0 0-7.5-.5l-2 2a5 5 0 0 0 7 7l1.2-1.2"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  code: '<path d="m8 9-4 3 4 3M16 9l4 3-4 3M14 5l-4 14"/>',
  message: '<path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z"/>',
  refresh: '<path d="M20 7v5h-5M4 17v-5h5"/><path d="M6.1 8a7 7 0 0 1 11.7-2L20 9M4 15l2.2 3a7 7 0 0 0 11.7-2"/>',
  film: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4M17 9h4M3 15h4M17 15h4"/>',
  layers: '<path d="m12 3 9 4.5-9 4.5-9-4.5L12 3z"/><path d="m3 12 9 4.5 9-4.5M3 16.5 12 21l9-4.5"/>',
  crosshair: '<circle cx="12" cy="12" r="7"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>',
};

export function icon(name, className = '') {
  const safeClasses = String(className || '')
    .split(/\s+/)
    .filter(Boolean)
    .map((tok) => safeCssToken(tok, ''))
    .filter(Boolean)
    .join(' ');
  return `<svg class="icon${safeClasses ? ` ${safeClasses}` : ''}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ICONS.info}</svg>`;
}

export function statusBadge(success, labels = ['SUCCESS', 'FAILED']) {
  return `<span class="status-badge ${success ? 'success' : 'failed'}">${escapeHtml(success ? labels[0] : labels[1])}</span>`;
}

export function armLabel(arm) {
  if (!arm) return '—';
  return String(arm);
}

export function formatTermination(value) {
  return ({ action_budget: 'Action budget', step_budget: 'Step budget', success: 'Task success', runtime_error: 'Runtime error' })[value] || value || '—';
}

export function matchesQualityFilter(episode, quality) {
  if (!quality || quality === 'all') return true;
  const q = episode?.quality;
  if (!q) return false;
  if (quality === 'unreached') return q.unreached_moves > 0;
  if (quality === 'repeated') return q.repeated_targets > 0;
  if (quality === 'low_motion') return q.low_motion_actions > 0;
  if (quality === 'no_grasp') return q.frame_count > 0 && q.grasp_count === 0;
  if (quality === 'invalid_locate') return q.invalid_locates > 0;
  if (quality === 'incomplete') return !q.frame_count || !q.has_video || q.ended === false;
  return true;
}

export function filterEpisodes(episodes, filters) {
  const query = (filters.search || '').trim().toLowerCase();
  return episodes.filter((episode) => {
    if (filters.arm && filters.arm !== 'all' && episode.arm !== filters.arm) return false;
    if (filters.outcome === 'success' && !episode.success) return false;
    if (filters.outcome === 'failed' && episode.success) return false;
    if (filters.outcome === 'verified' && !episode.execution_verified) return false;
    if (!matchesQualityFilter(episode, filters.quality)) return false;
    if (query && !`${episode.episode} ${episode.arm} ${episode.init} ${episode.termination}`.toLowerCase().includes(query)) return false;
    return true;
  });
}

export function metricCard(label, value, foot, iconName, accent = '', suffix = '') {
  const accentClass = accent ? ` ${safeCssToken(accent, '')}` : '';
  return `<article class="metric-card"><div class="metric-label"><span>${escapeHtml(label)}</span>${icon(iconName)}</div><div class="metric-value">${toHtmlString(value)}${suffix ? `<small>${escapeHtml(suffix)}</small>` : ''}</div><div class="metric-foot">${toHtmlString(foot)}</div><div class="metric-accent${accentClass}"></div></article>`;
}

export function qualityHealthStrip(episodes, activeQuality = 'all') {
  const withQuality = episodes.filter((e) => e.quality);
  if (!withQuality.length) return '';
  const items = [
    ['all', 'All signals', withQuality.length, 'neutral'],
    ['unreached', 'Unreached moves', withQuality.filter((e) => matchesQualityFilter(e, 'unreached')).length, 'warning'],
    ['repeated', 'Repeated targets', withQuality.filter((e) => matchesQualityFilter(e, 'repeated')).length, 'warning'],
    ['low_motion', 'Low motion', withQuality.filter((e) => matchesQualityFilter(e, 'low_motion')).length, 'neutral'],
    ['no_grasp', 'No grasp', withQuality.filter((e) => matchesQualityFilter(e, 'no_grasp')).length, 'neutral'],
    ['invalid_locate', 'Invalid locate', withQuality.filter((e) => matchesQualityFilter(e, 'invalid_locate')).length, 'danger'],
    ['incomplete', 'Incomplete / ended=false', withQuality.filter((e) => matchesQualityFilter(e, 'incomplete')).length, 'warning'],
  ].filter(([id, , count]) => id === 'all' || count > 0);
  if (items.length <= 1) return '';
  return `<div class="health-bar" role="group" aria-label="Filter by objective trajectory signals">
    <span class="health-bar-label">Data signals</span>
    ${items.map(([id, label, count, tone]) => `<button class="health-chip ${safeCssToken(tone)} ${activeQuality === id ? 'active' : ''}" data-action="filter-quality" data-quality="${escapeHtml(id)}" aria-pressed="${activeQuality === id}">${escapeHtml(label)}<span class="mono">${escapeHtml(count)}</span></button>`).join('')}
  </div>`;
}

export function filtersMarkup(study, filters, id = 'main', viewMode = 'table') {
  const hasStoryboard = study.episodes.some((e) => Array.isArray(e.storyboard));
  return `<div class="filter-bar">
    <div class="search-box">${icon('search')}<input class="input" id="${safeCssToken(id, 'main')}-search" data-filter="search" value="${escapeHtml(filters.search)}" placeholder="Search episodes, initial states, or outcomes…" aria-label="Search episodes"></div>
    <select class="select" data-filter="arm" aria-label="Filter by experiment arm">
      <option value="all" ${filters.arm === 'all' ? 'selected' : ''}>All arms</option>
      ${study.aggregates.map((arm) => `<option value="${escapeHtml(arm.arm)}" ${filters.arm === arm.arm ? 'selected' : ''}>${escapeHtml(armLabel(arm.arm))}</option>`).join('')}
    </select>
    <select class="select" data-filter="outcome" aria-label="Filter by outcome">
      <option value="all" ${filters.outcome === 'all' ? 'selected' : ''}>All outcomes</option>
      <option value="success" ${filters.outcome === 'success' ? 'selected' : ''}>Success</option>
      <option value="failed" ${filters.outcome === 'failed' ? 'selected' : ''}>Failure</option>
      <option value="verified" ${filters.outcome === 'verified' ? 'selected' : ''}>Audit passed</option>
    </select>
    ${hasStoryboard ? `<div class="segmented view-toggle" role="group" aria-label="Episode list layout">
      <button class="segment ${viewMode === 'table' ? 'active' : ''}" data-action="episode-view" data-view="table" aria-pressed="${viewMode === 'table'}">Table</button>
      <button class="segment ${viewMode === 'filmstrip' ? 'active' : ''}" data-action="episode-view" data-view="filmstrip" aria-pressed="${viewMode === 'filmstrip'}">${icon('film')}Filmstrip</button>
    </div>` : ''}
    <span class="filter-count" id="filter-count"></span>
  </div>${qualityHealthStrip(study.episodes, filters.quality || 'all')}`;
}

function episodeSignalTags(episode) {
  const q = episode.quality;
  if (!q) return '';
  const tags = [];
  if (!q.frame_count) {
    tags.push('<span class="ep-signal warning">no frames</span>');
  } else {
    if (typeof q.path_length_m === 'number') tags.push(`<span class="ep-signal neutral">${escapeHtml(q.path_length_m.toFixed(2))}m path</span>`);
    if (typeof q.max_pos_error_mm === 'number') tags.push(`<span class="ep-signal ${q.unreached_moves > 0 ? 'warning' : 'neutral'}">${q.unreached_moves > 0 ? `${escapeHtml(q.unreached_moves)}/${escapeHtml(q.move_count)} unreached · ` : ''}max ${escapeHtml(q.max_pos_error_mm.toFixed(0))}mm</span>`);
    else if (q.unreached_moves > 0) tags.push(`<span class="ep-signal warning">${escapeHtml(q.unreached_moves)} unreached</span>`);
    if (q.repeated_targets > 0) tags.push(`<span class="ep-signal warning">${escapeHtml(q.repeated_targets)}× repeat</span>`);
    if (q.invalid_locates > 0) tags.push(`<span class="ep-signal danger">${escapeHtml(q.invalid_locates)} inv loc</span>`);
  }
  return tags.length ? `<div class="episode-signals">${tags.join('')}</div>` : '';
}

export function episodeRows(episodes) {
  if (!episodes.length) return `<tr><td colspan="12"><div class="empty-state">${icon('search')}<div>No matching episodes<br><span class="tertiary">Try another filter.</span></div></div></td></tr>`;
  return episodes.map((episode) => `<tr data-action="open-episode" data-id="${escapeHtml(episode.episode)}" tabindex="0" aria-label="Open ${escapeHtml(episode.episode)}">
    <td><div class="episode-cell"><span class="episode-initial">${escapeHtml(episode.init)}</span><div><div class="episode-name">${escapeHtml(episode.episode)}</div><div class="episode-arm">${escapeHtml(armLabel(episode.arm))}</div>${episodeSignalTags(episode)}</div></div></td>
    <td><span class="row-outcome ${episode.success ? 'success-text' : 'danger-text'}">${icon(episode.success ? 'checkCircle' : 'xCircle')}${episode.success ? 'Success' : 'Failure'}</span></td>
    <td class="cell-primary">${escapeHtml(formatTermination(episode.termination))}</td>
    <td class="mono">${escapeHtml(episode.model_calls ?? '—')}</td><td class="mono">${escapeHtml(episode.conversation_messages ?? '—')}</td><td class="mono">${escapeHtml(episode.actions ?? '—')}</td><td class="mono">${escapeHtml(formatNumber(episode.steps))}</td>
    <td class="mono">${escapeHtml(episode.close_actions ?? '—')}</td><td class="mono">${escapeHtml(episode.low_motion_actions ?? '—')}</td>
    <td class="mono">${escapeHtml(formatDuration(episode.wall_seconds))}</td>
    <td>${episode.execution_verified ? `<span class="verify-check" title="Execution audit passed">${icon('checkCircle')}</span>` : '<span class="muted">—</span>'}</td>
    <td><span class="row-chevron">${icon('chevronRight')}</span></td>
  </tr>`).join('');
}

export function episodeFilmstrip(episodes) {
  if (!episodes.length) {
    return `<div class="empty-state">${icon('search')}<div>No matching episodes<br><span class="tertiary">Try another filter.</span></div></div>`;
  }
  return `<div class="filmstrip-list">${episodes.map((episode) => {
    const q = episode.quality || {};
    const frames = episode.storyboard || [];
    const metrics = [
      episode.model_calls != null
        ? (episode.conversation_messages != null ? `${episode.model_calls} turns / ${episode.conversation_messages} msgs` : `${episode.model_calls} turns`)
        : '',
      `${formatNumber(episode.steps)} steps`,
      q.physical_actions ? `${q.physical_actions} phys` : `${episode.actions} events`,
      q.path_length_m != null ? `${q.path_length_m.toFixed(2)}m` : '',
      episode.close_actions != null ? `${episode.close_actions} grasp` : '',
      q.max_pos_error_mm != null ? `err ≤${q.max_pos_error_mm.toFixed(0)}mm` : '',
      formatDuration(episode.wall_seconds),
    ].filter(Boolean);
    const strip = frames.length
      ? frames.map((kf) => {
          const href = safeHref(kf.url);
          if (!href) return '';
          return `<button class="film-frame" data-action="open-episode-frame" data-id="${escapeHtml(episode.episode)}" data-frame="${escapeHtml(kf.index)}" title="Open ${escapeHtml(episode.episode)} at Frame ${escapeHtml(kf.index)} (${escapeHtml(kf.stage)})">
            <img src="${escapeHtml(href)}" loading="lazy" alt="${escapeHtml(episode.episode)} · ${escapeHtml(kf.tag)}">
            <span class="film-frame-caption"><span class="film-tag">${escapeHtml(kf.tag)}</span><span class="mono">${kf.step !== null ? `S${escapeHtml(kf.step)}` : `F${escapeHtml(kf.index)}`}</span></span>
          </button>`;
        }).join('')
      : `<div class="film-empty">${icon('camera')}<span>No recorded camera frames (${escapeHtml(formatTermination(episode.termination))})</span></div>`;
    return `<article class="filmstrip-card">
      <div class="filmstrip-head">
        <div class="filmstrip-head-top">
          <button class="filmstrip-title-btn" data-action="open-episode" data-id="${escapeHtml(episode.episode)}">
            <span class="episode-initial">${escapeHtml(episode.init)}</span>
            <span class="filmstrip-id-wrap"><strong class="episode-name">${escapeHtml(episode.episode)}</strong><span class="episode-arm">${escapeHtml(armLabel(episode.arm))}</span></span>
          </button>
          <div class="filmstrip-actions">
            ${statusBadge(episode.success)}
            <button class="button small ghost" data-action="open-episode-frame" data-id="${escapeHtml(episode.episode)}" data-frame="0">${icon('camera')}Frames</button>
          </div>
        </div>
        <div class="filmstrip-head-sub">
          <span class="filmstrip-metrics mono">${escapeHtml(metrics.join(' · '))}</span>
          ${episodeSignalTags(episode)}
        </div>
      </div>
      <div class="filmstrip-frames">${strip}</div>
    </article>`;
  }).join('')}</div>`;
}

export function episodesCard(study, filters, { showFilters = true, limit = null, viewMode = 'table' } = {}) {
  const filtered = filterEpisodes(study.episodes, filters);
  const visible = limit ? filtered.slice(0, limit) : filtered;
  const useFilmstrip = showFilters && viewMode === 'filmstrip' && study.episodes.some((e) => Array.isArray(e.storyboard));
  return `<section class="card" id="episodes-card">
    <div class="card-header"><div class="card-title">${icon('episodes')}Episodes</div><span class="card-meta">${useFilmstrip ? 'Click any keyframe thumbnail to jump straight to that frame' : 'Select an episode to inspect its trajectory'}</span></div>
    ${showFilters ? filtersMarkup(study, filters, 'main', useFilmstrip ? 'filmstrip' : 'table') : ''}
    ${useFilmstrip
      ? `<div id="episode-filmstrip-body" data-full-count="${filtered.length}">${episodeFilmstrip(visible)}</div>`
      : `<div class="table-wrap"><table><thead><tr><th>Episode</th><th>Outcome</th><th>Termination</th><th>Model turns</th><th>Conv msgs</th><th>Actions</th><th>Simulation steps</th><th>Grasps</th><th>Low motion</th><th>Duration</th><th>Audit</th><th></th></tr></thead><tbody id="episode-table-body" data-full-count="${filtered.length}" data-limit="${limit || ''}">${episodeRows(visible)}</tbody></table></div>`}
  </section>`;
}

export function syntaxJson(value) {
  return escapeHtml(JSON.stringify(value, null, 2));
}
