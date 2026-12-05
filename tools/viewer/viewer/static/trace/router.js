import { fetchJson } from '../shared/api.js';
import {
  armLabel,
  episodeFilmstrip,
  episodeRows,
  escapeHtml,
  filterEpisodes,
  icon,
  safeCssToken,
  toast,
} from './lib.js';
import {
  buildSameTaskPeers,
  currentPositionUrl,
  ensureDefaultBenchEnv,
  parseRoute,
  reader,
  selectedRunsStampsKey,
  signalArrival,
  state,
  stripEpisodeQueryParams,
  studyRunsQuery,
  syncPositionUrl,
  syncRunsQueryUrl,
} from './store.js';
import { renderOverview, renderEpisodes, renderComparison, renderProtocol } from './views-study.js';
import { renderRunsView, renderRunMetaDialog } from './views-runs.js';
import { renderBenchmarksView } from './views-benchmarks.js';
import { renderTraceCompare } from './views-compare.js';
import {
  actionPanel,
  cameraViews,
  frameLabel,
  renderEpisode,
  renderEpisodeLoading,
  sameTaskSwitcherBar,
  stepNotice,
} from './views-episode.js';
import { syncFrameScrubber } from './frame-scrubber.js';
import { actionFocus, actionLinkById, actionLinkForFrame, actionLinks } from './views-action-links.js';
import {
  episodePositionUrl,
  evidenceKind,
  framePosition,
  readEpisodeLocation,
  resolveStep,
  selectionForFrame,
} from './step-location.js';
import { openTraceFind } from './trace-find.js';
import {
  analyzeEpisodeTrajectory,
  renderFrameContextSidebar,
  syncSpatialPath,
  syncTelemetryStrip,
} from './trajectory-viz.js';
import { mountRequestsViewer } from './requests.js';

function breadcrumbLabel() {
  return (
    {
      runs: 'Experiments',
      benchmarks: 'Benchmarks',
      overview: 'Overview',
      episodes: 'Episodes',
      compare: 'Comparison',
      protocol: 'Protocol',
      episode: state.episodeId || 'Episode',
    }[state.route.name] || 'Overview'
  );
}

function navItem(routeName, label, iconName, count = '') {
  const active = state.route.name === routeName || (routeName === 'episodes' && state.route.name === 'episode');
  return `<a class="nav-item ${active ? 'active' : ''}" href="#/${escapeHtml(routeName)}">${icon(iconName)}<span>${escapeHtml(label)}</span>${count !== '' ? `<span class="nav-count">${escapeHtml(count)}</span>` : ''}</a>`;
}

function shell(content) {
  const study = state.study;
  const underTraceMount = location.pathname.startsWith('/trace');
  const runningCount = state.watchMode ? state.runsCatalog.filter((r) => r.is_running).length : 0;
  const watchPill = state.watchMode
    ? `<a class="watch-live-pill ${runningCount ? 'has-running' : ''}" href="#/runs" title="Auto-watching experiments">${runningCount ? `${runningCount} running · ` : ''}${state.runsCatalog.length} runs</a>`
    : '<span class="local-indicator">Read-only trace</span>';
  const editingRun = state.editingRunId ? state.runsCatalog.find((r) => r.id === state.editingRunId) : null;
  return `<div class="app-shell"><header class="topbar"><div class="topbar-brand"><button class="icon-button mobile-menu" data-action="toggle-mobile" aria-label="Open navigation">${icon('menu')}</button><a class="brand-mark" href="#/overview" aria-label="Trace viewer home"><svg class="brand-pi" viewBox="0 0 24 24" aria-hidden="true"><path d="M4.5 9.0C5.1 6.9 6.3 6.2 8.2 6.2H19.5M9.7 6.4C9.3 11.2 8.7 15.2 7.6 17.8M15.1 6.4L14.1 15.7C13.9 17.3 14.7 17.9 16.0 17.9C16.9 17.9 17.5 17.4 17.9 16.7"/></svg></a><a class="brand-name" href="#/overview">trace viewer</a><span class="brand-tag">${state.watchMode ? 'live' : 'local'}</span></div><div class="topbar-main">${underTraceMount ? '<a class="hub-back-link" href="/" title="Back to Dashboard Hub">← Hub</a>' : ''}<div class="breadcrumb"><a href="#/overview">${escapeHtml(study.name)}</a><span class="breadcrumb-separator">/</span><span class="breadcrumb-current">${escapeHtml(breadcrumbLabel())}</span></div><div class="topbar-actions">${state.route.name === 'episode' && state.episode ? `<button class="button small find-trace-trigger" data-action="find-trace" aria-label="Find in trace" title="Find in trace (Ctrl/⌘ K)">${icon('search')}<span>Find in trace</span></button>` : watchPill}<button class="icon-button" data-action="copy-path" title="Copy trace path">${icon('copy')}</button><button class="icon-button" data-action="reload" title="Refresh data">${icon('refresh')}</button></div></div></header>
    <aside class="sidebar" id="sidebar"><div class="sidebar-scroll"><section class="nav-section"><div class="nav-label">Run</div>${state.watchMode ? navItem('runs', 'Experiments', 'layers', state.runsCatalog.length) : ''}${state.watchMode ? navItem('benchmarks', 'Benchmarks', 'success', state.environments.length) : ''}${navItem('overview', 'Overview', 'overview')}${navItem('episodes', 'Episodes', 'episodes', study.totals.episodes)}${navItem('compare', 'Comparison', 'compare', state.watchMode && state.selectedRuns.length ? state.selectedRuns.length : '')}${navItem('protocol', 'Protocol', 'protocol')}</section><section class="nav-section"><div class="nav-label">Experiment arms</div>${study.aggregates.map((arm) => `<button class="nav-item ${state.filters.arm === arm.arm && state.route.name === 'episodes' ? 'active' : ''}" data-action="filter-arm" data-arm="${escapeHtml(arm.arm)}"><span class="arm-dot ${safeCssToken(arm.arm)}"></span><span style="font-size:10px">${escapeHtml(armLabel(arm.arm))}</span><span class="nav-count">${escapeHtml(arm.successes)}/${escapeHtml(arm.valid)}</span></button>`).join('')}</section><section class="nav-section"><div class="nav-label">Resources</div>${underTraceMount ? `<a class="nav-item" href="/">${icon('activity')}<span>Dashboard Hub</span></a>` : ''}<a class="nav-item" href="/api/artifacts/results.json?download=1${studyRunsQuery()}">${icon('download')}<span>Export results</span></a><a class="nav-item" href="/api/artifacts/episodes.csv?download=1${studyRunsQuery()}">${icon('database')}<span>Episode CSV</span></a></section></div><div class="sidebar-footer"><div class="dataset-chip">${icon('database')}<div class="dataset-chip-text"><div class="dataset-chip-title">${escapeHtml(study.label)}</div><div class="dataset-chip-sub">${escapeHtml(study.totals.episodes)} episodes · ${state.watchMode ? 'live watch' : 'local dataset'}</div></div></div></div></aside>
    <main class="main"><div class="content" id="content">${content}</div></main></div>${editingRun ? renderRunMetaDialog(editingRun) : ''}`;
}

function currentContent() {
  if (state.route.name === 'runs' && state.watchMode) return renderRunsView(state.runsCatalog, state.selectedRuns, state.runsFilters, state.runsMeta);
  if (state.route.name === 'benchmarks' && state.watchMode) return renderBenchmarksView(state.runsCatalog, state.environments, state.selectedRuns, state.benchState);
  if (state.route.name === 'episodes') return renderEpisodes(state.study, state.filters, state.episodeView);
  if (state.route.name === 'compare') {
    return state.watchMode ? renderTraceCompare(state.compareData, state.compareUi, null) : renderComparison(state.study);
  }
  if (state.route.name === 'protocol') return renderProtocol(state.study);
  if (state.route.name === 'episode') {
    if (!state.episode || state.episodeId !== state.route.id) return renderEpisodeLoading(state.route.id);
    let linkedActionId = state.linkedActionId;
    if (state.episodeTab === 'trajectory' && !actionLinkById(state.episode, linkedActionId)) {
      linkedActionId = actionLinkForFrame(state.episode, state.frame)?.id || null;
    }
    return renderEpisode(state.episode, state.episodeTab, state.frame, state.conversationRole, linkedActionId, state.stepLocation, {
      compareMode: state.compareMode,
      peekPrev: state.peekPrev,
      showLocatePins: state.showLocatePins,
      stepFilter: state.stepFilter,
      sidebarMode: state.sidebarMode,
      sameTaskPeers: buildSameTaskPeers(state.episode),
    });
  }
  return renderOverview(state.study, state.filters);
}

export function centerLinkedAction() {
  const active = document.querySelector('.linked-action-node.active');
  const track = document.getElementById('linked-action-track');
  if (!active || !track) return;
  const left = active.offsetLeft - track.offsetLeft;
  const target = left - (track.clientWidth - active.offsetWidth) / 2;
  if (left < track.scrollLeft || left + active.offsetWidth > track.scrollLeft + track.clientWidth) {
    track.scrollLeft = Math.max(0, target);
  }
}

export function syncLinkedTimeline() {
  const link = actionLinkById(state.episode, state.linkedActionId);
  document.querySelectorAll('[data-action-link]').forEach((node) => {
    const active = node.dataset.actionLink === link?.id;
    node.classList.toggle('active', active);
    node.setAttribute('aria-pressed', String(active));
  });
  const focus = document.getElementById('linked-action-focus');
  if (focus && state.episodeTab === 'trajectory') focus.innerHTML = actionFocus(state.episode, link, 'frames');
  centerLinkedAction();
}

export function updateTable() {
  if (!state.study) return;
  const body = document.getElementById('episode-table-body');
  const film = document.getElementById('episode-filmstrip-body');
  const count = document.getElementById('filter-count');
  const filtered = filterEpisodes(state.study.episodes, state.filters);
  if (count) count.textContent = `${filtered.length} / ${state.study.episodes.length} episodes`;
  if (body && body.closest('#episodes-card')?.querySelector('[data-filter]')) body.innerHTML = episodeRows(filtered);
  if (film) film.innerHTML = episodeFilmstrip(filtered);
}

export function patchSameTaskBarInPlace() {
  if (state.route.name !== 'episode' || !state.episode) return;
  const html = sameTaskSwitcherBar(state.episode, buildSameTaskPeers(state.episode));
  const existing = document.querySelector('.same-task-bar');
  if (!html) {
    if (existing) existing.remove();
    return;
  }
  const tpl = document.createElement('template');
  tpl.innerHTML = html.trim();
  const nextEl = tpl.content.firstElementChild;
  if (!nextEl) return;
  if (existing) existing.replaceWith(nextEl);
  else document.querySelector('.episode-header')?.insertAdjacentElement('afterend', nextEl);
}

export function render() {
  if (state.disposeRequestsViewer) {
    state.disposeRequestsViewer();
    state.disposeRequestsViewer = null;
  }
  reader.beforeRender();
  document.getElementById('app').innerHTML = shell(currentContent());
  document.title = `${state.route.name === 'episode' ? state.episodeId : breadcrumbLabel()} · Pi-RUA Trace Viewer`;
  updateTable();
  const target = state.pendingLinkedScroll;
  state.pendingLinkedScroll = null;
  if (state.route.name === 'episode' && state.episode && state.episodeTab === 'conversation') {
    reader.mount({
      episodeId: state.episodeId,
      role: state.conversationRole,
      total: state.episode.conversation?.messages?.length || 0,
      targetId: target,
    });
  } else if (state.route.name === 'episode' && state.episode && state.episodeTab === 'requests') {
    const host = document.getElementById('inline-requests-host');
    if (host) {
      mountRequestsViewer(host, state.episode.episode).then((dispose) => {
        if (host.isConnected) state.disposeRequestsViewer = dispose;
        else dispose?.();
      });
    }
  }
  requestAnimationFrame(() => {
    centerLinkedAction();
    if (target && !reader.root) {
      document.getElementById(target)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  });
}

export function stopPlayback() {
  state.playing = false;
  clearInterval(state.timer);
  state.timer = null;
  const button = document.getElementById('play-button');
  if (button) button.innerHTML = icon('play');
}

export function refreshCameraPanel() {
  if (!state.episode || state.episodeTab !== 'trajectory') return;
  const index = state.frame;
  const frame = Number.isInteger(index) ? state.episode.frames[index] : null;
  const analysis = analyzeEpisodeTrajectory(state.episode);
  const point = Number.isInteger(index) ? analysis.points[index] : null;
  const hasCompare = Boolean(frame && ((frame.external_image && point?.prevExternalPos !== null) || (!frame.external_image && frame.wrist_image && point?.prevWristPos !== null)));
  const hasPrev = Boolean(point && (point.prevExternalPos !== null || point.prevWristPos !== null));
  const effectiveCompare = hasCompare ? state.compareMode : 'single';
  const effectivePeek = hasPrev && state.peekPrev;
  const cameras = document.getElementById('camera-grid');
  if (cameras) {
    cameras.innerHTML = cameraViews(frame, index ?? 0, {
      episode: state.episode,
      compareMode: effectiveCompare,
      peekPrev: effectivePeek,
      showLocatePins: state.showLocatePins,
      analysis,
    });
  }
  document.querySelectorAll('[data-action="compare-mode"]').forEach((btn) => {
    const active = btn.dataset.mode === effectiveCompare;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
    if (btn.dataset.mode === 'prev') btn.disabled = !hasCompare;
  });
  const peekBtn = document.querySelector('[data-action="toggle-peek-prev"]');
  if (peekBtn) {
    peekBtn.classList.toggle('active', effectivePeek);
    peekBtn.setAttribute('aria-pressed', String(effectivePeek));
    peekBtn.disabled = !hasPrev;
  }
  const pinBtn = document.querySelector('[data-action="toggle-locate-pins"]');
  if (pinBtn) {
    pinBtn.classList.toggle('active', state.showLocatePins);
    pinBtn.setAttribute('aria-pressed', String(state.showLocatePins));
  }
}

export function setFrame(value, options = {}) {
  if (!state.episode?.frames.length || !Number.isFinite(Number(value))) return;
  const max = state.episode.frames.length - 1;
  const index = Math.max(0, Math.min(max, Math.trunc(Number(value))));
  if (index === state.frame && state.stepLocation?.requestedStep == null) {
    const edge = index === 0 ? 'start' : index === max ? 'end' : null;
    if (options.interaction) syncFrameScrubber(state.episode, index, { ...options, edge: options.edge ?? edge });
    return;
  }
  state.frame = index;
  state.peekPrev = false;
  state.stepLocation = selectionForFrame(state.episode, index);
  state.linkedActionId = state.stepLocation.linkId;
  syncPositionUrl();
  const frame = state.episode.frames[index];
  const analysis = analyzeEpisodeTrajectory(state.episode);
  const point = analysis.points[index] || null;
  refreshCameraPanel();
  const notice = document.getElementById('step-location');
  if (notice) notice.innerHTML = stepNotice(state.stepLocation);
  syncFrameScrubber(state.episode, index, options);
  syncTelemetryStrip(state.episode, index);
  syncSpatialPath(state.episode, index);
  const label = document.getElementById('frame-label');
  if (label) label.textContent = frameLabel(frame, index, state.episode.frames.length);
  const time = document.getElementById('playback-time');
  if (time) time.textContent = `${index} / ${max}`;
  const panel = document.getElementById('action-panel');
  if (panel) panel.innerHTML = actionPanel(frame, point, analysis);
  const contextBody = document.getElementById('frame-context-body');
  if (contextBody) contextBody.innerHTML = renderFrameContextSidebar(state.episode, index, analysis);
  document.querySelectorAll('[data-step-item]').forEach((node) => node.classList.toggle('active', Number(node.dataset.stepItem) === index));
  const active = document.querySelector(`[data-step-item="${index}"]`);
  const list = document.getElementById('step-list');
  if (active && list) {
    const top = active.offsetTop - list.offsetTop;
    if (top < list.scrollTop || top + active.offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTop = Math.max(0, top - list.clientHeight / 2);
    }
  }
  syncLinkedTimeline();
  if (index >= max && state.playing) stopPlayback();
}

export function togglePlayback() {
  if (state.playing) return stopPlayback();
  if (!state.episode || state.episode.frames.length < 2) return;
  if (state.frame === null || state.frame >= state.episode.frames.length - 1) setFrame(0);
  state.playing = true;
  const button = document.getElementById('play-button');
  if (button) button.innerHTML = icon('pause');
  state.timer = setInterval(() => setFrame(state.frame + 1), 650);
}

export function applyEpisodeLocation() {
  reader.beforeRender();
  const target = readEpisodeLocation(location);
  const savedReader = history.state?.uraReader;
  const restoreReader =
    target.tab === 'conversation' &&
    savedReader?.episodeId === state.episodeId &&
    target.message === savedReader.messageId &&
    reader.restoreSource(savedReader);
  const position = state.episode.frames.length ? Math.min(target.frame ?? 0, state.episode.frames.length - 1) : null;
  state.stepLocation =
    target.step === null ? selectionForFrame(state.episode, position) : resolveStep(state.episode, target.step, target.frame);
  state.stepLocation.invalidStep = target.invalidStep;
  state.frame = state.stepLocation.frameIndex;
  state.linkedActionId = state.stepLocation.linkId;
  state.episodeTab = target.tab;
  state.conversationRole = restoreReader ? savedReader.role : target.message ? 'all' : reader.savedRole(state.episodeId);
  state.pendingLinkedScroll = restoreReader ? null : target.message;
  state.frameSource = history.state?.uraFrameSource?.episodeId === state.episodeId ? history.state.uraFrameSource : null;
  if (target.message) {
    const index = Number(target.message.slice('conversation-message-'.length));
    const link = actionLinks(state.episode).find((item) => item.assistant_index === index || item.tool_index === index);
    if (link && target.step === null) {
      const linkedPosition = evidenceKind(link, state.episode) === 'request' ? null : framePosition(state.episode, link.frame);
      state.frame = linkedPosition;
      state.stepLocation = selectionForFrame(state.episode, linkedPosition);
      state.stepLocation.invalidStep = target.invalidStep;
      state.linkedActionId = link.id;
    }
  }
}

export function returnToReaderSource() {
  const source = state.frameSource;
  const ok =
    state.episodeTab === 'trajectory' &&
    source &&
    source.episodeId === state.episodeId &&
    source.frameIndex === state.frame &&
    source.evidenceLinkId === state.linkedActionId;
  if (!ok) return false;
  reader.beforeRender();
  if (!reader.restoreSource(source)) return false;
  stopPlayback();
  state.episodeTab = 'conversation';
  state.conversationRole = source.role;
  state.pendingLinkedScroll = null;
  state.frameSource = null;
  history.replaceState(
    { ...history.state, uraReader: source, uraFrameSource: null },
    '',
    episodePositionUrl(location.href, { episodeId: state.episodeId, tab: 'conversation', message: source.messageId }),
  );
  render();
  signalArrival(source.messageId);
  return true;
}

export function selectLinkedAction(id, { forceConversation = false } = {}) {
  const link = actionLinkById(state.episode, id);
  if (!link) return;
  stopPlayback();
  const position = evidenceKind(link, state.episode) === 'request' ? null : framePosition(state.episode, link.frame);
  state.frame = position;
  state.stepLocation = selectionForFrame(state.episode, position);
  state.linkedActionId = link.id;
  if (state.episodeTab === 'trajectory' && position !== null && !forceConversation) {
    state.linkedActionId = state.stepLocation.linkId;
    syncPositionUrl();
    render();
    return;
  }
  if (link.frame === null && state.episodeTab === 'trajectory') {
    toast('No frame was recorded for this tool call. Showing the linked message.');
  }
  state.episodeTab = 'conversation';
  state.conversationRole = 'all';
  state.pendingLinkedScroll = `conversation-message-${link.assistant_index}`;
  syncPositionUrl(state.pendingLinkedScroll);
  const targetId = state.pendingLinkedScroll;
  render();
  signalArrival(targetId);
}

export function findInTrace() {
  if (state.route.name !== 'episode' || !state.episode) return;
  stopPlayback();
  openTraceFind(state.episode, (item) => {
    const source = state.episodeTab === 'conversation' && reader.captureSource(reader.currentMessageId(state.episodeId));
    if (source) history.replaceState({ ...history.state, uraReader: source }, '', currentPositionUrl(source.messageId));
    history.pushState(null, '', episodePositionUrl(location.href, { ...item, episodeId: state.episodeId }));
    applyEpisodeLocation();
    render();
    if (!item.message) document.getElementById('frame-label')?.scrollIntoView({ block: 'center', behavior: 'instant' });
    signalArrival(item.message || 'frame-label');
    const target = document.getElementById(item.message || 'frame-slider');
    if (target) {
      if (item.message) target.tabIndex = -1;
      target.focus({ preventScroll: true });
    }
  });
}

export function downloadEpisode() {
  if (!state.episode) return;
  const blob = new Blob([JSON.stringify(state.episode, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `${state.episode.episode}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast('Episode exported as JSON');
}

export async function loadEpisode(id) {
  const token = ++state.loadToken;
  state.episodeId = id;
  state.episode = null;
  state.episodeTab = 'conversation';
  state.conversationRole = 'all';
  state.linkedActionId = null;
  state.pendingLinkedScroll = null;
  state.frame = 0;
  state.stepLocation = null;
  state.frameSource = null;
  state.peekPrev = false;
  state.videoLoop = { enabled: false, start: 0, end: 0, step: null, rate: 1 };
  stopPlayback();
  render();
  try {
    const episode = await fetchJson(`/api/episodes/${encodeURIComponent(id)}`);
    if (token !== state.loadToken || state.route.name !== 'episode' || state.route.id !== id) return;
    state.episode = episode;
    applyEpisodeLocation();
    render();
  } catch (error) {
    if (token !== state.loadToken) return;
    document.getElementById('content').innerHTML = `<div class="error-panel"><h2>Could not load this episode</h2><p>${escapeHtml(error.message)}</p><button class="button" data-action="go-episodes">Back to episodes</button></div>`;
  }
}

export async function fetchRunsCatalog() {
  const data = await fetchJson('/api/trace-runs');
  if (data?.watch_mode) {
    state.watchMode = true;
    state.runsCatalog = Array.isArray(data.runs) ? data.runs : [];
    state.environments = Array.isArray(data.environments) ? data.environments : [];
    state.runsMeta = { watch_roots: data.watch_roots || [], meta_file: data.meta_file || '' };
    ensureDefaultBenchEnv();
  }
  return data;
}

export async function ensureTraceCompareLoaded({ force = false, silent = false } = {}) {
  if (!state.watchMode) return;
  const runIds = state.selectedRuns.slice(0, 8);
  if (!runIds.length) {
    state.compareData = null;
    state.compareCacheKey = '';
    state.compareUi.loading = false;
    state.compareUi.error = null;
    if (!silent && state.route.name === 'compare') render();
    return;
  }
  const baselineId = state.compareBaseline && runIds.includes(state.compareBaseline) ? state.compareBaseline : runIds[0];
  state.compareBaseline = baselineId;
  const key = selectedRunsStampsKey(runIds, baselineId);
  if (!force && state.compareData && state.compareCacheKey === key) return;

  const token = ++state.compareLoadToken;
  if (!silent) {
    state.compareUi.loading = true;
    state.compareUi.error = null;
    if (state.route.name === 'compare') render();
  }
  try {
    const params = new URLSearchParams({ runs: runIds.join(',') });
    if (baselineId) params.set('baseline', baselineId);
    const data = await fetchJson(`/api/trace-compare?${params.toString()}`, { timeoutMs: 60000 });
    if (token !== state.compareLoadToken) return;
    state.compareData = data;
    state.compareCacheKey = key;
    state.compareBaseline = data?.baseline_id || baselineId;
    state.compareUi.loading = false;
    state.compareUi.error = null;
    syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
    if (state.route.name === 'compare') render();
    else if (state.route.name === 'episode') patchSameTaskBarInPlace();
  } catch (err) {
    if (token !== state.compareLoadToken) return;
    state.compareUi.loading = false;
    state.compareUi.error = err.message || 'Could not compute comparison';
    if (!silent && state.route.name === 'compare') render();
  }
}

export async function reloadWatchStudy(runIds, { navigateHash = null, silent = false } = {}) {
  const token = ++state.studyLoadToken;
  const qs = runIds.length ? `?runs=${encodeURIComponent(runIds.join(','))}` : '';
  const study = await fetchJson(`/api/study${qs}`, { timeoutMs: 45000 });
  if (token !== state.studyLoadToken) return;
  state.study = study;
  state.studyLoaded = true;
  if (study.watch_mode) {
    state.watchMode = true;
    state.selectedRuns = (study.selected_runs || []).map((r) => r.id);
    if (state.compareBaseline && !state.selectedRuns.includes(state.compareBaseline)) {
      state.compareBaseline = state.selectedRuns[0] || null;
    }
    syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
  }
  state.filters.arm = 'all';
  if (navigateHash) {
    if (location.hash === navigateHash) render();
    else location.hash = navigateHash;
  } else if (!silent) {
    render();
  }
}

export async function syncStudyWithSelectedRunsIfNeeded() {
  if (!state.watchMode) return;
  const currentIds = (state.study?.selected_runs || []).map((r) => r.id);
  const idsMatch = currentIds.length === state.selectedRuns.length && currentIds.every((id, i) => id === state.selectedRuns[i]);
  if (state.studyLoaded && (idsMatch || !state.selectedRuns.length)) return;
  try {
    await reloadWatchStudy(state.selectedRuns, { silent: false });
  } catch {
    /* ignore transient sync error */
  }
}

export async function patchRunMeta(runId, patch, toastMsg = 'Comment & settings saved') {
  const response = await fetch(`/api/trace-runs/${encodeURIComponent(runId)}/meta`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      message = (await response.json()).error || message;
    } catch {
      /* keep status */
    }
    throw new Error(message);
  }
  await fetchRunsCatalog();
  if (state.selectedRuns.includes(runId)) {
    if (state.route.name === 'compare') await ensureTraceCompareLoaded({ force: true });
    else if (state.route.name !== 'benchmarks' && state.route.name !== 'runs') {
      await reloadWatchStudy(state.selectedRuns, { silent: true });
    }
  }
  render();
  if (toastMsg) toast(toastMsg);
}

export async function pollWatchUpdates() {
  if (!state.watchMode || document.hidden || state.editingRunId) return;
  try {
    const prevSig = state.runsCatalog.map((r) => `${r.id}:${r.stamp}:${r.meta_updated_at || ''}`).join('|');
    await fetchRunsCatalog();
    const nextSig = state.runsCatalog.map((r) => `${r.id}:${r.stamp}:${r.meta_updated_at || ''}`).join('|');
    if (nextSig === prevSig) return;
    if (state.route.name === 'compare') await ensureTraceCompareLoaded({ force: true, silent: true });
    else if (state.route.name === 'overview' || state.route.name === 'episodes') {
      await reloadWatchStudy(state.selectedRuns, { silent: true });
    }
    const activeSearch = document.activeElement?.matches?.(
      '[data-runs-filter="search"], [data-bench-filter="search"], [data-compare-filter="diffSearch"]',
    );
    if (!activeSearch && state.route.name !== 'episode') render();
  } catch {
    /* ignore transient poll errors */
  }
}

export function route({ force = false } = {}) {
  const currentHref = location.pathname + location.search + location.hash;
  if (!force && state.lastRouteHref && state.lastRouteHref === currentHref) return;
  const finder = document.getElementById('trace-find');
  if (finder?.open) finder.close();
  stopPlayback();
  state.peekPrev = false;
  state.route = parseRoute();
  if (state.route.name !== 'episode') stripEpisodeQueryParams();
  state.lastRouteHref = location.pathname + location.search + location.hash;
  if (state.route.name === 'benchmarks') {
    if (state.route.env && state.benchState.envKey !== state.route.env) {
      state.benchState.envKey = state.route.env;
      state.benchState.benchFilter = 'all';
      state.benchState.model = 'all';
      state.benchState.protocol = 'all';
      if (state.benchState.baselineId) {
        const baseRun = state.runsCatalog.find((r) => r.id === state.benchState.baselineId);
        if (!baseRun || baseRun.env_key !== state.route.env) state.benchState.baselineId = null;
      }
    }
    ensureDefaultBenchEnv();
    state.loadToken += 1;
    render();
  } else if (state.route.name === 'compare') {
    state.loadToken += 1;
    render();
    if (state.watchMode) ensureTraceCompareLoaded();
  } else if (state.route.name === 'episode') {
    if (state.watchMode && state.selectedRuns.length >= 2) ensureTraceCompareLoaded({ silent: true });
    if (state.episodeId === state.route.id && state.episode) {
      applyEpisodeLocation();
      render();
    } else {
      loadEpisode(state.route.id);
    }
  } else {
    state.loadToken += 1;
    render();
    if (state.watchMode && ['overview', 'episodes', 'protocol'].includes(state.route.name)) {
      syncStudyWithSelectedRunsIfNeeded();
    }
  }
  document.getElementById('sidebar')?.classList.remove('mobile-open');
  window.scrollTo({ top: 0, behavior: 'instant' });
}
