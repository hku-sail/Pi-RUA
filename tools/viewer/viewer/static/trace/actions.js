import { copyText } from '../shared/api.js';
import { toast } from './lib.js';
import { filterAndSortBenchRuns } from './views-benchmarks.js';
import { actionLinkById, actionLinkForFrame, actionLinks } from './views-action-links.js';
import { episodePositionUrl, evidenceKind, framePosition, selectionForFrame } from './step-location.js';
import { currentPositionUrl, reader, signalArrival, state, syncPositionUrl, syncRunsQueryUrl } from './store.js';
import {
  downloadEpisode,
  ensureTraceCompareLoaded,
  fetchRunsCatalog,
  findInTrace,
  patchRunMeta,
  refreshCameraPanel,
  reloadWatchStudy,
  render,
  returnToReaderSource,
  route,
  selectLinkedAction,
  setFrame,
  stopPlayback,
  togglePlayback,
} from './router.js';

export const actions = {
  'find-trace': findInTrace,
  'toggle-mobile': () => document.getElementById('sidebar')?.classList.toggle('mobile-open'),
  'copy-path': () => copyText(state.study.root, 'Trace path copied'),
  'copy-episode-link': () =>
    copyText(currentPositionUrl(), state.episodeTab === 'conversation' ? 'Message link copied' : 'Frame link copied'),
  reload: async () => {
    if (!state.watchMode) {
      location.reload();
      return;
    }
    try {
      await fetchRunsCatalog();
      if (state.route.name === 'compare') await ensureTraceCompareLoaded({ force: true });
      else if (state.route.name === 'benchmarks' || state.route.name === 'runs') render();
      else await reloadWatchStudy(state.selectedRuns);
      toast('Experiments & traces refreshed');
    } catch (err) {
      toast(err.message || 'Refresh failed');
    }
  },
  'refresh-runs': async () => {
    try {
      await fetchRunsCatalog();
      if (state.route.name === 'compare') await ensureTraceCompareLoaded({ force: true });
      render();
      toast(`Synced ${state.runsCatalog.length} runs`);
    } catch (err) {
      toast(err.message || 'Refresh failed');
    }
  },
  'toggle-run-select': (node) => {
    const id = node.dataset.runId;
    if (!id) return;
    if (state.selectedRuns.includes(id)) {
      state.selectedRuns = state.selectedRuns.filter((x) => x !== id);
      if (state.compareBaseline === id) state.compareBaseline = state.selectedRuns[0] || null;
    } else {
      if (state.selectedRuns.length >= 8) {
        toast('Up to 8 runs can be compared at once');
        return;
      }
      state.selectedRuns = [...state.selectedRuns, id];
    }
    syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
    render();
  },
  'clear-selected-runs': () => {
    state.compareLoadToken += 1;
    state.selectedRuns = [];
    state.compareBaseline = null;
    state.compareData = null;
    state.compareCacheKey = '';
    state.compareUi.loading = false;
    state.compareUi.error = null;
    syncRunsQueryUrl([], null);
    render();
  },
  'apply-selected-runs': async (node) => {
    if (!state.selectedRuns.length) return;
    const target = node.dataset.target || 'compare';
    if (target === 'compare' && state.watchMode) {
      if (!state.compareBaseline || !state.selectedRuns.includes(state.compareBaseline)) {
        state.compareBaseline = state.selectedRuns[0];
      }
      syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
      state.compareUi.suiteFilter = 'all';
      if (location.hash === '#/compare') {
        render();
        await ensureTraceCompareLoaded({ force: true });
      } else {
        location.hash = '#/compare';
      }
      return;
    }
    try {
      await reloadWatchStudy(state.selectedRuns, { navigateHash: `#/${target}` });
    } catch (err) {
      toast(err.message || 'Could not load selected runs');
    }
  },
  'select-bench-env': (node) => {
    const envKey = node.dataset.envKey || '';
    if (!envKey) return;
    state.benchState.envKey = envKey;
    state.benchState.model = 'all';
    state.benchState.protocol = 'all';
    if (state.benchState.baselineId) {
      const baseRun = state.runsCatalog.find((r) => r.id === state.benchState.baselineId);
      if (!baseRun || baseRun.env_key !== envKey) state.benchState.baselineId = null;
    }
    const targetHash = `#/benchmarks?env=${encodeURIComponent(envKey)}`;
    if (location.hash !== targetHash) {
      history.replaceState(history.state, '', location.pathname + location.search + targetHash);
      state.lastRouteHref = location.pathname + location.search + location.hash;
    }
    render();
  },
  'set-bench-baseline': (node) => {
    const id = node.dataset.runId || '';
    if (!id) return;
    state.benchState.baselineId = state.benchState.baselineId === id ? null : id;
    render();
  },
  'clear-bench-baseline': () => {
    state.benchState.baselineId = null;
    render();
  },
  'select-top-bench-runs': (node) => {
    const envKey = node.dataset.envKey || state.benchState.envKey;
    const allInEnv = state.runsCatalog.filter((r) => r.env_key === envKey || r.taskset === envKey);
    const activeInEnv = allInEnv.filter((r) => !r.archived_ui);
    const envRuns = activeInEnv.length ? activeInEnv : allInEnv;
    const visible = filterAndSortBenchRuns(envRuns, state.benchState);
    const picked = [];
    if (state.benchState.baselineId && envRuns.some((r) => r.id === state.benchState.baselineId)) {
      picked.push(state.benchState.baselineId);
    }
    for (const r of visible) {
      if (picked.length >= 4) break;
      if (!picked.includes(r.id)) picked.push(r.id);
    }
    if (!picked.length) return;
    state.selectedRuns = picked;
    state.compareBaseline =
      state.benchState.baselineId && picked.includes(state.benchState.baselineId) ? state.benchState.baselineId : picked[0];
    syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
    render();
    toast(`Selected ${picked.length} runs from ${envKey}`);
  },
  'compare-from-benchmarks': async (node) => {
    const baseId = (node.dataset.baselineId || state.benchState.baselineId || '').trim() || null;
    let chosen = [...state.selectedRuns];
    if (baseId && !chosen.includes(baseId)) {
      chosen = chosen.length >= 8 ? [baseId, ...chosen.slice(0, 7)] : [baseId, ...chosen];
    }
    if (!chosen.length) return;
    state.selectedRuns = chosen;
    state.compareBaseline = baseId && chosen.includes(baseId) ? baseId : chosen[0];
    state.compareUi.suiteFilter = 'all';
    syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
    if (location.hash === '#/compare') {
      render();
      await ensureTraceCompareLoaded({ force: true });
    } else {
      location.hash = '#/compare';
    }
  },
  'set-compare-baseline': async (node) => {
    const id = node.dataset.runId;
    if (!id || !state.selectedRuns.includes(id)) return;
    state.compareBaseline = id;
    syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
    await ensureTraceCompareLoaded({ force: true });
  },
  'copy-compare-cli': () => {
    const runs =
      state.compareData?.runs || state.selectedRuns.map((id) => state.runsCatalog.find((r) => r.id === id) || { name: id });
    const names = runs.map((r) => r.name || r.id).filter(Boolean);
    if (!names.length) return;
    const quoted = names.map((n) => (/^[A-Za-z0-9_./:-]+$/.test(n) ? n : `'${n.replace(/'/g, "'\\''")}'`));
    copyText(`./exp compare ${quoted.join(' ')}`, 'Copied ./exp compare command');
  },
  'export-compare-json': () => {
    if (!state.compareData) {
      toast('Comparison data not loaded yet');
      return;
    }
    const blob = new Blob([JSON.stringify(state.compareData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const envSlug = (state.compareData.env_keys?.[0] || 'compare').replace(/[^A-Za-z0-9_.-]+/g, '_');
    a.href = url;
    a.download = `trace-compare_${envSlug}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast('Downloaded comparison JSON');
  },
  'compare-task-filter': (node) => {
    const next = node.dataset.filter || 'all';
    state.compareUi.taskFilter = ['all', 'disagreements', 'improved', 'regressed'].includes(next) ? next : 'all';
    render();
  },
  'compare-diff-mode': (node) => {
    state.compareUi.diffMode = node.dataset.mode === 'all' ? 'all' : 'changed';
    render();
  },
  'go-benchmarks': (node) => {
    const envKey = (node.dataset.envKey || '').trim();
    if (envKey) {
      state.benchState.envKey = envKey;
      location.hash = `#/benchmarks?env=${encodeURIComponent(envKey)}`;
    } else {
      location.hash = '#/benchmarks';
    }
  },
  'open-compare-episode': (node) => {
    const epId = node.dataset.id;
    if (!epId) return;
    history.pushState(null, '', episodePositionUrl(location.href, { episodeId: epId }));
    route();
  },
  'switch-same-task-episode': (node) => {
    const epId = node.dataset.id;
    if (!epId || epId === state.episodeId) return;
    history.pushState(null, '', episodePositionUrl(location.href, { episodeId: epId, tab: state.episodeTab || 'conversation' }));
    route();
  },
  'inspect-single-run': async (node) => {
    const id = node.dataset.runId;
    if (!id) return;
    try {
      await reloadWatchStudy([id], { navigateHash: '#/episodes' });
    } catch (err) {
      toast(err.message || 'Could not open run');
    }
  },
  'remove-selected-run': async (node) => {
    const id = node.dataset.runId;
    const next = state.selectedRuns.filter((x) => x !== id);
    if (!next.length) return;
    state.selectedRuns = next;
    if (state.compareBaseline === id || !next.includes(state.compareBaseline)) {
      state.compareBaseline = next[0] || null;
    }
    syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
    if (state.route.name === 'compare' && state.watchMode) {
      await ensureTraceCompareLoaded({ force: true });
      return;
    }
    try {
      await reloadWatchStudy(next);
    } catch (err) {
      toast(err.message || 'Could not update runs');
    }
  },
  'edit-run-meta': (node) => {
    state.editingRunId = node.dataset.runId || null;
    render();
    requestAnimationFrame(() => document.getElementById('run-meta-note')?.focus());
  },
  'close-run-meta': () => {
    state.editingRunId = null;
    render();
  },
  'insert-settings-note': () => {
    const summary = document.getElementById('run-meta-settings-summary')?.textContent?.trim();
    const area = document.getElementById('run-meta-note');
    if (!summary || summary === '—' || !area) return;
    const prefix = `Settings: ${summary}`;
    area.value = area.value.trim() ? `${prefix}\n${area.value}` : `${prefix}\n`;
    area.focus();
  },
  'save-run-meta': async (node) => {
    const id = node.dataset.runId || state.editingRunId;
    if (!id) return;
    const tag = document.getElementById('run-meta-tag')?.value ?? '';
    const note = document.getElementById('run-meta-note')?.value ?? '';
    const pinned = Boolean(document.getElementById('run-meta-pinned')?.checked);
    const archived_ui = Boolean(document.getElementById('run-meta-archived')?.checked);
    try {
      state.editingRunId = null;
      await patchRunMeta(id, { tag, note, pinned, archived_ui }, 'Comment & settings saved');
    } catch (err) {
      toast(err.message || 'Failed to save comment');
    }
  },
  'toggle-run-pin': async (node) => {
    const id = node.dataset.runId;
    const run = state.runsCatalog.find((r) => r.id === id);
    if (!run) return;
    try {
      await patchRunMeta(id, { pinned: !run.pinned }, run.pinned ? 'Unpinned run' : 'Pinned run');
    } catch (err) {
      toast(err.message || 'Failed to update pin');
    }
  },
  'go-episodes': () => {
    location.hash = '#/episodes';
  },
  'open-episode': (node) => {
    history.pushState(null, '', episodePositionUrl(location.href, { episodeId: node.dataset.id }));
    route();
  },
  'open-episode-frame': (node) => {
    const frameIdx = Number(node.dataset.frame);
    const url = episodePositionUrl(location.href, {
      episodeId: node.dataset.id,
      tab: 'trajectory',
      frame: Number.isInteger(frameIdx) && frameIdx >= 0 ? frameIdx : 0,
    });
    history.pushState(null, '', url);
    route();
  },
  'filter-quality': (node) => {
    const next = node.dataset.quality || 'all';
    state.filters.quality = state.filters.quality === next && next !== 'all' ? 'all' : next;
    render();
  },
  'episode-view': (node) => {
    state.episodeView = node.dataset.view === 'filmstrip' ? 'filmstrip' : 'table';
    render();
  },
  'compare-mode': (node) => {
    state.compareMode = node.dataset.mode === 'prev' ? 'prev' : 'single';
    state.peekPrev = false;
    refreshCameraPanel();
  },
  'toggle-peek-prev': () => {
    state.peekPrev = !state.peekPrev;
    refreshCameraPanel();
  },
  'toggle-locate-pins': () => {
    state.showLocatePins = !state.showLocatePins;
    refreshCameraPanel();
  },
  'sidebar-mode': (node) => {
    state.sidebarMode = node.dataset.mode === 'context' ? 'context' : 'steps';
    render();
  },
  'step-filter': (node) => {
    state.stepFilter = node.dataset.filter === 'physical' ? 'physical' : 'all';
    render();
  },
  'video-seek-step': (node) => {
    const video = document.getElementById('rollout-video');
    if (!video) return;
    const ratio = Number(node.dataset.ratio);
    const step = node.dataset.step;
    if (!Number.isFinite(ratio)) return;
    const applySeek = () => {
      if (!Number.isFinite(video.duration) || video.duration <= 0) return;
      const target = Math.max(0, Math.min(video.duration, ratio * video.duration));
      video.currentTime = target;
      state.videoLoop.start = Math.max(0, target - 2);
      state.videoLoop.end = Math.min(video.duration, target + 2);
      state.videoLoop.step = step;
      document.querySelectorAll('[data-action="video-seek-step"]').forEach((el) => {
        el.classList.toggle('active', el.dataset.step === step && el.dataset.frame === node.dataset.frame);
      });
      const status = document.getElementById('video-sync-status');
      if (status) {
        status.textContent = `Step ${step} · ${target.toFixed(1)}s / ${video.duration.toFixed(1)}s${state.videoLoop.enabled ? ` · looping ${state.videoLoop.start.toFixed(1)}s–${state.videoLoop.end.toFixed(1)}s` : ''}`;
      }
    };
    if (Number.isFinite(video.duration) && video.duration > 0) applySeek();
    else video.addEventListener('loadedmetadata', applySeek, { once: true });
  },
  'video-rate': (node) => {
    const video = document.getElementById('rollout-video');
    const rate = Number(node.dataset.rate) || 1;
    state.videoLoop.rate = rate;
    if (video) video.playbackRate = rate;
    document.querySelectorAll('[data-action="video-rate"]').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.dataset.rate) === rate);
    });
  },
  'video-toggle-loop': (node) => {
    state.videoLoop.enabled = !state.videoLoop.enabled;
    node.classList.toggle('active', state.videoLoop.enabled);
    node.setAttribute('aria-pressed', String(state.videoLoop.enabled));
    const video = document.getElementById('rollout-video');
    if (state.videoLoop.enabled && video && Number.isFinite(video.duration) && video.duration > 0 && state.videoLoop.step === null) {
      const t = video.currentTime || 0;
      state.videoLoop.start = Math.max(0, t - 2);
      state.videoLoop.end = Math.min(video.duration, t + 2);
    }
    const status = document.getElementById('video-sync-status');
    if (status && video && Number.isFinite(video.duration)) {
      status.textContent = state.videoLoop.enabled
        ? `Looping ${state.videoLoop.start.toFixed(1)}s–${state.videoLoop.end.toFixed(1)}s`
        : `Loop off · ${video.currentTime.toFixed(1)}s / ${video.duration.toFixed(1)}s`;
    }
  },
  'filter-arm': (node) => {
    state.filters.arm = node.dataset.arm;
    state.filters.outcome = 'all';
    if (state.route.name === 'episodes') render();
    else location.hash = '#/episodes';
  },
  'episode-tab': (node) => {
    stopPlayback();
    if (node.dataset.tab === 'conversation' && returnToReaderSource()) return;
    state.episodeTab = node.dataset.tab;
    const link = actionLinkById(state.episode, state.linkedActionId);
    if (state.episodeTab === 'trajectory') {
      const position = evidenceKind(link, state.episode) === 'request' ? null : framePosition(state.episode, link?.frame);
      if (position !== null && position !== state.frame) {
        state.frame = position;
        state.stepLocation = selectionForFrame(state.episode, position);
      }
      state.linkedActionId = actionLinkForFrame(state.episode, state.frame)?.id || null;
    }
    if (state.episodeTab === 'conversation') {
      state.conversationRole = reader.savedRole(state.episodeId);
      if (!reader.currentMessageId(state.episodeId) && link) {
        state.conversationRole = 'all';
        state.pendingLinkedScroll = `conversation-message-${link.assistant_index}`;
      }
    }
    syncPositionUrl(state.pendingLinkedScroll);
    render();
  },
  'conversation-filter': (node) => {
    state.conversationRole = node.dataset.role;
    render();
  },
  'conversation-jump': (node) => {
    syncPositionUrl(node.dataset.target);
    reader.jump(node.dataset.target, { focus: true });
  },
  'conversation-frame': (node) => {
    stopPlayback();
    const position = framePosition(state.episode, node.dataset.frame);
    const owner = node.closest('.conversation-message');
    const source = position !== null && owner ? reader.captureSource(owner.id) : null;
    if (source) {
      history.replaceState(
        { ...history.state, uraReader: source },
        '',
        episodePositionUrl(location.href, { episodeId: state.episodeId, tab: 'conversation', message: source.messageId }),
      );
    }
    state.frame = position;
    state.stepLocation = selectionForFrame(state.episode, state.frame);
    state.linkedActionId = state.stepLocation.linkId;
    state.episodeTab = 'trajectory';
    state.frameSource = source ? { ...source, frameIndex: position, evidenceLinkId: state.linkedActionId } : null;
    if (source) history.pushState({ uraFrameSource: state.frameSource }, '', currentPositionUrl());
    else syncPositionUrl();
    render();
    signalArrival('frame-label');
    window.scrollTo({ top: 0, behavior: 'instant' });
  },
  'select-linked-action': (node) => selectLinkedAction(node.dataset.linkId),
  'linked-clear': () => {
    state.linkedActionId = null;
    render();
  },
  'linked-navigate': (node) => {
    const links = actionLinks(state.episode);
    if (!links.length) return;
    const current =
      actionLinkById(state.episode, state.linkedActionId) ||
      (state.episodeTab === 'trajectory' ? actionLinkForFrame(state.episode, state.frame) : null);
    const direction = Number(node.dataset.direction || 1);
    const currentIndex = current ? links.findIndex((link) => link.id === current.id) : direction > 0 ? -1 : 0;
    const nextIndex = Math.max(0, Math.min(links.length - 1, currentIndex + direction));
    selectLinkedAction(links[nextIndex].id);
  },
  'linked-scroll-message': (node) => {
    stopPlayback();
    if (state.episodeTab !== 'conversation' || !reader.jump(node.dataset.target, { focus: true })) {
      state.episodeTab = 'conversation';
      state.conversationRole = 'all';
      state.pendingLinkedScroll = node.dataset.target;
      syncPositionUrl(node.dataset.target);
      render();
    } else {
      syncPositionUrl(node.dataset.target);
    }
  },
  'linked-open-frame': () => {
    const link = actionLinkById(state.episode, state.linkedActionId);
    const position = evidenceKind(link, state.episode) === 'request' ? null : framePosition(state.episode, link?.frame);
    if (position === null) return;
    stopPlayback();
    state.frame = position;
    state.stepLocation = selectionForFrame(state.episode, position);
    state.linkedActionId = state.stepLocation.linkId;
    state.episodeTab = 'trajectory';
    syncPositionUrl();
    render();
    signalArrival('frame-label');
    window.scrollTo({ top: 0, behavior: 'instant' });
  },
  'linked-show-conversation': () => {
    if (returnToReaderSource()) return;
    const link = actionLinkById(state.episode, state.linkedActionId);
    if (!link) return;
    selectLinkedAction(link.id, { forceConversation: true });
  },
  'expand-messages': () => reader.setExpanded(true),
  'collapse-messages': () => reader.setExpanded(false),
  'reader-mode': (node) => reader.setMode(node.dataset.mode),
  'toggle-reader-index': (node) => reader.toggleIndex(node),
  'reader-index-toggle': (node) => reader.toggleIndex(node),
  'reader-index-close': () => reader.setIndexOpen(false),
  'copy-message-link': (node) => {
    const url = episodePositionUrl(location.href, {
      episodeId: state.episodeId,
      tab: 'conversation',
      message: node.dataset.target,
    });
    copyText(url, 'Message link copied');
  },
  'select-frame': (node) => setFrame(node.dataset.frame),
  'first-frame': () => setFrame(0),
  'last-frame': () => setFrame(state.episode.frames.length - 1),
  'previous-frame': () => setFrame(Number.isInteger(state.frame) ? state.frame - 1 : 0),
  'next-frame': () => setFrame(Number.isInteger(state.frame) ? state.frame + 1 : 0),
  'toggle-play': togglePlayback,
  'toggle-event': (node) => node.closest('.event-item')?.classList.toggle('open'),
  'download-episode': downloadEpisode,
};
