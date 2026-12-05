import { fetchJson } from '../shared/api.js';
import { escapeHtml } from './lib.js';
import { initFrameScrubber, shouldIgnoreRangeInput } from './frame-scrubber.js';
import { analyzeEpisodeTrajectory } from './trajectory-viz.js';
import {
  ensureDefaultBenchEnv,
  parseRoute,
  readRequestedBaseline,
  readRequestedRuns,
  resolveCatalogRunId,
  state,
  syncRunsQueryUrl,
} from './store.js';
import {
  ensureTraceCompareLoaded,
  findInTrace,
  loadEpisode,
  pollWatchUpdates,
  refreshCameraPanel,
  render,
  route,
  setFrame,
  togglePlayback,
  updateTable,
} from './router.js';
import { actions } from './actions.js';

function handleSearchInput(target) {
  const configs = [
    ['runsFilter', 'search', (v) => { state.runsFilters.search = v; }, '[data-runs-filter="search"]'],
    ['benchFilter', 'search', (v) => { state.benchState.search = v; }, '[data-bench-filter="search"]'],
    ['compareFilter', 'diffSearch', (v) => { state.compareUi.diffSearch = v; }, '[data-compare-filter="diffSearch"]'],
  ];
  for (const [key, expected, setter, selector] of configs) {
    if (target?.dataset?.[key] === expected) {
      const start = target.selectionStart;
      const end = target.selectionEnd;
      setter(target.value);
      render();
      const input = document.querySelector(selector);
      if (input) {
        input.focus();
        if (typeof start === 'number' && typeof end === 'number') input.setSelectionRange(start, end);
      }
      return true;
    }
  }
  return false;
}

document.addEventListener('click', (event) => {
  const telemetry = event.target.closest('[data-telemetry-seek]');
  if (telemetry && state.episode?.frames?.length > 1) {
    const rect = telemetry.getBoundingClientRect();
    if (rect.width > 0) {
      const pad = (10 / 600) * rect.width;
      const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left - pad) / Math.max(1, rect.width - pad * 2)));
      setFrame(Math.round(ratio * (state.episode.frames.length - 1)), { interaction: 'pointer' });
      return;
    }
  }
  const benchPill = event.target.closest('button[data-bench-filter="benchmark"]');
  if (benchPill) {
    event.preventDefault();
    const nextBench = benchPill.dataset.benchmark || benchPill.dataset.value || 'all';
    state.benchState.benchFilter = nextBench;
    const filteredEnvs =
      nextBench === 'all' ? state.environments : state.environments.filter((e) => e.benchmark === nextBench);
    if (filteredEnvs.length && !filteredEnvs.some((e) => e.env_key === state.benchState.envKey)) {
      state.benchState.envKey = filteredEnvs[0].env_key;
      state.benchState.model = 'all';
      state.benchState.protocol = 'all';
      state.benchState.baselineId = null;
      const targetHash = `#/benchmarks?env=${encodeURIComponent(state.benchState.envKey)}`;
      if (location.hash !== targetHash) {
        history.replaceState(history.state, '', location.pathname + location.search + targetHash);
        state.lastRouteHref = location.pathname + location.search + location.hash;
      }
    }
    render();
    return;
  }
  const node = event.target.closest('[data-action]');
  if (!node) return;
  const handler = actions[node.dataset.action];
  if (handler) {
    event.preventDefault();
    handler(node);
  }
});

document.addEventListener('compositionend', (event) => {
  handleSearchInput(event.target);
});

document.addEventListener('input', (event) => {
  if (event.isComposing) return;
  if (handleSearchInput(event.target)) return;
  if (event.target.dataset.filter === 'search') {
    state.filters.search = event.target.value;
    updateTable();
  }
  if (event.target.id === 'frame-slider') {
    if (shouldIgnoreRangeInput(event.target)) return;
    const mode = event.target.closest('#frame-scrubber')?.dataset.inputMode || 'pointer';
    setFrame(event.target.value, { interaction: mode });
  }
});

initFrameScrubber({
  getEpisode: () => state.episode,
  getFrame: () => state.frame,
  setFrame,
  togglePlayback,
});

document.addEventListener('change', (event) => {
  const runsFilter = event.target.dataset?.runsFilter;
  if (['benchmark', 'taskset', 'model', 'status'].includes(runsFilter)) {
    state.runsFilters[runsFilter] = event.target.value;
    if (runsFilter === 'benchmark') {
      state.runsFilters.taskset = 'all';
      state.runsFilters.model = 'all';
    }
    render();
    return;
  }
  if (runsFilter === 'showArchived') {
    state.runsFilters.showArchived = Boolean(event.target.checked);
    render();
    return;
  }
  const benchFilter = event.target.dataset?.benchFilter;
  if (['model', 'protocol', 'sort'].includes(benchFilter)) {
    state.benchState[benchFilter] = event.target.value;
    render();
    return;
  }
  if (benchFilter === 'hideZeroValid' || benchFilter === 'completeOnly') {
    state.benchState[benchFilter] = Boolean(event.target.checked);
    render();
    return;
  }
  if (event.target.dataset?.compareFilter === 'suite') {
    state.compareUi.suiteFilter = event.target.value;
    render();
    return;
  }
  const filter = event.target.dataset.filter;
  if (['arm', 'outcome'].includes(filter)) {
    state.filters[filter] = event.target.value;
    render();
  }
});

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && state.editingRunId) {
    event.preventDefault();
    state.editingRunId = null;
    render();
    return;
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k' && state.route.name === 'episode' && state.episode && !event.isComposing) {
    event.preventDefault();
    findInTrace();
    return;
  }
  if (document.getElementById('trace-find')?.open) return;
  if (event.key === 'Enter' && event.target.matches('tr[data-action="open-episode"]')) {
    event.target.click();
    return;
  }
  if (['INPUT', 'SELECT', 'TEXTAREA', 'VIDEO'].includes(event.target.tagName)) return;
  if (state.route.name !== 'episode' || state.episodeTab !== 'trajectory' || !state.episode) return;
  if (event.key === 'ArrowRight') {
    event.preventDefault();
    setFrame(Number.isInteger(state.frame) ? state.frame + 1 : 0, { interaction: 'keyboard', announce: true });
  }
  if (event.key === 'ArrowLeft') {
    event.preventDefault();
    setFrame(Number.isInteger(state.frame) ? state.frame - 1 : 0, { interaction: 'keyboard', announce: true });
  }
  if (event.key === ' ') {
    event.preventDefault();
    togglePlayback();
  }
  if ((event.key === 'b' || event.key === 'B') && !event.repeat && !event.ctrlKey && !event.metaKey && !event.altKey) {
    const analysis = analyzeEpisodeTrajectory(state.episode);
    const point = Number.isInteger(state.frame) ? analysis.points[state.frame] : null;
    const hasPrev = Boolean(point && (point.prevExternalPos !== null || point.prevWristPos !== null));
    if (hasPrev && !state.peekPrev) {
      state.peekPrev = true;
      refreshCameraPanel();
    }
  }
});

document.addEventListener('keyup', (event) => {
  if ((event.key === 'b' || event.key === 'B') && state.peekPrev && state.episodeTab === 'trajectory') {
    state.peekPrev = false;
    refreshCameraPanel();
  }
});

document.addEventListener('pointermove', (event) => {
  const img = event.target?.closest?.('.camera-image');
  if (!img || img.hidden || !img.naturalWidth || !img.naturalHeight) return;
  const panel = img.closest('.camera-panel');
  const readout = panel?.querySelector('.camera-pixel-readout');
  if (!readout) return;
  const rect = img.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const scale = Math.min(rect.width / img.naturalWidth, rect.height / img.naturalHeight);
  const dispW = img.naturalWidth * scale;
  const dispH = img.naturalHeight * scale;
  const offX = rect.left + (rect.width - dispW) / 2;
  const offY = rect.top + (rect.height - dispH) / 2;
  const col = Math.floor((event.clientX - offX) / scale);
  const row = Math.floor((event.clientY - offY) / scale);
  if (col >= 0 && col < img.naturalWidth && row >= 0 && row < img.naturalHeight) {
    readout.textContent = `row ${row}, col ${col} (${img.naturalWidth}×${img.naturalHeight})`;
    readout.hidden = false;
  } else {
    readout.hidden = true;
  }
});

document.addEventListener(
  'pointerleave',
  (event) => {
    const panel = event.target?.closest?.('.camera-panel');
    const readout = panel?.querySelector('.camera-pixel-readout');
    if (readout) readout.hidden = true;
  },
  true,
);

document.addEventListener(
  'timeupdate',
  (event) => {
    const video = event.target;
    if (video?.id !== 'rollout-video' || !state.videoLoop.enabled) return;
    if (state.videoLoop.end > state.videoLoop.start && video.currentTime >= state.videoLoop.end) {
      video.currentTime = state.videoLoop.start;
    }
  },
  true,
);

window.addEventListener('hashchange', () => route());
window.addEventListener('popstate', () => route());

for (const eventName of ['load', 'error']) {
  document.addEventListener(
    eventName,
    (event) => {
      const image = event.target;
      if (!image.isConnected || !image.dataset?.cameraImage) return;
      const placeholder = document.getElementById(`${image.dataset.cameraImage}-placeholder`);
      if (eventName === 'load') {
        image.hidden = false;
        if (placeholder) placeholder.hidden = true;
      } else {
        image.hidden = true;
        if (placeholder) {
          placeholder.hidden = false;
          placeholder.textContent = `${image.alt}: image failed to load`;
        }
      }
    },
    true,
  );
}

async function init() {
  try {
    const initialRoute = parseRoute(true);
    const requested = readRequestedRuns();
    const requestedBaseline = readRequestedBaseline();
    const catalog = await fetchJson('/api/trace-runs').catch(() => null);
    const catalogRuns = Array.isArray(catalog?.runs) ? catalog.runs : [];
    const normalizedRequested = [];
    for (const token of requested) {
      const resolved = resolveCatalogRunId(token, catalogRuns) || token;
      if (!normalizedRequested.includes(resolved)) normalizedRequested.push(resolved);
    }
    const normalizedBaseline = resolveCatalogRunId(requestedBaseline, catalogRuns) || requestedBaseline;

    let study;
    if (catalog?.watch_mode && ['benchmarks', 'compare', 'runs'].includes(initialRoute.name)) {
      const selRuns = normalizedRequested.map((id) => catalogRuns.find((r) => r.id === id)).filter(Boolean);
      study = {
        format: 'work_dir',
        watch_mode: true,
        watch_roots: catalog.watch_roots || [],
        available_runs_count: catalogRuns.length,
        running_runs_count: catalogRuns.filter((r) => r.is_running).length,
        selected_runs: selRuns,
        name: selRuns.length === 1 ? selRuns[0].name : selRuns.length ? `${selRuns.length} runs compared` : 'Experiments',
        label: selRuns.length ? selRuns.map((r) => r.name).join(' vs ') : `${catalogRuns.length} discovered runs`,
        root: (catalog.watch_roots || []).join(' | '),
        generated_at: new Date().toISOString(),
        complete: true,
        task: '',
        protocol: {},
        aggregates: [],
        totals: { episodes: 0, completed: 0, successes: 0, runtime_errors: 0, actions: 0, simulation_steps: 0, verified: 0 },
        episodes: [],
        validation: { checks: {} },
        limitations: [],
      };
      state.studyLoaded = false;
    } else {
      const qs = normalizedRequested.length ? `?runs=${encodeURIComponent(normalizedRequested.join(','))}` : '';
      study = await fetchJson(`/api/study${qs}`, { timeoutMs: 45000 });
      state.studyLoaded = true;
    }
    state.study = study;
    if (catalog?.watch_mode || study.watch_mode) {
      state.watchMode = true;
      state.runsCatalog = catalogRuns.length ? catalogRuns : study.selected_runs || [];
      state.environments = Array.isArray(catalog?.environments) ? catalog.environments : [];
      state.runsMeta = { watch_roots: catalog?.watch_roots || study.watch_roots || [], meta_file: catalog?.meta_file || '' };
      state.selectedRuns = (study.selected_runs || []).map((r) => r.id);
      if (normalizedBaseline && state.selectedRuns.includes(normalizedBaseline)) {
        state.compareBaseline = normalizedBaseline;
      } else if (state.selectedRuns.length) {
        state.compareBaseline = state.selectedRuns[0];
      }
      if (state.selectedRuns.length) syncRunsQueryUrl(state.selectedRuns, state.compareBaseline);
      if (initialRoute.name === 'benchmarks' && initialRoute.env) {
        state.benchState.envKey = initialRoute.env;
      }
      ensureDefaultBenchEnv();
      if (!state.pollTimer) state.pollTimer = setInterval(pollWatchUpdates, 15000);
    }
    state.route = parseRoute();
    state.lastRouteHref = location.pathname + location.search + location.hash;
    if (state.route.name === 'episode') {
      if (state.watchMode && state.selectedRuns.length >= 2) ensureTraceCompareLoaded({ silent: true });
      loadEpisode(state.route.id);
    } else if (state.route.name === 'compare' && state.watchMode) {
      render();
      ensureTraceCompareLoaded();
    } else {
      render();
    }
  } catch (error) {
    const detail = `${error.message}\nCheck that TRACE_ROOT points to a run containing results.json or reports/screen.json, then check the server log.`;
    if (window.__viewerBootError) {
      window.__viewerBootError('Could not read the local trace', detail, './exp viewer --port 8765');
    } else {
      const appEl = document.getElementById('app');
      appEl.innerHTML = `<div class="error-panel"><h2>Could not read the local trace</h2><p>${escapeHtml(detail)}</p><button type="button" class="button" data-action="boot-retry">Retry</button></div>`;
      appEl.querySelector('[data-action="boot-retry"]')?.addEventListener('click', () => location.reload());
    }
  }
}

init();
