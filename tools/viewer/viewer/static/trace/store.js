import { ReaderController } from './reader-controller.js';
import { episodePositionUrl, physicalStep } from './step-location.js';

export const WATCH_STORAGE_KEY = 'rua_trace_selected_runs';
export const reader = new ReaderController();

export const state = {
  study: null,
  route: { name: 'overview' },
  filters: { arm: 'all', outcome: 'all', quality: 'all', search: '' },
  episodeView: 'table',
  episode: null,
  episodeId: null,
  episodeTab: 'conversation',
  conversationRole: 'all',
  linkedActionId: null,
  pendingLinkedScroll: null,
  frame: 0,
  stepLocation: null,
  frameSource: null,
  compareMode: 'single',
  peekPrev: false,
  showLocatePins: true,
  stepFilter: 'all',
  sidebarMode: 'steps',
  videoLoop: { enabled: false, start: 0, end: 0, step: null, rate: 1 },
  playing: false,
  timer: null,
  loadToken: 0,
  studyLoadToken: 0,
  compareLoadToken: 0,
  studyLoaded: false,
  lastRouteHref: '',
  watchMode: false,
  runsCatalog: [],
  environments: [],
  runsMeta: {},
  selectedRuns: [],
  compareBaseline: null,
  compareData: null,
  compareCacheKey: '',
  compareUi: { loading: false, error: null, taskFilter: 'all', diffMode: 'changed', diffSearch: '', suiteFilter: 'all' },
  runsFilters: { benchmark: 'all', taskset: 'all', model: 'all', status: 'all', search: '', showArchived: false },
  benchState: {
    envKey: '',
    benchFilter: 'all',
    model: 'all',
    protocol: 'all',
    search: '',
    hideZeroValid: true,
    completeOnly: false,
    sort: 'pass_desc',
    baselineId: null,
  },
  editingRunId: null,
  pollTimer: null,
  disposeRequestsViewer: null,
};

export function parseRoute(allowWatchRoutes = state.watchMode) {
  const rawHash = location.hash.replace(/^#\/?/, '');
  const qIdx = rawHash.indexOf('?');
  const pathPart = qIdx >= 0 ? rawHash.slice(0, qIdx) : rawHash;
  const queryPart = qIdx >= 0 ? rawHash.slice(qIdx + 1) : '';
  const hashParams = new URLSearchParams(queryPart);
  const parts = pathPart.split('/').filter(Boolean);
  if (parts[0] === 'episode' && parts[1]) {
    try {
      return { name: 'episode', id: decodeURIComponent(parts[1]) };
    } catch {
      return { name: 'overview' };
    }
  }
  if (parts[0] === 'benchmarks') {
    return allowWatchRoutes ? { name: 'benchmarks', env: hashParams.get('env') || '' } : { name: 'overview' };
  }
  if (parts[0] === 'runs') {
    return allowWatchRoutes ? { name: 'runs' } : { name: 'overview' };
  }
  if (['episodes', 'compare', 'protocol'].includes(parts[0])) return { name: parts[0] };
  return { name: 'overview' };
}

export function resolveCatalogRunId(token, catalogRuns = state.runsCatalog) {
  const key = String(token || '').trim();
  if (!key) return null;
  const hit = (catalogRuns || []).find((r) => r.id === key || r.name === key);
  return hit ? hit.id : null;
}

export function studyRunsQuery() {
  if (!state.watchMode || !state.selectedRuns.length) return '';
  return `&runs=${encodeURIComponent(state.selectedRuns.join(','))}`;
}

export function readRequestedRuns() {
  const fromUrl = new URLSearchParams(location.search).get('runs');
  if (fromUrl) return fromUrl.split(',').map((s) => s.trim()).filter(Boolean).slice(0, 8);
  try {
    const saved = JSON.parse(localStorage.getItem(WATCH_STORAGE_KEY) || '[]');
    if (Array.isArray(saved)) return saved.filter((x) => typeof x === 'string' && x.trim()).slice(0, 8);
  } catch {
    /* ignore storage errors */
  }
  return [];
}

export function readRequestedBaseline() {
  return (new URLSearchParams(location.search).get('baseline') || '').trim() || null;
}

export function syncRunsQueryUrl(runIds, baselineId = state.compareBaseline) {
  try {
    localStorage.setItem(WATCH_STORAGE_KEY, JSON.stringify(runIds));
  } catch {
    /* ignore */
  }
  const url = new URL(location.href);
  if (runIds.length) url.searchParams.set('runs', runIds.join(','));
  else url.searchParams.delete('runs');
  if (baselineId && runIds.includes(baselineId)) url.searchParams.set('baseline', baselineId);
  else url.searchParams.delete('baseline');
  history.replaceState(history.state, '', url.pathname + url.search + url.hash);
}

export function ensureDefaultBenchEnv() {
  if (!state.environments.length) return;
  const exists = state.benchState.envKey && state.environments.some((e) => e.env_key === state.benchState.envKey);
  if (exists) return;
  const firstSel = state.selectedRuns[0];
  const selRun = firstSel ? state.runsCatalog.find((r) => r.id === firstSel) : null;
  if (selRun?.env_key && state.environments.some((e) => e.env_key === selRun.env_key)) {
    state.benchState.envKey = selRun.env_key;
    return;
  }
  state.benchState.envKey = state.environments[0].env_key;
}

export function selectedRunsStampsKey(runIds, baselineId) {
  const byId = new Map(state.runsCatalog.map((r) => [r.id, r]));
  const stamps = runIds
    .map((id) => {
      const r = byId.get(id);
      return `${id}:${r?.stamp || ''}:${r?.meta_updated_at || ''}`;
    })
    .join('|');
  return `${stamps}::base=${baselineId || ''}`;
}

export function stripEpisodeQueryParams() {
  try {
    const u = new URL(location.href);
    let changed = false;
    for (const k of ['tab', 'step', 'frame', 'message']) {
      if (u.searchParams.has(k)) {
        u.searchParams.delete(k);
        changed = true;
      }
    }
    if (changed) history.replaceState(history.state, '', u.pathname + u.search + u.hash);
  } catch {
    /* ignore */
  }
}

export function currentPositionUrl(message = null) {
  if (!message && state.episodeTab === 'conversation') message = reader.currentMessageId(state.episodeId);
  if (message && state.episodeTab === 'conversation') {
    return episodePositionUrl(location.href, { episodeId: state.episodeId, tab: 'conversation', message });
  }
  const requested = state.stepLocation?.requestedStep;
  const actual = physicalStep(state.episode?.frames?.[state.frame]);
  return episodePositionUrl(location.href, {
    episodeId: state.episodeId,
    tab: state.episodeTab,
    message,
    step: requested ?? actual,
    frame: requested == null || requested === actual ? state.frame : null,
  });
}

export function syncPositionUrl(message = null) {
  if (state.episode && state.route.name === 'episode') {
    history.replaceState(history.state, '', currentPositionUrl(message));
  }
}

export function signalArrival(id) {
  if (!id || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  requestAnimationFrame(() => {
    const target = document.getElementById(id);
    if (!target) return;
    const label = target.querySelector('.message-number')?.parentElement || target;
    label.classList.add('trace-arrival');
    label.addEventListener('animationend', () => label.classList.remove('trace-arrival'), { once: true });
  });
}

export function buildSameTaskPeers(episode) {
  if (!episode || !episode.task) return [];
  const taskName = episode.task;
  const currentEpId = episode.episode;
  const peers = [];
  if (state.compareData && Array.isArray(state.compareData.tasks) && Array.isArray(state.compareData.runs)) {
    const taskRow = state.compareData.tasks.find((t) => t.task === taskName);
    if (taskRow && Array.isArray(taskRow.cells)) {
      const runsById = new Map(state.compareData.runs.map((r) => [r.id, r]));
      const baselineId = state.compareData.baseline_id;
      for (const cell of taskRow.cells) {
        const run = runsById.get(cell.run_id);
        const runName = run?.name || cell.run_id;
        const eps = Array.isArray(cell.episodes) ? cell.episodes : [];
        if (eps.length > 1) {
          for (const ep of eps) {
            peers.push({
              runId: cell.run_id,
              runName,
              episodeId: ep.episode_id,
              outcome: ep.outcome || cell.outcome,
              steps: ep.steps,
              repeatLabel: `r${ep.repeat ?? 0}`,
              isCurrent: ep.episode_id === currentEpId,
              isBaseline: cell.run_id === baselineId,
              hasTrace: ep.has_trace !== false,
            });
          }
        } else if (eps.length === 1) {
          const ep = eps[0];
          peers.push({
            runId: cell.run_id,
            runName,
            episodeId: ep.episode_id,
            outcome: ep.outcome || cell.outcome,
            steps: ep.steps ?? cell.avg_steps,
            repeatLabel: '',
            isCurrent: ep.episode_id === currentEpId,
            isBaseline: cell.run_id === baselineId,
            hasTrace: ep.has_trace !== false,
          });
        } else {
          peers.push({
            runId: cell.run_id,
            runName,
            episodeId: null,
            outcome: cell.outcome,
            steps: cell.avg_steps,
            repeatLabel: '',
            isCurrent: false,
            isBaseline: cell.run_id === baselineId,
            hasTrace: false,
          });
        }
      }
      return peers;
    }
  }
  if (state.study && Array.isArray(state.study.episodes) && state.selectedRuns.length >= 2) {
    const matching = state.study.episodes.filter((ep) => ep.task === taskName);
    if (matching.length >= 2) {
      const runsById = new Map(state.runsCatalog.map((r) => [r.id, r]));
      for (const ep of matching) {
        const rid = ep.run_id || ep.arm || '';
        const run = runsById.get(rid);
        peers.push({
          runId: rid,
          runName: run?.name || ep.arm || rid,
          episodeId: ep.episode,
          outcome: ep.run_error ? 'invalid' : ep.success ? 'pass' : 'fail',
          steps: ep.steps,
          repeatLabel: '',
          isCurrent: ep.episode === currentEpId,
          isBaseline: rid === state.compareBaseline,
          hasTrace: true,
        });
      }
    }
  }
  return peers;
}
