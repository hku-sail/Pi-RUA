import { $ } from './utils.js';
import { copyText as sharedCopyText, fetchJson, showToast as sharedShowToast } from '../shared/api.js';

/* Global UI State */
export const ui = {
  data: null,
  batches: [],
  knownBatchIds: new Set(),
  pendingNewLiveBatch: null,
  onlineWatch: false,
  watchRoots: [],
  controlMode: 'metadata_only',
  batchId: '',
  selected: 0,
  suiteFilter: 'all',
  statusFilter: 'all',
  taskSearch: '',
  taskSort: 'index',
  viewMode: 'table',
  barMetric: 'speed',
  frameGroupIdx: null,
  followLive: true,
  showAllCalls: false,
  toolSearch: '',
  actionId: null,
  pane: 'evidence',
  reqFilter: 'all',
  showAllReqs: false,
  highlightedReqId: null,
  inFlight: false,
  traceIndex: { available: false, byBatchOrig: new Map(), byBatchTask: new Map(), byOrig: new Map() },
};

/* Hub / Compare / Recipes Workspace State */
export const hub = {
  view: 'hub',
  monSub: 'tasks',
  search: '',
  filter: 'all',
  bench: 'all',
  taskset: 'all',
  sort: 'default',
  showHidden: false,
  compareIds: [],
  compareData: null,
  compareDisagreeOnly: false,
  compareDiffOnly: true,
  compareDiffSearch: '',
  editingBatchId: null,
  configCache: new Map(),
  configSearch: '',
  logFiles: [],
  logCounts: new Map(),
  selectedLogFile: '',
  logTail: 300,
  logQuery: '',
  logAutoTail: true,
  logLastContent: '',
  logBatchId: '',
  retrySelected: new Set(),
  retryBatchId: '',
  recipesLoaded: false,
  recipesPayload: null,
  recipeSearch: '',
  recipeBench: 'all',
  selectedRecipeId: '',
  recipeOptBg: true,
  recipeOptNoDash: true,
  recipeOptOut: '',
};

/* Late-bound module callbacks wired by main.js to keep imports strictly acyclic */
export const app = {
  render: () => {},
  refresh: async () => {},
  switchBatch: async () => {},
  pollBatches: async () => {},
  selectTask: () => {},
  renderFrames: () => {},
  renderRequests: () => {},
  openMonitor: async () => {},
  onHubRender: () => {},
  onHubBatchSwitched: () => {},
  onHubBatchesUpdated: () => {},
  onHubInit: () => {},
};

export function showToast(msg) {
  sharedShowToast(msg, { elementId: 'toast', durationMs: 2400 });
}

export function copyText(text, okMsg = 'Copied to clipboard') {
  return sharedCopyText(text, okMsg, { elementId: 'toast', durationMs: 2400 });
}

export function setHealth(stateCls, text) {
  $('health').className = `live-pill ${stateCls}`;
  $('healthText').textContent = text;
}

export function selectedRun() {
  return ui.data?.runs.find((r) => r.index === ui.selected);
}

/* Trace Viewer Study Mapping */
export async function loadTraceIndex() {
  let traceAvailable = false;
  let watchMode = false;

  try {
    const cat = await fetchJson('/api/trace-runs', { cache: 'no-store', timeoutMs: 15000 });
    if (cat && typeof cat === 'object') {
      traceAvailable = true;
      watchMode = Boolean(cat.watch_mode);
      ui.traceIndex = { ...ui.traceIndex, available: true, watchMode };
      if (ui.data) app.render();
      app.onHubRender();
    }
  } catch {
    /* fall through to /api/study probe */
  }

  try {
    const study = await fetchJson('/api/study', { cache: 'no-store', timeoutMs: 15000 });
    if (!study || !Array.isArray(study.episodes)) return;

    const roots = String(study.root || '')
      .split('|')
      .map((s) => s.trim().split('/').filter(Boolean).pop() || '')
      .filter(Boolean);

    const byBatchOrig = new Map();
    const byBatchTask = new Map();
    const byOrig = new Map();

    for (const ep of study.episodes) {
      const epId = ep.episode;
      if (!epId) continue;
      const m = /^r(\d+)__(.+)$/.exec(epId);
      const rootIdx = m ? Number(m[1]) : 0;
      const batchName = roots[rootIdx] || roots[0] || '';
      const orig = ep.orig_episode || (m ? m[2] : epId);
      if (batchName) {
        byBatchOrig.set(`${batchName}::${orig}`, epId);
        if (ep.task) byBatchTask.set(`${batchName}::${ep.task}`, epId);
      }
      if (!byOrig.has(orig)) byOrig.set(orig, epId);
    }

    ui.traceIndex = {
      available: true,
      watchMode: Boolean(study.watch_mode ?? watchMode),
      byBatchOrig,
      byBatchTask,
      byOrig,
    };
    if (ui.data) app.render();
    app.onHubRender();
  } catch {
    if (!traceAvailable) return;
  }
}

export function findTraceEpisodeId(batchName, run, exact = true) {
  if (!ui.traceIndex.available || !run) return null;
  const effectiveBatch = run.source_batch_name || batchName;
  const repeatStr = String(run.repeat ?? 0).padStart(2, '0');
  const orig = run.trace_orig_episode || `${run.task}_repeat${repeatStr}`;
  const { byBatchOrig, byBatchTask, byOrig, watchMode } = ui.traceIndex;
  const matched = byBatchOrig.get(`${effectiveBatch}::${orig}`);
  if (matched) return matched;
  if (watchMode && effectiveBatch && orig) return `${effectiveBatch}__${orig}`;
  if (exact) return null;
  return byBatchTask.get(`${effectiveBatch}::${run.task}`) || byOrig.get(orig) || null;
}

export function traceUrlFor(batchName, run, tab) {
  const effectiveBatch = run?.source_batch_name || batchName;
  const epId = findTraceEpisodeId(effectiveBatch, run, true);
  if (!epId) return null;
  const params = new URLSearchParams();
  if (ui.traceIndex.watchMode && effectiveBatch) params.set('runs', effectiveBatch);
  if (tab) params.set('tab', tab);
  const qs = params.toString();
  return `/trace${qs ? `?${qs}` : ''}#/episode/${encodeURIComponent(epId)}`;
}
