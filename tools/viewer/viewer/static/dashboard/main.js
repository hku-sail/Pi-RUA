import {
  $,
  BATCH_ACTIVE_STATES,
  computeAggregateCost,
  describeBatch,
  duration,
  esc,
  fmt,
  fmtCompact,
  fmtPct,
  fmtUsd,
  formatModelLabel,
  getModelProfile,
  isActiveRun,
  isArchivedBatch,
  setMarkup,
  stateText,
  suiteLabel,
  timeLabel,
  titleFor,
} from './utils.js';
import { createSseClient, fetchJson } from '../shared/api.js';
import { app, hub, loadTraceIndex, setHealth, showToast, traceUrlFor, ui } from './state.js';
import {
  alignSegment,
  bindMonitorEvents,
  renderBatchOverview,
  renderFrames,
  renderInspector,
  renderRequests,
  renderTasksTable,
  renderWatchBadge,
  selectTask,
  syncBatchSelectOptions,
} from './monitor.js';
import { bindHubEvents, hubHooks, loadAndRenderLogs, openMonitor, setView } from './hub_views.js';

let sseClient = null;
let sseOpen = false;

function render() {
  const d = ui.data;
  if (!d) return;
  const focus = document.activeElement;
  const selector = focus?.dataset.taskKey
    ? `[data-task-key="${CSS.escape(focus.dataset.taskKey)}"]`
    : focus?.dataset.suite
      ? `[data-suite="${CSS.escape(focus.dataset.suite)}"]`
      : focus?.dataset.actionId
        ? `[data-action-id="${CSS.escape(focus.dataset.actionId)}"]`
        : null;
  $('navTrace').hidden = !ui.traceIndex.available;
  if ($('footerTrace')) $('footerTrace').hidden = !ui.traceIndex.available;
  renderWatchBadge();
  renderBatchOverview(d);
  const shown = renderTasksTable(d);
  if ($('inspector').open && !$('inspector').hasAttribute('data-closing')) renderInspector(d, shown);
  alignSegment();
  app.onHubRender();
  if (selector && !focus.isConnected) document.querySelector(selector)?.focus({ preventScroll: true });
}

function updateHealthBanner(payload) {
  const isLive = BATCH_ACTIVE_STATES.has(payload.state) || (payload.runs || []).some(isActiveRun);
  setHealth(
    'live',
    payload.state === 'waiting'
      ? 'Watching · Idle'
      : isLive
        ? `LIVE · ${timeLabel(payload.updated_at)}`
        : isArchivedBatch(payload)
          ? 'Archive ready'
          : `Updated ${timeLabel(payload.updated_at)}`,
  );
}

async function switchBatch(newBatchId) {
  ui.batchId = newBatchId;
  ui.selected = 0;
  ui.suiteFilter = 'all';
  ui.statusFilter = 'all';
  ui.taskSearch = '';
  ui.frameGroupIdx = null;
  ui.followLive = true;
  ui.showAllCalls = false;
  ui.showAllReqs = false;
  ui.highlightedReqId = null;
  ui.pendingNewLiveBatch = null;
  $('newRunBanner').hidden = true;
  $('taskSearch').value = '';
  document.querySelectorAll('#statusFilter .seg-btn').forEach((b) =>
    b.classList.toggle('active', b.dataset.status === 'all'),
  );
  syncBatchSelectOptions();
  await refresh();
  connectEvents();
  app.onHubBatchSwitched(newBatchId);
}

async function refresh() {
  if (ui.inFlight === ui.batchId) return;
  ui.inFlight = ui.batchId;
  const wanted = ui.batchId;
  try {
    const url = '/api/evaluation' + (wanted ? '?batch_id=' + encodeURIComponent(wanted) : '');
    const received = await fetchJson(url, { cache: 'no-store', timeoutMs: 25000 });
    if (wanted !== ui.batchId) return;
    ui.data = received;
    if (received.online_watch) {
      ui.onlineWatch = true;
      if (Array.isArray(received.watch_roots)) ui.watchRoots = received.watch_roots;
    }
    if (!ui.batchId && received.batch_id) {
      ui.batchId = received.batch_id;
      syncBatchSelectOptions();
    }
    render();
    updateHealthBanner(received);
  } catch (e) {
    setHealth('error', `Update failed · ${e.message}`);
  } finally {
    if (ui.inFlight === wanted) ui.inFlight = false;
  }
}

function closeEvents() {
  if (sseClient) {
    sseClient.close();
    sseClient = null;
  }
  sseOpen = false;
}

function connectEvents() {
  closeEvents();
  if (!ui.batchId && !ui.onlineWatch) return;
  if (isArchivedBatch(ui.data) && ui.data.batch_id === ui.batchId) return;
  const qs = ui.batchId ? '?batch_id=' + encodeURIComponent(ui.batchId) : '';
  sseClient = createSseClient('/api/evaluation/events' + qs, {
    event: 'state',
    onOpen: () => { sseOpen = true; },
    onEvent: (update) => {
      if (ui.batchId && update.batch_id && update.batch_id !== ui.batchId) return;
      ui.data = update;
      render();
      updateHealthBanner(update);
      if (isArchivedBatch(update)) closeEvents();
    },
    onError: () => {
      sseOpen = false;
      setHealth('connecting', 'Reconnecting…');
    },
  });
}

async function pollBatches() {
  try {
    const latest = await fetchJson('/api/batches', { cache: 'no-store', timeoutMs: 15000 });
    if (!Array.isArray(latest)) return;

    const newlyLive = latest.find((b) => b.live && !ui.knownBatchIds.has(b.id));
    const newlyAdded = latest.find((b) => !ui.knownBatchIds.has(b.id));
    ui.batches = latest;
    latest.forEach((b) => ui.knownBatchIds.add(b.id));
    syncBatchSelectOptions();
    renderWatchBadge();

    if ((!ui.batchId || ui.data?.state === 'waiting') && latest.length) {
      await switchBatch(latest[0].id);
      showToast(`Connected to ${describeBatch(latest[0])}`);
      return;
    }

    if (newlyLive && newlyLive.id !== ui.batchId) {
      ui.pendingNewLiveBatch = newlyLive;
      $('newRunText').textContent = `New live experiment detected: ${newlyLive.name}`;
      $('newRunBanner').hidden = false;
    } else if (newlyAdded && newlyAdded.id !== ui.batchId && ui.onlineWatch) {
      showToast(`Discovered run: ${newlyAdded.name}`);
    }
    app.onHubBatchesUpdated();
  } catch {
    /* quiet retry on next interval */
  }
}

/* Wire late-bound module callbacks */
Object.assign(app, {
  render,
  refresh,
  switchBatch,
  pollBatches,
  selectTask,
  renderFrames,
  renderRequests,
  openMonitor,
  onHubRender: () => hubHooks.onRender(),
  onHubBatchSwitched: () => hubHooks.onBatchSwitched(),
  onHubBatchesUpdated: () => hubHooks.onBatchesUpdated(),
  onHubInit: () => hubHooks.onInit(),
});

/* Expose globals for backwards compatibility & debugging */
window.RUA_DASH = {
  ui, $, esc, fmt, fmtCompact, fmtUsd, fmtPct, duration, timeLabel, stateText, suiteLabel,
  titleFor, describeBatch, formatModelLabel, getModelProfile, computeAggregateCost,
  isActiveRun, isArchivedBatch, switchBatch, refresh, pollBatches, selectTask,
  showToast, setMarkup, traceUrlFor, syncBatchSelectOptions, render,
};
window.RUA_HUB = { ...hubHooks, openMonitor, setView };

async function init() {
  bindMonitorEvents();
  bindHubEvents();
  loadTraceIndex();
  try {
    const [batches, ws] = await Promise.all([
      fetchJson('/api/batches', { cache: 'no-store', timeoutMs: 20000 }),
      fetchJson('/api/watch-status', { cache: 'no-store', timeoutMs: 10000 }).catch(() => null),
    ]);
    ui.batches = Array.isArray(batches) ? batches : [];
    ui.batches.forEach((b) => ui.knownBatchIds.add(b.id));
    if (ws && typeof ws === 'object') {
      ui.onlineWatch = Boolean(ws.online_watch);
      ui.watchRoots = Array.isArray(ws.watch_roots) ? ws.watch_roots : [];
      ui.controlMode = ws.control_mode || 'metadata_only';
    }
    ui.batchId = ui.batches[0]?.id || '';
    syncBatchSelectOptions();
    renderWatchBadge();
    await refresh();
    connectEvents();
    app.onHubInit();
  } catch (e) {
    setHealth('error', `Could not load batches · ${e.message}`);
  }
}

init();

setInterval(() => {
  if (isArchivedBatch(ui.data) && ui.data.batch_id === ui.batchId) return;
  if (!sseOpen) refresh();
}, 2000);

setInterval(() => {
  if (document.visibilityState === 'hidden') return;
  if (ui.onlineWatch) pollBatches();
}, 5000);

setInterval(() => {
  if (document.visibilityState === 'hidden') return;
  if (hub.view === 'monitor' && hub.monSub === 'logs' && hub.logAutoTail) {
    loadAndRenderLogs(false);
  }
}, 3000);
