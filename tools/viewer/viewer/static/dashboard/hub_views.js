import { $ } from './utils.js';
import { app, copyText, hub, ui } from './state.js';
import {
  bindHubTableEvents,
  openMetaDialog,
  renderHub,
  saveMetaPatch,
  updateCompareSelectionBar,
} from './hub_table.js';
import {
  bindMonitorSubEvents,
  loadAndRenderConfig,
  loadAndRenderLogs,
  renderMonitorMeta,
  renderRetryBuilder,
  setMonitorSub,
} from './hub_logs.js';
import {
  bindCompareEvents,
  ensureDefaultCompareIds,
  loadAndRenderCompare,
  renderCompareSlotPickers,
} from './hub_compare.js';
import { bindRecipesEvents, loadAndRenderRecipes } from './hub_recipes.js';

export { loadAndRenderLogs, renderHub, renderMonitorMeta, renderRetryBuilder, setMonitorSub };

function safeDecode(s) {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
}

export function updateHash() {
  let target = '#hub';
  if (hub.view === 'monitor') target = ui.batchId ? `#monitor/${encodeURIComponent(ui.batchId)}` : '#monitor';
  else if (hub.view === 'compare') target = hub.compareIds.length ? `#compare/${hub.compareIds.map(encodeURIComponent).join(',')}` : '#compare';
  else if (hub.view === 'recipes') target = '#recipes';
  if (window.location.hash !== target) {
    history.replaceState(null, '', target);
  }
}

export function setView(viewName, { skipHash = false } = {}) {
  if (!['hub', 'monitor', 'compare', 'recipes'].includes(viewName)) viewName = 'hub';
  hub.view = viewName;
  for (const v of ['hub', 'monitor', 'compare', 'recipes']) {
    const el = $('view-' + v);
    if (el) el.hidden = v !== viewName;
  }
  document.querySelectorAll('#workspaceNav [data-ws-view]').forEach((btn) => {
    const active = btn.dataset.wsView === viewName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-current', active ? 'page' : 'false');
  });
  const picker = $('topbarBatchPicker');
  if (picker) picker.hidden = viewName !== 'monitor';

  if (!skipHash) updateHash();
  if (viewName === 'hub') renderHub();
  else if (viewName === 'monitor') {
    renderMonitorMeta();
    if (hub.monSub === 'config') loadAndRenderConfig();
    else if (hub.monSub === 'logs') loadAndRenderLogs(true);
    else if (hub.monSub === 'retry') renderRetryBuilder();
  } else if (viewName === 'compare') {
    ensureDefaultCompareIds(updateCompareSelectionBar);
    loadAndRenderCompare();
  } else if (viewName === 'recipes') {
    loadAndRenderRecipes();
  }
}

export async function openMonitor(bid, { subView = 'tasks', openTaskIndex = null } = {}) {
  if (bid && bid !== ui.batchId) {
    await app.switchBatch(bid);
  }
  setMonitorSub(subView);
  setView('monitor');
  if (openTaskIndex != null && ui.data?.runs?.some((r) => r.index === openTaskIndex)) {
    app.selectTask(openTaskIndex);
  }
}

export function applyHashRoute() {
  const raw = (window.location.hash || '').replace(/^#/, '');
  if (!raw || raw === 'hub') {
    setView('hub', { skipHash: true });
    return;
  }
  const [head, rest] = raw.split('/', 2);
  if (head === 'monitor') {
    const bid = rest ? safeDecode(rest) : '';
    if (bid && ui.batches.some((b) => b.id === bid) && bid !== ui.batchId) {
      app.switchBatch(bid).then(() => setView('monitor', { skipHash: true }));
    } else {
      setView('monitor', { skipHash: true });
    }
  } else if (head === 'compare') {
    if (rest) {
      const ids = rest.split(',').map(safeDecode).filter((id) => ui.batches.some((b) => b.id === id));
      if (ids.length >= 2) hub.compareIds = ids.slice(0, 4);
    }
    setView('compare', { skipHash: true });
  } else if (head === 'recipes') {
    setView('recipes', { skipHash: true });
  } else {
    setView('hub', { skipHash: true });
  }
}

export function bindHubEvents() {
  $('brandHomeLink')?.addEventListener('click', (e) => { e.preventDefault(); setView('hub'); });
  $('backToHubBtn')?.addEventListener('click', () => setView('hub'));
  $('hubGotoRecipesBtn')?.addEventListener('click', () => setView('recipes'));
  $('workspaceNav')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-ws-view]');
    if (btn) setView(btn.dataset.wsView);
  });
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-copy-text]');
    if (btn) copyText(btn.dataset.copyText);
  });

  bindHubTableEvents({ setView, openMonitor, renderMonitorMeta });
  bindMonitorSubEvents({ saveMetaPatch, openMetaDialog });
  bindCompareEvents({ updateHash, updateCompareSelectionBar, openMonitor });
  bindRecipesEvents();
  window.addEventListener('hashchange', applyHashRoute);
}

export const hubHooks = {
  onInit() {
    applyHashRoute();
    renderHub();
    renderMonitorMeta();
  },
  onRender() {
    renderMonitorMeta();
    if (hub.view === 'hub') renderHub();
    if (hub.view === 'compare') renderCompareSlotPickers();
    if (hub.view === 'monitor' && hub.monSub === 'retry') renderRetryBuilder();
  },
  onBatchSwitched() {
    hub.selectedLogFile = '';
    hub.logBatchId = '';
    hub.logLastContent = '';
    const viewer = $('logViewerBody');
    if (viewer) viewer._logHtml = '';
    renderMonitorMeta();
    if (hub.view === 'monitor') {
      updateHash();
      if (hub.monSub === 'config') loadAndRenderConfig();
      else if (hub.monSub === 'logs') loadAndRenderLogs(true);
      else if (hub.monSub === 'retry') renderRetryBuilder();
    }
  },
  onBatchesUpdated() {
    if (hub.view === 'hub') renderHub();
    renderMonitorMeta();
  },
  openMonitor,
  setView,
};
