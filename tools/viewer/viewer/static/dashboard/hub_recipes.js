import { $, esc, setMarkup, shellQuote } from './utils.js';
import { fetchJson } from '../shared/api.js';
import { hub } from './state.js';

export async function loadAndRenderRecipes() {
  if (!hub.recipesLoaded) {
    try {
      hub.recipesPayload = await fetchJson('/api/recipes', { cache: 'no-store', timeoutMs: 15000 });
    } catch {
      hub.recipesPayload = { available: false, recipes: [] };
    }
    hub.recipesLoaded = true;
  }
  renderRecipes();
}

export function renderRecipes() {
  const payload = hub.recipesPayload;
  const listEl = $('recipesList');
  const inspEl = $('recipeInspector');
  if (!listEl || !inspEl) return;

  if (!payload || !payload.available || !payload.recipes?.length) {
    setMarkup(listEl, '<div class="card"><div class="card-body"><div class="empty-box">No workspace recipes found. Start Dashboard with <code>--workspace &lt;RUA-main&gt;</code> to browse <code>configs/experiments/**/*.yaml</code>.</div></div></div>');
    setMarkup(inspEl, '<div class="card-body"><div class="empty-box">Recipes explorer requires a workspace root.</div></div>');
    return;
  }

  const benches = [...new Set(payload.recipes.map((r) => r.benchmark))].sort();
  const benchSel = $('recipeBenchFilter');
  if (benchSel) {
    benchSel.innerHTML =
      `<option value="all">All benchmarks (${benches.length})</option>` +
      benches.map((bn) => `<option value="${esc(bn)}" ${bn === hub.recipeBench ? 'selected' : ''}>${esc(bn)}</option>`).join('');
  }

  const q = hub.recipeSearch.trim().toLowerCase();
  const shown = payload.recipes.filter((r) => {
    if (hub.recipeBench !== 'all' && r.benchmark !== hub.recipeBench) return false;
    if (q && !`${r.name} ${r.rel_path} ${r.benchmark} ${r.model} ${r.protocol} ${r.description} ${(r.tags || []).join(' ')}`.toLowerCase().includes(q)) {
      return false;
    }
    return true;
  });

  if (!shown.some((r) => r.id === hub.selectedRecipeId)) {
    hub.selectedRecipeId = shown[0]?.id || '';
  }

  setMarkup(
    listEl,
    shown
      .map(
        (r) => `
      <button type="button" class="recipe-card ${r.id === hub.selectedRecipeId ? 'active' : ''}" data-recipe-id="${esc(r.id)}">
        <div class="recipe-card-head">
          <span class="bench-pill">${esc(r.benchmark)}</span>
          <span class="mono muted">c${esc(r.concurrency)} × r${esc(r.repeats)}</span>
        </div>
        <strong>${esc(r.name)}</strong>
        <div class="recipe-card-meta mono">${esc(r.model)} · ${esc(r.protocol)}</div>
        ${r.description ? `<p class="recipe-card-desc">${esc(r.description)}</p>` : ''}
      </button>`,
      )
      .join('') || '<div class="empty-box">No recipes match this filter.</div>',
  );

  const active = shown.find((r) => r.id === hub.selectedRecipeId);
  if (!active) {
    setMarkup(inspEl, '<div class="card-body"><div class="empty-box">Select a recipe on the left to inspect its config &amp; generate commands.</div></div>');
    return;
  }

  const flags = [];
  if (hub.recipeOptBg) flags.push('--bg');
  if (hub.recipeOptNoDash) flags.push('--no-dashboard');
  if (hub.recipeOptOut.trim()) flags.push(`-o ${shellQuote(hub.recipeOptOut.trim())}`);
  const launchCmd = `./exp launch ${shellQuote(active.rel_path)}${flags.length ? ' ' + flags.join(' ') : ''}`;
  const fullFlow = `cd ${shellQuote(payload.workspace)}\n${active.commands.preflight}\n${active.commands.plan}\n${launchCmd}`;

  inspEl.innerHTML = `
    <div class="card-header">
      <div class="card-title-group">
        <h2 class="card-title">${esc(active.name)}</h2>
        <span class="card-meta mono">${esc(active.rel_path)}</span>
      </div>
      <span class="rate-chip">Metadata-only safe mode</span>
    </div>
    <div class="card-body recipe-insp-body">
      ${active.description ? `<p class="recipe-desc-lead">${esc(active.description)}</p>` : ''}
      <div class="kv-grid">
        <div class="kv-item"><div class="kv-k">Benchmark / Taskset</div><div class="kv-v mono">${esc(active.benchmark)} · ${esc(active.taskset || '—')}</div></div>
        <div class="kv-item"><div class="kv-k">Model / Protocol</div><div class="kv-v mono">${esc(active.model)} · ${esc(active.protocol)}</div></div>
        <div class="kv-item"><div class="kv-k">Execution</div><div class="kv-v mono">concurrency ${esc(active.concurrency)} · repeats ${esc(active.repeats)} · gpus ${esc(JSON.stringify(active.gpus))}</div></div>
      </div>

      <div class="recipe-builder">
        <div class="retry-sec-title">Launch Command Builder</div>
        <div class="recipe-opts">
          <label class="hub-toggle-hidden"><input type="checkbox" id="rcpOptBg" ${hub.recipeOptBg ? 'checked' : ''}><span>Background tmux (<code>--bg</code>)</span></label>
          <label class="hub-toggle-hidden"><input type="checkbox" id="rcpOptNoDash" ${hub.recipeOptNoDash ? 'checked' : ''}><span>Reuse current Hub (<code>--no-dashboard</code>)</span></label>
          <input id="rcpOptOut" class="input input-xs" style="width:220px;" type="text" placeholder="Optional -o custom/output/dir" value="${esc(hub.recipeOptOut)}">
        </div>

        <div class="retry-cmd-box">
          <div class="retry-cmd-head">
            <span>1. Launch command (auto-discovered in Online Hub within ~5s)</span>
            <button type="button" class="btn btn-primary btn-xs" data-copy-text="${esc(launchCmd)}">Copy launch</button>
          </div>
          <pre class="code-block">${esc(launchCmd)}</pre>
        </div>

        <div class="retry-cmd-box">
          <div class="retry-cmd-head">
            <span>2. Full safe flow (Preflight → Dry-run Plan → Launch)</span>
            <button type="button" class="btn btn-secondary btn-xs" data-copy-text="${esc(fullFlow)}">Copy full flow</button>
          </div>
          <pre class="code-block">${esc(fullFlow)}</pre>
        </div>
      </div>

      <div>
        <div class="retry-cmd-head" style="margin-bottom:6px;">
          <span>Recipe YAML Source</span>
          <button type="button" class="btn btn-ghost btn-xs" data-copy-text="${esc(active.yaml_text)}">Copy YAML</button>
        </div>
        <pre class="code-block">${esc(active.yaml_text)}</pre>
      </div>
    </div>
  `;
}

export function bindRecipesEvents() {
  $('recipeSearch')?.addEventListener('input', (e) => { hub.recipeSearch = e.target.value; renderRecipes(); });
  $('recipeBenchFilter')?.addEventListener('change', (e) => { hub.recipeBench = e.target.value; renderRecipes(); });
  $('recipesList')?.addEventListener('click', (e) => {
    const card = e.target.closest('[data-recipe-id]');
    if (!card) return;
    hub.selectedRecipeId = card.dataset.recipeId;
    renderRecipes();
  });
  $('recipeInspector')?.addEventListener('change', (e) => {
    if (e.target.id === 'rcpOptBg') { hub.recipeOptBg = e.target.checked; renderRecipes(); }
    else if (e.target.id === 'rcpOptNoDash') { hub.recipeOptNoDash = e.target.checked; renderRecipes(); }
  });
  $('recipeInspector')?.addEventListener('input', (e) => {
    if (e.target.id === 'rcpOptOut') {
      hub.recipeOptOut = e.target.value;
      const pos = e.target.selectionStart;
      renderRecipes();
      const inp = $('rcpOptOut');
      if (inp) { inp.focus(); inp.setSelectionRange(pos, pos); }
    }
  });
}
