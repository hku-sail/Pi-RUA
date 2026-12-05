/* Model Context Window & Pricing Resolution (YAML config + localStorage override + presets) */
const PRICING_STORAGE_PREFIX = 'rua_dash_model_cfg_v1::';

export function presetForModel(model) {
  const low = String(model || '').toLowerCase();
  if (low.includes('deepseek')) {
    return { context_window: 128000, input_per_1m: 0.28, cached_input_per_1m: 0.028, cache_write_per_1m: 0.28, output_per_1m: 0.42 };
  }
  if (low.includes('qwen')) {
    return { context_window: 262144, input_per_1m: 0.40, cached_input_per_1m: 0.04, cache_write_per_1m: 0.40, output_per_1m: 1.20 };
  }
  if (low.includes('claude')) {
    return { context_window: 200000, input_per_1m: 3.00, cached_input_per_1m: 0.30, cache_write_per_1m: 3.75, output_per_1m: 15.00 };
  }
  if (low.includes('gpt-5') || low.includes('gpt-6')) {
    return { context_window: 1000000, input_per_1m: 2.50, cached_input_per_1m: 0.25, cache_write_per_1m: 2.50, output_per_1m: 10.00 };
  }
  return { context_window: 200000, input_per_1m: 2.00, cached_input_per_1m: 0.20, cache_write_per_1m: 2.00, output_per_1m: 8.00 };
}

function modelStorageKey(model) {
  return PRICING_STORAGE_PREFIX + (String(model || 'default').trim().toLowerCase() || 'default');
}

export function loadCustomModelCfg(model) {
  try {
    const raw = localStorage.getItem(modelStorageKey(model));
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === 'object') return parsed;
  } catch {
    /* ignore storage errors */
  }
  return null;
}

export function saveCustomModelCfg(model, cfg) {
  try {
    localStorage.setItem(modelStorageKey(model), JSON.stringify(cfg));
  } catch {
    /* ignore storage errors */
  }
}

export function clearCustomModelCfg(model) {
  try {
    localStorage.removeItem(modelStorageKey(model));
  } catch {
    /* ignore storage errors */
  }
}

export function getModelProfile(d) {
  const model = d?.model || 'default';
  const preset = presetForModel(model);
  const custom = loadCustomModelCfg(model);
  if (custom) {
    return {
      model,
      source: 'custom',
      context_window: Number(custom.context_window) || d?.context_window || preset.context_window,
      input_per_1m: Number(custom.input_per_1m ?? preset.input_per_1m),
      cached_input_per_1m: Number(custom.cached_input_per_1m ?? preset.cached_input_per_1m),
      cache_write_per_1m: Number(custom.cache_write_per_1m ?? preset.cache_write_per_1m),
      output_per_1m: Number(custom.output_per_1m ?? preset.output_per_1m),
    };
  }
  if (d?.pricing && typeof d.pricing === 'object') {
    return {
      model,
      source: 'config',
      context_window: Number(d.context_window) || preset.context_window,
      input_per_1m: Number(d.pricing.input_per_1m ?? 0),
      cached_input_per_1m: Number(d.pricing.cached_input_per_1m ?? d.pricing.input_per_1m ?? 0),
      cache_write_per_1m: Number(d.pricing.cache_write_per_1m ?? d.pricing.input_per_1m ?? 0),
      output_per_1m: Number(d.pricing.output_per_1m ?? 0),
    };
  }
  return {
    model,
    source: 'preset',
    context_window: Number(d?.context_window) || preset.context_window,
    input_per_1m: preset.input_per_1m,
    cached_input_per_1m: preset.cached_input_per_1m,
    cache_write_per_1m: preset.cache_write_per_1m,
    output_per_1m: preset.output_per_1m,
  };
}

export function usageTokens(u) {
  if (!u || typeof u !== 'object') return null;
  const rawInp = u.input_tokens ?? u.prompt_tokens ?? null;
  const out = u.output_tokens ?? u.completion_tokens ?? null;
  if (rawInp == null && out == null) return null;
  const cached =
    u.input_tokens_details?.cached_tokens ??
    u.prompt_tokens_details?.cached_tokens ??
    u.prompt_cache_hit_tokens ??
    u.cache_read_input_tokens ??
    null;
  const write =
    u.input_tokens_details?.cache_write_tokens ??
    u.input_tokens_details?.cache_creation_input_tokens ??
    u.cache_creation_input_tokens ??
    null;
  const reasoning =
    u.output_tokens_details?.reasoning_tokens ??
    u.output_tokens_details?.thinking_tokens ??
    u.completion_tokens_details?.reasoning_tokens ??
    u.reasoning_tokens ??
    null;
  const isAnthropicSplit =
    rawInp != null &&
    Object.hasOwn(u, 'input_tokens') &&
    !Object.hasOwn(u, 'prompt_tokens') &&
    !Object.hasOwn(u, 'input_tokens_details') &&
    (Object.hasOwn(u, 'cache_read_input_tokens') || Object.hasOwn(u, 'cache_creation_input_tokens'));
  const inp = isAnthropicSplit ? rawInp + (cached || 0) + (write || 0) : rawInp;
  const uncached = inp != null ? Math.max(0, inp - (cached || 0) - (write || 0)) : null;
  return { inp, out, cached, write, reasoning, uncached };
}

export function computeUsageCost(u, profile) {
  const t = usageTokens(u);
  if (!t || !profile) return { cost: null, saved: null };
  const uncached = t.uncached || 0;
  const cached = t.cached || 0;
  const write = t.write || 0;
  const out = t.out || 0;
  const cost = (
    uncached * profile.input_per_1m +
    cached * profile.cached_input_per_1m +
    write * profile.cache_write_per_1m +
    out * profile.output_per_1m
  ) / 1e6;
  const saved = (cached * Math.max(0, profile.input_per_1m - profile.cached_input_per_1m)) / 1e6;
  return { cost, saved };
}

export function computeAggregateCost(metrics, requests, profile) {
  if (Array.isArray(requests) && requests.length) {
    let totalCost = 0;
    let totalSaved = 0;
    let counted = 0;
    for (const q of requests) {
      const { cost, saved } = computeUsageCost(q.usage, profile);
      if (cost != null) {
        totalCost += cost;
        totalSaved += saved || 0;
        counted += 1;
      }
    }
    if (counted > 0) return { cost: totalCost, saved: totalSaved };
  }
  if (metrics && (metrics.input_tokens != null || metrics.output_tokens != null)) {
    const inp = metrics.input_tokens || 0;
    const cached = metrics.cached_tokens || 0;
    const write = metrics.cache_write_tokens || 0;
    const uncached = Math.max(0, inp - cached - write);
    const out = metrics.output_tokens || 0;
    const cost = (
      uncached * profile.input_per_1m +
      cached * profile.cached_input_per_1m +
      write * profile.cache_write_per_1m +
      out * profile.output_per_1m
    ) / 1e6;
    const saved = (cached * Math.max(0, profile.input_per_1m - profile.cached_input_per_1m)) / 1e6;
    return { cost, saved };
  }
  return { cost: null, saved: null };
}
