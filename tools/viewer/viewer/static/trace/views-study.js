import {
  armLabel,
  episodesCard,
  escapeHtml,
  formatDate,
  formatNumber,
  icon,
  metricCard,
  raw,
  safeCssToken,
  toHtmlString,
} from './lib.js';
import { renderSelectedRunsPanel } from './views-runs.js';

function pageHeader(study, eyebrow, title, subtitle, actions = '') {
  return `<header class="page-header"><div class="page-heading"><div class="eyebrow">${toHtmlString(eyebrow)}</div><h1 class="page-title">${toHtmlString(title)}</h1><p class="page-subtitle">${toHtmlString(subtitle)}</p></div><div class="page-actions">${toHtmlString(actions)}</div></header>`;
}

function downloadButton(label = 'Export results') {
  return `<a class="button" href="/api/artifacts/results.json?download=1">${icon('download')}${escapeHtml(label)}</a>`;
}

function armComparison(aggregates) {
  return `<div class="arm-list">${aggregates.map((arm) => {
    const percent = Math.round((arm.success_rate_valid || 0) * 100);
    const armToken = safeCssToken(arm.arm);
    return `<div class="arm-row"><div class="arm-row-top"><span class="arm-dot ${armToken}"></span><span class="arm-name">${escapeHtml(armLabel(arm.arm))}</span><span class="arm-rate ${percent ? 'success-text' : ''}">${escapeHtml(percent)}%</span></div><div class="arm-track"><div class="arm-fill ${armToken}" style="width:${Math.max(percent, 1)}%"></div></div><div class="arm-row-foot"><span>${escapeHtml(arm.successes)} / ${escapeHtml(arm.valid)} succeeded</span><span>${escapeHtml(arm.completed)} / ${escapeHtml(arm.scheduled)} completed</span></div></div>`;
  }).join('')}</div>`;
}

function successDonut(study) {
  const { successes, episodes } = study.totals;
  const failed = episodes - successes;
  const percent = episodes ? (successes / episodes) * 100 : 0;
  const circumference = 2 * Math.PI * 43;
  return `<div class="donut-wrap"><div class="donut"><svg viewBox="0 0 104 104"><circle cx="52" cy="52" r="43" fill="none" stroke="var(--surface-4)" stroke-width="9"/><circle cx="52" cy="52" r="43" fill="none" stroke="var(--success)" stroke-width="9" stroke-linecap="round" stroke-dasharray="${(circumference * percent) / 100} ${circumference}"/></svg><div class="donut-center"><div class="donut-value">${Math.round(percent)}%</div><div class="donut-label">overall</div></div></div><div class="legend"><div class="legend-item"><span class="legend-swatch" style="background:var(--success)"></span>Succeeded<span class="legend-value">${escapeHtml(successes)}</span></div><div class="legend-item"><span class="legend-swatch" style="background:var(--surface-4)"></span>Failed<span class="legend-value">${escapeHtml(failed)}</span></div><div class="legend-item"><span class="legend-swatch" style="background:var(--info)"></span>Runtime errors<span class="legend-value">${escapeHtml(study.totals.runtime_errors)}</span></div></div></div>`;
}

function validationList(study, limit = 6) {
  const checks = study.validation?.checks || {};
  return `<div class="validation-list">${Object.entries(checks).slice(0, limit).map(([name, passed]) => `<div class="validation-item"><span class="validation-icon">${icon(passed ? 'check' : 'info')}</span><span class="validation-name">${escapeHtml(name.replaceAll('_', ' '))}</span><span class="validation-value ${passed ? '' : 'warning-text'}">${passed ? 'PASS' : 'CHECK'}</span></div>`).join('')}</div>`;
}

export function renderOverview(study, filters) {
  const { totals, protocol } = study;
  const task = study.task || protocol?.task || 'Task description not recorded';
  const successRate = totals.episodes ? ((totals.successes / totals.episodes) * 100).toFixed(1) : '0.0';
  return `${pageHeader(
    study,
    raw(`${icon('activity')}RUN OVERVIEW`),
    study.name,
    `${study.label} · Generated ${formatDate(study.generated_at)}`,
    raw(`<span class="status-badge ${study.complete ? 'success' : 'warning'}">${study.complete ? 'COMPLETE' : 'IN PROGRESS'}</span>${downloadButton()}`),
  )}
    ${renderSelectedRunsPanel(study)}
    ${protocol?.per_group ? `<div class="conversation-notice">${escapeHtml(protocol.note || 'Experimental conditions differ across arms.')}</div>` : ''}
    <div class="metric-grid">
      ${metricCard('Episodes', formatNumber(totals.episodes), `${totals.completed} completed`, 'episodes', 'info')}
      ${metricCard('Success rate', raw(`${escapeHtml(successRate)}<small>%</small>`), `${totals.successes} / ${totals.episodes} tasks succeeded`, 'success', 'success')}
      ${metricCard('Total actions', formatNumber(totals.actions), 'Across all episodes', 'activity', 'purple')}
      ${metricCard('Simulation steps', formatNumber(totals.simulation_steps), `Limit per episode: ${typeof protocol?.max_simulation_steps === 'number' ? formatNumber(protocol.max_simulation_steps) : protocol?.max_simulation_steps ?? '—'}`, 'robot', 'warning')}
      ${metricCard('Execution verified', raw(`${escapeHtml(totals.verified)}<small>/${escapeHtml(totals.episodes)}</small>`), `${totals.runtime_errors} runtime errors`, 'checkCircle', 'success')}
    </div>
    <div class="grid-2">
      <section class="card"><div class="card-header"><div class="card-title">${icon('robot')}Task & protocol</div><span class="card-meta mono">${escapeHtml(protocol?.task || '—')}</span></div><div class="card-body"><div class="task-quote">${escapeHtml(task)}</div><div class="meta-grid"><div><div class="meta-label">Initial states</div><div class="meta-value mono">${escapeHtml((protocol?.held_out_initial_states || []).join(', '))}</div></div><div><div class="meta-label">Camera</div><div class="meta-value">${typeof protocol?.camera_size === 'number' ? `${escapeHtml(protocol.camera_size)} × ${escapeHtml(protocol.camera_size)}` : escapeHtml(protocol?.camera_size ?? '—')} · RGB</div></div><div><div class="meta-label">Action budget</div><div class="meta-value">${escapeHtml(protocol?.max_actions ?? '—')} actions / episode</div></div><div><div class="meta-label">Control</div><div class="meta-value">${escapeHtml(protocol?.control || 'Absolute + relative delta')}</div></div></div></div></section>
      <section class="card"><div class="card-header"><div class="card-title">${icon('compare')}Arm comparison</div><a class="card-meta" href="#/compare">Full comparison →</a></div><div class="card-body">${armComparison(study.aggregates)}</div></section>
    </div>
    <div class="grid-2">
      <section class="card"><div class="card-header"><div class="card-title">${icon('success')}Outcome distribution</div><span class="card-meta">official success flag</span></div><div class="card-body">${successDonut(study)}</div></section>
      <section class="card"><div class="card-header"><div class="card-title">${icon('checkCircle')}Validation</div><a class="card-meta" href="#/protocol">All ${Object.keys(study.validation?.checks || {}).length} checks →</a></div><div class="card-body">${validationList(study)}</div></section>
    </div>
    <div class="section-row"><h2 class="section-title">Recent episodes</h2><div class="section-actions"><a class="button small ghost" href="#/episodes">View all ${escapeHtml(totals.episodes)} ${icon('chevronRight')}</a></div></div>
    ${episodesCard(study, { ...filters, arm: 'all', outcome: 'all', quality: 'all', search: '' }, { showFilters: false, limit: 8 })}`;
}

export function renderEpisodes(study, filters, viewMode = 'table') {
  return `${pageHeader(
    study,
    raw(`${icon('episodes')}RUN EXPLORER`),
    'Episodes',
    'Filter, search, and inspect step-by-step trajectories for each run',
    raw(downloadButton('Download manifest')),
  )}
    ${episodesCard(study, filters, { viewMode })}
    <div class="footer-note">${icon('info')}Success comes from the official simulator verdict; a gripper close command does not imply a successful grasp, and low-motion actions are not automatically judged as failures.</div>`;
}

function comparisonChart(aggregates) {
  return `<div class="comparison-chart">${aggregates.map((arm) => {
    const percent = Math.round(arm.success_rate_valid * 100);
    const armToken = safeCssToken(arm.arm);
    return `<div class="comparison-axis"><span class="comparison-label">${escapeHtml(arm.arm)}</span><div class="comparison-bars"><div class="comparison-bar arm-fill ${armToken}" style="width:${Math.max(percent, 1)}%"></div></div><span class="comparison-value">${escapeHtml(percent)}%</span></div>`;
  }).join('')}<div class="chart-axis-labels"><span>0</span><span>25</span><span>50</span><span>75</span><span>100%</span></div></div>`;
}

function probeCards(study) {
  if (study.format === 'harness') {
    return `<div class="table-wrap"><table class="comparison-table"><thead><tr><th>Arm</th><th>False done claims</th><th>First measurement target hits</th><th>Measurement calls</th></tr></thead><tbody>${study.aggregates.map((a) => {
      const m = a.harness_metrics;
      return `<tr><td>${escapeHtml(armLabel(a.arm))}</td><td>${escapeHtml(m?.failed_done_declarations ?? '—')}</td><td>${m?.initial_measurement_audited ? `${escapeHtml(m.initial_measurement_target_hits)}/${escapeHtml(m.initial_measurement_audited)}` : '—'}</td><td>${escapeHtml(m?.measurement_calls ?? '—')}</td></tr>`;
    }).join('')}</tbody></table></div><p class="muted">Target hits come from evaluation-side segmentation audits and are never shown to the model; accurate localization does not guarantee a successful grasp.</p>`;
  }
  if (!study.probe_evaluation) return '<p class="muted">Probe evaluation is not available for this dataset.</p>';
  const probe = study.probe_evaluation;
  const directions = probe.directions || {};
  const states = Object.entries(probe.state_checks || {});
  const stateCorrect = states.filter(([, item]) => item.reference_match).length;
  const explicit = probe.probes_task_explicit || {};
  const targeting = [explicit.bowl_pixel, explicit.plate_pixel].filter((item) => item?.inside).length;
  const cards = [
    ['Target localization', `${targeting} / 2`, targeting === 2 ? 'Within visible target bounds' : 'Localization offset detected', targeting === 2],
    ['Direction probe', `${directions.correct || 0} / ${directions.total || 0}`, 'Image motion direction probe', directions.correct === directions.total],
    ['State recognition', `${stateCorrect} / ${states.length}`, 'Grasp / release state checks', stateCorrect === states.length],
    ['Input parity', `${(study.input_parity || []).filter((item) => item.exact_processor_parity).length} / ${(study.input_parity || []).length}`, 'processor exact parity', (study.input_parity || []).every((item) => item.exact_processor_parity)],
  ];
  return `<div class="probe-grid">${cards.map(([title, value, foot, ok]) => `<div class="probe-card"><div class="probe-title">${escapeHtml(title)}</div><div class="probe-value">${escapeHtml(value)}</div><div class="probe-check ${ok ? 'success-text' : 'warning-text'}">${escapeHtml(foot)}</div></div>`).join('')}</div>`;
}

export function renderComparison(study) {
  return `${pageHeader(
    study,
    raw(`${icon('compare')}MODEL ANALYSIS`),
    'Arm Comparison',
    `${study.totals.episodes} episodes · ${study.aggregates.length} experiment arms`,
    raw(downloadButton()),
  )}
    ${renderSelectedRunsPanel(study)}
    <div class="grid-2"><section class="card"><div class="card-header"><div class="card-title">${icon('success')}Valid-run success rate</div><span class="card-meta">official evaluator</span></div><div class="card-body">${comparisonChart(study.aggregates)}</div></section><section class="card"><div class="card-header"><div class="card-title">${icon('activity')}Outcome</div></div><div class="card-body">${successDonut(study)}</div></section></div>
    <section class="card"><div class="card-header"><div class="card-title">${icon('episodes')}Aggregate metrics</div></div><div class="table-wrap"><table class="comparison-table"><thead><tr><th>Arm</th><th>Completed</th><th>Valid runs</th><th>Succeeded</th><th>Success rate</th><th>Runtime errors</th><th>Close commands</th><th>Execution audit</th><th>Token audit</th></tr></thead><tbody>${study.aggregates.map((arm) => `<tr data-action="filter-arm" data-arm="${escapeHtml(arm.arm)}"><td class="cell-primary"><span class="arm-dot ${safeCssToken(arm.arm)}" style="display:inline-block;margin-right:8px"></span>${escapeHtml(armLabel(arm.arm))}</td><td class="mono">${escapeHtml(arm.completed)}/${escapeHtml(arm.scheduled)}</td><td class="mono">${escapeHtml(arm.valid)}</td><td class="mono ${arm.successes ? 'success-text' : ''}">${escapeHtml(arm.successes)}</td><td class="mono">${Math.round(arm.success_rate_valid * 100)}%</td><td class="mono">${escapeHtml(arm.runtime_errors)}</td><td class="mono">${escapeHtml(arm.episodes_with_close_action)}</td><td class="mono success-text">${escapeHtml(arm.execution_audits_verified)}/${escapeHtml(arm.valid)}</td><td class="mono">${escapeHtml(arm.audits_verified || '—')}</td></tr>`).join('')}</tbody></table></div></section>
    <div class="section-row"><h2 class="section-title">Visual & state diagnostics</h2></div>
    <section class="card"><div class="card-header"><div class="card-title">${icon('camera')}Probe evaluation</div><span class="card-meta">Single-scene diagnostic; not a generalization benchmark</span></div><div class="card-body">${probeCards(study)}<div class="insight-note" style="margin-top:14px">${icon('info')}<div>${study.aggregates.map((arm) => `${escapeHtml(armLabel(arm.arm))}: ${escapeHtml(arm.successes)}/${escapeHtml(arm.valid)}`).join(' · ')}. Metrics reflect the current dataset only; see Protocol and Limitations for comparison scope.</div></div></div></section>
    <div class="section-row"><h2 class="section-title">Comparison scope</h2></div>
    <section class="card"><div class="card-body"><ul class="limitations">${study.limitations.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></div></section>`;
}

export function renderProtocol(study) {
  const protocol = study.protocol || {};
  const items = [
    ['Task', protocol.task], ['Held-out states', (protocol.held_out_initial_states || []).join(', ')],
    ['Max actions', protocol.max_actions], ['Simulation steps', protocol.max_simulation_steps],
    ['Timeout', `${protocol.timeout_seconds || 0}s`], ['Camera size', `${protocol.camera_size || 0} × ${protocol.camera_size || 0}`],
    ['Backend contract', protocol.backend_input_contract], ['Development states', (protocol.development_initial_states || []).join(', ')],
    ['Camera history', protocol.camera_history],
  ];
  return `${pageHeader(
    study,
    raw(`${icon('protocol')}RUN CONFIGURATION`),
    'Protocol & validation',
    'Experiment protocol, input constraints, reproducibility metadata, and integrity checks',
    raw(`<a class="button" href="/api/artifacts/protocol.json?download=1">${icon('download')}Download protocol</a>`),
  )}
    <section class="card"><div class="card-header"><div class="card-title">${icon('protocol')}Frozen protocol</div><span class="card-meta mono">${escapeHtml(protocol.backend_input_contract || '')}</span></div><div class="card-body"><div class="protocol-grid">${items.map(([label, value]) => `<div class="protocol-item"><div class="meta-label">${escapeHtml(label)}</div><div class="protocol-value" style="${String(value).length > 40 ? 'font-size:11px;line-height:1.6' : ''}">${escapeHtml(value ?? '—')}</div></div>`).join('')}</div><div class="meta-grid"><div><div class="meta-label">Observations</div><div class="meta-value">${(protocol.model_observations || []).map(escapeHtml).join(' · ')}</div></div><div><div class="meta-label">Enhanced additions</div><div class="meta-value">${(protocol.enhanced_additions || []).map(escapeHtml).join(' · ')}</div></div></div></div></section>
    <div class="section-row"><h2 class="section-title">Integrity checks</h2></div>
    <div class="grid-equal"><section class="card"><div class="card-header"><div class="card-title">${icon('checkCircle')}Validation checks</div><span class="card-meta">${Object.keys(study.validation?.checks || {}).length} checks</span></div><div class="card-body">${validationList(study, 100)}</div></section><section class="card"><div class="card-header"><div class="card-title">${icon('database')}Artifacts</div></div><div class="card-body"><div class="validation-list">${(study.artifacts || ['results.json', 'conclusions.json', 'protocol.json', 'validation.json', 'episodes.csv', 'artifact_inventory.json']).map((name) => `<div class="validation-item"><span class="validation-icon">${icon('code')}</span><span class="validation-name mono">${escapeHtml(name)}</span><a class="button small ghost" style="margin-left:auto" href="/api/artifacts/${encodeURIComponent(name)}?download=1">${icon('download')}</a></div>`).join('')}</div><div class="insight-note" style="margin-top:14px">${icon('info')}<div>This server reads the selected trace directory in read-only mode without moving, copying, or modifying recorded artifacts.</div></div></div></section></div>
    <div class="section-row"><h2 class="section-title">Limitations</h2></div><section class="card"><div class="card-body"><ul class="limitations">${study.limitations.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul></div></section>`;
}
