import {
  bestPerInstance, compareInstances, comparePipelines, countChangedResults, countKinds, deviation, onlyInOne,
  pipelineKey, pipelineRows, prepare, publishedDeviation,
} from "./results.js?v=18";

const METRIC_LABELS = {
  total_distance: "Total distance",
  total_cpu_time: "CPU time",
  total_picking_time: "Total picking time with setup",
  makespan: "Makespan",
  on_time_rate: "On-time rate",
  max_tardiness: "Max tardiness",
  avg_tardiness: "Avg. tardiness",
  avg_lateness: "Avg. lateness",
  max_lateness: "Max lateness",
};

const KIND_LABELS = {
  better: "better", worse: "worse", fails: "fails now", fixed: "works now", failed: "failed in both", same: "same",
  none: "only one value",
};
const STAGE_LABELS = ["Item assignment", "Batching", "Routing", "Scheduling"];

let releases = [];
let built = "";
let release = null;
let data = null;
let baseRelease = null; // the older side of a comparison, null without one
let base = null;

const state = {
  page: 1,
  pageSize: 15,
  detailPage: 1,
  detailPageSize: 25,
  pipeline: null,
};

function byId(id) {
  return document.getElementById(id);
}

function fmt(value, digits = 3) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toLocaleString("en-US", { maximumFractionDigits: digits });
}

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function fmtSigned(value, digits = 3) {
  const text = fmt(value, digits);
  return value > 0 && Number(value.toFixed(digits)) !== 0 ? `+${text}` : text;
}

function failedCell(error) {
  return `<span class="failed" title="${esc(error)}">failed</span>`;
}

/* Data */

async function loadJson(path, version) {
  const response = await fetch(`${path}?v=${encodeURIComponent(version)}`);
  if (!response.ok) throw new Error(`Could not load ${path}: ${response.status}`);
  return response.json();
}

const cache = new Map();

async function loadInstanceSet(version, instanceSet) {
  const path = `data/${version}/${instanceSet}.json`;
  if (!cache.has(path)) cache.set(path, loadJson(path, built).then(prepare));
  return cache.get(path);
}

/* Page */

function toolbar(prefix, total, page, pageSize, sizes, noun) {
  const pageCount = Math.max(1, Math.ceil(total / pageSize));
  const start = (page - 1) * pageSize;
  return `
    <div class="ranking-toolbar">
      <div class="ranking-count">
        Showing ${total === 0 ? 0 : start + 1}–${Math.min(start + pageSize, total)} of ${total} ${noun}
      </div>
      <div class="ranking-controls">
        <label>
          Rows
          <select id="${prefix}Size">
            ${sizes.map(size => `<option ${size === pageSize ? "selected" : ""}>${size}</option>`).join("")}
          </select>
        </label>
        <button id="${prefix}Prev" ${page <= 1 ? "disabled" : ""}>Previous</button>
        <span>Page ${page} / ${pageCount}</span>
        <button id="${prefix}Next" ${page >= pageCount ? "disabled" : ""}>Next</button>
      </div>
    </div>`;
}

function connectToolbar(prefix, pageKey, sizeKey, renderAgain) {
  byId(`${prefix}Size`).addEventListener("change", event => {
    state[sizeKey] = Number(event.target.value);
    state[pageKey] = 1;
    renderAgain();
  });
  byId(`${prefix}Prev`).addEventListener("click", () => { state[pageKey] -= 1; renderAgain(); });
  byId(`${prefix}Next`).addEventListener("click", () => { state[pageKey] += 1; renderAgain(); });
}

function cards(entries) {
  return entries.map(([label, value]) => `
    <div class="summary-card">
      <div class="summary-value">${value}</div>
      <div class="summary-label">${esc(label)}</div>
    </div>`).join("");
}

function releaseText({ version, ware_ops_algos, ware_pipes_cosy, date, fresh }) {
  const link = (repository, commit) =>
    `<a href="https://github.com/kit-dsm/${repository}/commit/${esc(commit)}">${esc(commit.slice(0, 8))}</a>`;
  return `
    Results of ware_ops_algos ${esc(version)} (${link("ware_ops_algos", ware_ops_algos)}),
    computed on ${esc(date)} with ware_pipes_cosy ${link("ware_pipes_cosy", ware_pipes_cosy)}.
    ${fresh ? "Everything was computed new." : "Unchanged parts and their times come from earlier runs."}`;
}

function publishedText() {
  if (!data.published) return "There are no published values for this instance set.";
  const { metric, source, values, optimal, on_time_only: onTimeOnly } = data.published;
  const known = values.filter(value => value !== null).length;
  return `Published values: ${esc(METRIC_LABELS[metric].toLowerCase())} of ${known} of ${values.length} instances,
    ${optimal.filter(Boolean).length} of them proven optimal (${esc(source)}).
    ${onTimeOnly ? "Only solutions with all orders on time are compared with them." : ""}`;
}

function renderRelease() {
  byId("reportScope").textContent = `ware_ops_algos ${release.version}`
    + (base ? ` compared with ${baseRelease.version}` : "");
  byId("releaseInfo").innerHTML = [release, ...(base ? [baseRelease] : [])].map(releaseText)
    .concat(publishedText()).join("<br>");
}

function renderSummaryCards() {
  byId("summaryCards").innerHTML = cards([
    ["Instances", fmt(data.instances.length)],
    ["Pipelines", fmt(data.pipelines.length)],
    ["Results", fmt(data.pipelines.length * data.instances.length - data.errors.length)],
    ["Failed", fmt(data.errors.length)],
  ]);
}

function publishedCell({ deviation: value, instances }) {
  if (value === null) return "—";
  const n = data.instances.length;
  return fmt(value, 2) + (instances < n ? ` <span class="part" title="Mean of ${instances} instances">(${instances})</span>` : "");
}

function connectPipelineRows() {
  document.querySelectorAll("#mainTable .clickable-row").forEach(element => {
    element.addEventListener("click", () => {
      state.pipeline = Number(element.dataset.pipeline);
      state.detailPage = 1;
      renderTables();
    });
  });
}

function renderMainTable() {
  const metric = byId("metric").value;
  const rows = pipelineRows(data, metric);
  const start = (state.page - 1) * state.pageSize;
  const n = data.instances.length;

  byId("mainTable").innerHTML = `
    ${toolbar("ranking", rows.length, state.page, state.pageSize, [10, 15, 25, 50, 100], "pipelines")}
    <div class="table-wrap">
      <table class="data-table main-table">
        <thead>
          <tr>
            <th class="num">Rank</th>
            ${STAGE_LABELS.map(label => `<th>${label}</th>`).join("")}
            <th class="num">Mean ${esc(METRIC_LABELS[metric])}</th>
            <th class="num">From best [%]</th>
            <th class="num">From published [%]</th>
            <th class="num">Best</th>
            <th class="num">Failed</th>
            <th class="num">CPU [s]</th>
          </tr>
        </thead>
        <tbody>
          ${rows.slice(start, start + state.pageSize).map(row => `
            <tr class="clickable-row ${row.index === state.pipeline ? "is-selected" : ""} ${row.rank === 1 ? "is-best" : ""}"
                data-pipeline="${row.index}" title="Click to show the instances">
              <td class="num">${row.rank ?? "—"}</td>
              ${row.stages.map(stage => `<td title="${esc(stage)}">${esc(stage || "—")}</td>`).join("")}
              <td class="num">${row.failed === n ? failedCell("Failed for all instances") : fmt(row.value)}</td>
              <td class="num">${fmt(row.deviation)}</td>
              <td class="num">${publishedCell(row.published)}</td>
              <td class="num">${row.best} / ${n}</td>
              <td class="num">${row.failed ? `<span class="failed">${row.failed} / ${n}</span>` : "0"}</td>
              <td class="num">${fmt(row.cpu)}</td>
            </tr>`).join("")}
        </tbody>
      </table>
    </div>`;

  connectToolbar("ranking", "page", "pageSize", renderMainTable);
  connectPipelineRows();
}

function publishedValue(value, optimal) {
  return value === null ? "—" : `${fmt(value)}${optimal ? "" : ` <span class="part" title="Not proven optimal">(best known)</span>`}`;
}

function connectDetailPanel(renderAgain) {
  connectToolbar("detail", "detailPage", "detailPageSize", renderAgain);
  byId("closeDetail").addEventListener("click", () => {
    state.pipeline = null;
    renderTables();
  });
}

function renderDetailPanel() {
  const panel = byId("detailPanel");
  panel.hidden = state.pipeline === null;
  if (panel.hidden) return;

  const metric = byId("metric").value;
  const index = state.pipeline;
  const best = bestPerInstance(data, metric);
  const rows = data.instances.map((instance, column) => {
    const value = data.metrics[metric][index][column];
    return {
      instance,
      value,
      deviation: deviation(value, best[column], metric),
      reference: data.published?.metric === metric ? data.published.values[column] : null,
      optimal: data.published?.optimal[column],
      published: publishedDeviation(data, metric, index, column),
      cpu: data.metrics.total_cpu_time[index][column],
      error: data.errorOf.get(`${index}|${column}`),
    };
  });
  rows.sort((a, b) =>
    Boolean(b.error) - Boolean(a.error)
    || (b.deviation ?? 0) - (a.deviation ?? 0)
    || a.instance.localeCompare(b.instance)
  );
  const start = (state.detailPage - 1) * state.detailPageSize;

  byId("detailContent").innerHTML = `
    <div class="detail-header">
      <div>
        <h2>${esc(data.pipelines[index].filter(Boolean).join(" · "))}</h2>
        <p class="hint">Results on every instance of ${esc(byId("instanceSet").value)}.</p>
      </div>
      <button id="closeDetail">Close details</button>
    </div>
    ${toolbar("detail", rows.length, state.detailPage, state.detailPageSize, [25, 50, 100], "instances")}
    <div class="table-wrap">
      <table class="data-table instance-table">
        <thead>
          <tr>
            <th>Instance</th>
            <th class="num">${esc(METRIC_LABELS[metric])}</th>
            <th class="num">From best [%]</th>
            <th class="num">Published</th>
            <th class="num">From published [%]</th>
            <th class="num">CPU [s]</th>
          </tr>
        </thead>
        <tbody>
          ${rows.slice(start, start + state.detailPageSize).map(row => `
            <tr class="${row.deviation === 0 ? "is-best" : ""}">
              <td class="instance-name" title="${esc(row.instance)}">${esc(row.instance)}</td>
              <td class="num">${row.error ? failedCell(row.error) : fmt(row.value)}</td>
              <td class="num">${fmt(row.deviation)}</td>
              <td class="num">${publishedValue(row.reference, row.optimal)}</td>
              <td class="num">${fmt(row.published, 2)}</td>
              <td class="num">${fmt(row.cpu)}</td>
            </tr>${row.error ? `<tr class="error-row"><td colspan="6">${esc(row.error)}</td></tr>` : ""}`).join("")}
        </tbody>
      </table>
    </div>`;

  connectDetailPanel(renderDetailPanel);
}

/* Comparison */

function kindClass(kind) {
  return { better: "better", worse: "worse", fails: "failed", failed: "failed", fixed: "better" }[kind] ?? "";
}

function count(value, className) {
  return value ? `<span class="${className}">${value}</span>` : "0";
}

function renderComparisonCards(rows) {
  const total = { instances: 0, changed: 0, better: 0, worse: 0, fails: 0, fixed: 0, failed: 0 };
  for (const row of rows) for (const key of Object.keys(total)) total[key] += row[key];
  byId("summaryCards").innerHTML = cards([
    ["Results in both releases", fmt(total.instances)],
    ["Changed", fmt(total.changed)],
    ["Better / worse", `${fmt(total.better)} / ${fmt(total.worse)}`],
    ["Fail now / work now / failed in both", `${total.fails} / ${total.fixed} / ${total.failed}`],
  ]);
}

function renderOnlyInOne() {
  const only = onlyInOne(base, data);
  const names = keys => keys.map(key => esc(key.split("|").filter(Boolean).join(" · "))).join("; ");
  const parts = [];
  if (only.pipelinesBefore.length) parts.push(`Only in ${esc(baseRelease.version)}: ${names(only.pipelinesBefore)}.`);
  if (only.pipelinesAfter.length) parts.push(`Only in ${esc(release.version)}: ${names(only.pipelinesAfter)}.`);
  if (only.instances) parts.push(`${only.instances} instances are only in one of the releases.`);
  byId("onlyInOne").innerHTML = parts.join("<br>");
}

function renderComparisonTable() {
  const metric = byId("metric").value;
  const rows = comparePipelines(base, data, metric);
  const start = (state.page - 1) * state.pageSize;
  const [older, newer] = [esc(baseRelease.version), esc(release.version)];
  renderComparisonCards(rows);
  renderOnlyInOne();

  byId("mainTable").innerHTML = `
    ${toolbar("ranking", rows.length, state.page, state.pageSize, [10, 15, 25, 50, 100], "pipelines")}
    <div class="table-wrap">
      <table class="data-table comparison-table">
        <thead>
          <tr>
            ${STAGE_LABELS.map(label => `<th>${label}</th>`).join("")}
            <th class="num">Mean ${older}</th>
            <th class="num">Mean ${newer}</th>
            <th class="num">Change [%]</th>
            <th class="num">Changed</th>
            <th class="num">Better</th>
            <th class="num">Worse</th>
            <th class="num">Fail now</th>
            <th class="num" title="Mean deviation from the published values">From published ${older} [%]</th>
            <th class="num" title="Mean deviation from the published values">From published ${newer} [%]</th>
          </tr>
        </thead>
        <tbody>
          ${rows.slice(start, start + state.pageSize).map(row => {
            const index = data.rowOf.get(row.key);
            const part = row.publishedInstances && row.publishedInstances < row.instances
              ? ` <span class="part" title="Mean of ${row.publishedInstances} instances">(${row.publishedInstances})</span>` : "";
            const failed = row.before === null && row.fails + row.fixed + row.failed > 0;
            return `
            <tr class="clickable-row ${index === state.pipeline ? "is-selected" : ""}" data-pipeline="${index}"
                title="Click to show the instances">
              ${row.stages.map(stage => `<td title="${esc(stage)}">${esc(stage || "—")}</td>`).join("")}
              <td class="num">${failed ? failedCell("No instance worked in both releases") : fmt(row.before)}</td>
              <td class="num">${failed ? failedCell("No instance worked in both releases") : fmt(row.after)}</td>
              <td class="num">${fmtSigned(row.percent)}</td>
              <td class="num">${row.changed} / ${row.instances}</td>
              <td class="num">${count(row.better, "better")}</td>
              <td class="num">${count(row.worse, "worse")}</td>
              <td class="num">${count(row.fails, "failed")}</td>
              <td class="num">${fmt(row.publishedBefore, 2)}${part}</td>
              <td class="num">${fmt(row.publishedAfter, 2)}${part}</td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>
    </div>`;

  connectToolbar("ranking", "page", "pageSize", renderComparisonTable);
  connectPipelineRows();
}

function renderComparisonDetail() {
  const panel = byId("detailPanel");
  panel.hidden = state.pipeline === null;
  if (panel.hidden) return;

  const metric = byId("metric").value;
  const stages = data.pipelines[state.pipeline];
  const rows = compareInstances(base, data, metric, pipelineKey(stages));
  const kinds = countKinds(rows);
  const failure = row => ["fails", "fixed", "failed"].includes(row.kind);
  rows.sort((a, b) =>
    failure(b) - failure(a)
    || Math.abs(b.percent ?? 0) - Math.abs(a.percent ?? 0)
    || Math.abs(b.difference ?? 0) - Math.abs(a.difference ?? 0)
    || a.instance.localeCompare(b.instance)
  );
  const start = (state.detailPage - 1) * state.detailPageSize;
  const [older, newer] = [esc(baseRelease.version), esc(release.version)];
  const value = side => side.error ? failedCell(side.error) : fmt(side.value);

  byId("detailContent").innerHTML = `
    <div class="detail-header">
      <div>
        <h2>${esc(stages.filter(Boolean).join(" · "))}</h2>
        <p class="hint">
          ${esc(METRIC_LABELS[metric])} on every instance of ${esc(byId("instanceSet").value)}.
          ${kinds.changed} of ${rows.length} results changed.
        </p>
      </div>
      <button id="closeDetail">Close details</button>
    </div>
    ${toolbar("detail", rows.length, state.detailPage, state.detailPageSize, [25, 50, 100], "instances")}
    <div class="table-wrap">
      <table class="data-table comparison-instances">
        <thead>
          <tr>
            <th>Instance</th>
            <th class="num">${older}</th>
            <th class="num">${newer}</th>
            <th class="num">Change</th>
            <th class="num">Change [%]</th>
            <th>Result</th>
            <th class="num">Published</th>
            <th class="num" title="Deviation from the published value">From published ${older} [%]</th>
            <th class="num" title="Deviation from the published value">From published ${newer} [%]</th>
          </tr>
        </thead>
        <tbody>
          ${rows.slice(start, start + state.detailPageSize).map(row => {
            const column = data.columnOf.get(row.instance);
            const reference = data.published?.metric === metric ? data.published.values[column] : null;
            const error = row.after.error ?? row.before.error;
            return `
            <tr>
              <td class="instance-name" title="${esc(row.instance)}">${esc(row.instance)}</td>
              <td class="num">${value(row.before)}</td>
              <td class="num">${value(row.after)}</td>
              <td class="num">${fmtSigned(row.difference)}</td>
              <td class="num">${fmtSigned(row.percent)}</td>
              <td><span class="${kindClass(row.kind)}">${KIND_LABELS[row.kind]}</span></td>
              <td class="num">${publishedValue(reference, data.published?.optimal[column])}</td>
              <td class="num">${fmt(row.before.published, 2)}</td>
              <td class="num">${fmt(row.after.published, 2)}</td>
            </tr>${error ? `<tr class="error-row"><td colspan="9">${esc(error)}</td></tr>` : ""}`;
          }).join("")}
        </tbody>
      </table>
    </div>`;

  connectDetailPanel(renderComparisonDetail);
}

/* All instance sets at a glance, so that a change in another set is not missed. */
async function renderOverview() {
  const panel = byId("overviewPanel");
  panel.hidden = !base;
  if (panel.hidden) return;

  const versions = [baseRelease.version, release.version];
  const sets = instanceSets();
  const loaded = await Promise.all(sets.map(set => Promise.all(versions.map(version => loadInstanceSet(version, set)))));
  // The releases can have been changed while the data was loading.
  if (!base || versions[0] !== baseRelease.version || versions[1] !== release.version) return;

  const selected = byId("instanceSet").value;
  byId("overviewTable").innerHTML = `
    <div class="table-wrap">
      <table class="data-table overview-table">
        <thead>
          <tr>
            <th>Instance set</th>
            <th class="num">Results in both</th>
            <th class="num" title="In at least one value except the CPU time">Changed</th>
            <th class="num">Distance shorter</th>
            <th class="num">Distance longer</th>
            <th class="num">Fail now</th>
            <th class="num">Work now</th>
          </tr>
        </thead>
        <tbody>
          ${loaded.map(([before, after], index) => {
            const rows = comparePipelines(before, after, "total_distance");
            const sum = key => rows.reduce((total, row) => total + row[key], 0);
            return `
            <tr class="clickable-row ${sets[index] === selected ? "is-selected" : ""}" data-set="${esc(sets[index])}">
              <td class="instance-name">${esc(sets[index])}</td>
              <td class="num">${fmt(sum("instances"))}</td>
              <td class="num">${fmt(countChangedResults(before, after, comparableMetrics(before, after)))}</td>
              <td class="num">${count(sum("better"), "better")}</td>
              <td class="num">${count(sum("worse"), "worse")}</td>
              <td class="num">${count(sum("fails"), "failed")}</td>
              <td class="num">${count(sum("fixed"), "better")}</td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>
    </div>`;
  document.querySelectorAll("#overviewTable .clickable-row").forEach(element => {
    element.addEventListener("click", () => {
      byId("instanceSet").value = element.dataset.set;
      update().catch(showError);
    });
  });
}

/* Controls */

function comparableMetrics(before, after) {
  // The CPU time differs in every run.
  return Object.keys(after.metrics).filter(metric => metric !== "total_cpu_time" && metric in before.metrics);
}

function instanceSets() {
  const sets = Object.keys(release.counts).sort();
  return baseRelease ? sets.filter(set => set in baseRelease.counts) : sets;
}

function renderTables() {
  if (base) {
    renderComparisonTable();
    renderComparisonDetail();
  } else {
    renderMainTable();
    renderDetailPanel();
  }
}

function render() {
  state.page = 1;
  state.detailPage = 1;
  byId("releaseHint").hidden = Boolean(base);
  byId("comparisonHint").hidden = !base;
  byId("onlyInOne").innerHTML = "";
  renderRelease();
  if (!base) renderSummaryCards();
  renderTables();
  saveUrl();
}

/* The address holds the selection, so a comparison can be shared. */
function saveUrl() {
  const parameters = new URLSearchParams({ release: release.version });
  if (baseRelease) parameters.set("compare", baseRelease.version);
  parameters.set("set", byId("instanceSet").value);
  parameters.set("metric", byId("metric").value);
  history.replaceState(null, "", `?${parameters}`);
}

function options(select, values, label = value => value, wanted = select.value) {
  select.innerHTML = values.map(value => `<option value="${esc(value)}">${esc(label(value))}</option>`).join("");
  if (values.includes(wanted)) select.value = wanted;
}

let updates = 0;

async function update(wanted = {}) {
  const current = ++updates;
  release = releases.find(({ version }) => version === byId("release").value);
  options(byId("compare"), ["", ...releases.map(({ version }) => version).filter(version => version !== release.version)],
    version => version || "—", wanted.compare);
  baseRelease = releases.find(({ version }) => version === byId("compare").value) ?? null;
  options(byId("instanceSet"), instanceSets(), undefined, wanted.set);

  const instanceSet = byId("instanceSet").value;
  const loaded = await Promise.all([release, baseRelease].map(run => run && loadInstanceSet(run.version, instanceSet)));
  if (current !== updates) return; // another selection was made while this one was loading
  [data, base] = loaded;

  state.pipeline = null;
  options(byId("metric"), base ? comparableMetrics(base, data) : Object.keys(data.metrics),
    metric => METRIC_LABELS[metric], wanted.metric);
  render();
  await renderOverview();
}

function showError(error) {
  console.error(error);
  document.querySelector("main").innerHTML = `<pre>${esc(error.stack || error)}</pre>`;
}

async function main() {
  ({ built, releases } = await loadJson("data/releases.json", Date.now()));
  const wanted = Object.fromEntries(new URLSearchParams(location.search));
  options(byId("release"), releases.map(({ version }) => version), undefined, wanted.release);
  for (const id of ["release", "compare", "instanceSet"]) {
    byId(id).addEventListener("change", () => update().catch(showError));
  }
  byId("metric").addEventListener("change", render);
  await update(wanted);
}

main().catch(showError);
