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

const HIGHER_IS_BETTER = new Set(["on_time_rate"]);
const STAGE_LABELS = ["Item assignment", "Batching", "Routing", "Scheduling"];

let releases = [];
let built = "";
let release = null;
let data = null;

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

function mean(values) {
  const known = values.filter(value => value !== null);
  return known.length ? known.reduce((sum, value) => sum + value, 0) / known.length : null;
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

async function loadInstanceSet(version, instanceSet) {
  const loaded = await loadJson(`data/${version}/${instanceSet}.json`, built);
  loaded.errorOf = new Map(loaded.errors.map(([row, column, error]) => [`${row}|${column}`, error]));
  return loaded;
}

function bestPerInstance(metric) {
  const pick = HIGHER_IS_BETTER.has(metric) ? Math.max : Math.min;
  return data.instances.map((_, column) => {
    const values = data.metrics[metric].map(row => row[column]).filter(value => value !== null);
    return values.length ? pick(...values) : null;
  });
}

function deviation(value, reference, metric) {
  if (value === null || reference === null) return null;
  const difference = HIGHER_IS_BETTER.has(metric) ? reference - value : value - reference;
  return difference === 0 ? 0 : difference / Math.max(Math.abs(reference), 1e-9) * 100;
}

function pipelineRows(metric) {
  const best = bestPerInstance(metric);
  const cpu = data.metrics.total_cpu_time;

  const rows = data.pipelines.map((stages, index) => {
    const values = data.metrics[metric][index];
    const deviations = values.map((value, column) => deviation(value, best[column], metric));
    return {
      index,
      stages,
      value: mean(values),
      deviation: mean(deviations),
      best: deviations.filter(value => value === 0).length,
      failed: data.instances.filter((_, column) => data.errorOf.has(`${index}|${column}`)).length,
      cpu: mean(cpu[index]),
    };
  });

  // The mean of a pipeline that failed for some instances leaves these out, so it gets no rank.
  rows.sort((a, b) =>
    a.failed - b.failed
    || (a.deviation ?? Infinity) - (b.deviation ?? Infinity)
    || b.best - a.best
    || (a.cpu ?? Infinity) - (b.cpu ?? Infinity)
  );

  let rank = 0;
  let last = null;
  for (const row of rows) {
    if (row.failed) continue;
    if (last === null || Math.abs(row.deviation - last) > 1e-9) rank += 1;
    last = row.deviation;
    row.rank = rank;
  }
  return rows;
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

function renderRelease() {
  byId("reportScope").textContent = `ware_ops_algos ${release.version}`;
  const link = (repository, commit) =>
    `<a href="https://github.com/kit-dsm/${repository}/commit/${esc(commit)}">${esc(commit.slice(0, 8))}</a>`;
  byId("releaseInfo").innerHTML = `
    Results of ware_ops_algos ${esc(release.version)} (${link("ware_ops_algos", release.ware_ops_algos)}),
    computed on ${esc(release.date)} with ware_pipes_cosy ${link("ware_pipes_cosy", release.ware_pipes_cosy)}.
    ${release.fresh ? "Everything was computed new." : "Unchanged parts and their times come from earlier runs."}`;
}

function renderSummaryCards() {
  byId("summaryCards").innerHTML = cards([
    ["Instances", fmt(data.instances.length)],
    ["Pipelines", fmt(data.pipelines.length)],
    ["Results", fmt(data.pipelines.length * data.instances.length - data.errors.length)],
    ["Failed", fmt(data.errors.length)],
  ]);
}

function renderMainTable() {
  const metric = byId("metric").value;
  const rows = pipelineRows(metric);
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
            <th class="num">Deviation [%]</th>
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
              <td class="num">${row.best} / ${n}</td>
              <td class="num">${row.failed ? `<span class="failed">${row.failed} / ${n}</span>` : "0"}</td>
              <td class="num">${fmt(row.cpu)}</td>
            </tr>`).join("")}
        </tbody>
      </table>
    </div>`;

  connectToolbar("ranking", "page", "pageSize", renderMainTable);
  document.querySelectorAll(".clickable-row").forEach(element => {
    element.addEventListener("click", () => {
      state.pipeline = Number(element.dataset.pipeline);
      state.detailPage = 1;
      renderMainTable();
      renderDetailPanel();
    });
  });
}

function renderDetailPanel() {
  const panel = byId("detailPanel");
  panel.hidden = state.pipeline === null;
  if (panel.hidden) return;

  const metric = byId("metric").value;
  const index = state.pipeline;
  const best = bestPerInstance(metric);
  const rows = data.instances.map((instance, column) => {
    const value = data.metrics[metric][index][column];
    return {
      instance,
      value,
      deviation: deviation(value, best[column], metric),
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
            <th class="num">Deviation [%]</th>
            <th class="num">CPU [s]</th>
          </tr>
        </thead>
        <tbody>
          ${rows.slice(start, start + state.detailPageSize).map(row => `
            <tr class="${row.deviation === 0 ? "is-best" : ""}">
              <td class="instance-name" title="${esc(row.instance)}">${esc(row.instance)}</td>
              <td class="num">${row.error ? failedCell(row.error) : fmt(row.value)}</td>
              <td class="num">${fmt(row.deviation)}</td>
              <td class="num">${fmt(row.cpu)}</td>
            </tr>${row.error ? `<tr class="error-row"><td colspan="4">${esc(row.error)}</td></tr>` : ""}`).join("")}
        </tbody>
      </table>
    </div>`;

  connectToolbar("detail", "detailPage", "detailPageSize", renderDetailPanel);
  byId("closeDetail").addEventListener("click", () => {
    state.pipeline = null;
    renderMainTable();
    renderDetailPanel();
  });
}

function render() {
  state.page = 1;
  state.detailPage = 1;
  renderRelease();
  renderSummaryCards();
  renderMainTable();
  renderDetailPanel();
}

function options(select, values, label = value => value) {
  const previous = select.value;
  select.innerHTML = values.map(value => `<option value="${esc(value)}">${esc(label(value))}</option>`).join("");
  if (values.includes(previous)) select.value = previous;
}

async function showInstanceSet() {
  data = await loadInstanceSet(release.version, byId("instanceSet").value);
  state.pipeline = null;
  options(byId("metric"), Object.keys(data.metrics), metric => METRIC_LABELS[metric]);
  render();
}

function showError(error) {
  console.error(error);
  document.querySelector("main").innerHTML = `<pre>${esc(error.stack || error)}</pre>`;
}

async function main() {
  ({ built, releases } = await loadJson("data/releases.json", Date.now()));
  release = releases[0];
  options(byId("instanceSet"), Object.keys(release.counts).sort());
  byId("instanceSet").addEventListener("change", () => showInstanceSet().catch(showError));
  byId("metric").addEventListener("change", render);
  await showInstanceSet();
}

main().catch(showError);
