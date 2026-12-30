/* Calculations with the results of one instance set, as written by build_site_data.py. */

export const HIGHER_IS_BETTER = new Set(["on_time_rate"]);

// Smaller relative differences come from rounding.
const TOLERANCE = 1e-6;

export function mean(values) {
  const known = values.filter(value => value !== null);
  return known.length ? known.reduce((sum, value) => sum + value, 0) / known.length : null;
}

export function pipelineKey(stages) {
  return stages.join("|");
}

export function prepare(data) {
  data.errorOf = new Map(data.errors.map(([row, column, error]) => [`${row}|${column}`, error]));
  data.rowOf = new Map(data.pipelines.map((stages, row) => [pipelineKey(stages), row]));
  data.columnOf = new Map(data.instances.map((instance, column) => [instance, column]));
  return data;
}

export function bestPerInstance(data, metric) {
  const pick = HIGHER_IS_BETTER.has(metric) ? Math.max : Math.min;
  return data.instances.map((_, column) => {
    const values = data.metrics[metric].map(row => row[column]).filter(value => value !== null);
    return values.length ? pick(...values) : null;
  });
}

export function deviation(value, reference, metric) {
  if (value === null || reference === null) return null;
  const difference = HIGHER_IS_BETTER.has(metric) ? reference - value : value - reference;
  return difference === 0 ? 0 : difference / Math.max(Math.abs(reference), 1e-9) * 100;
}

/* Deviation from the published value in percent. Null without a published value of this metric. */
export function publishedDeviation(data, metric, row, column) {
  const published = data.published;
  if (!published || published.metric !== metric) return null;
  // A late solution is not feasible for the published problem, so its value says nothing.
  if (published.on_time_only && !(data.metrics.max_lateness[row][column] <= TOLERANCE)) return null;
  return deviation(data.metrics[metric][row][column], published.values[column], metric);
}

export function publishedSummary(data, metric, row) {
  const known = data.instances
    .map((_, column) => publishedDeviation(data, metric, row, column))
    .filter(value => value !== null);
  return { deviation: mean(known), instances: known.length };
}

export function pipelineRows(data, metric) {
  const best = bestPerInstance(data, metric);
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
      published: publishedSummary(data, metric, index),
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

/* Comparison of two releases */

/* "same", "better", "worse", "fails" (only the new one failed), "fixed" (only the old one failed),
   "failed" (both failed) or "none" (no value in one of them, for example without a due date). */
function changeKind(before, after, metric) {
  if (before.error && after.error) return "failed";
  if (after.error) return "fails";
  if (before.error) return "fixed";
  if (before.value === null || after.value === null) return before.value === after.value ? "same" : "none";
  const difference = after.value - before.value;
  if (Math.abs(difference) <= TOLERANCE * Math.max(1, Math.abs(before.value))) return "same";
  return (difference < 0) !== HIGHER_IS_BETTER.has(metric) ? "better" : "worse";
}

function cell(data, metric, row, column) {
  return {
    value: data.metrics[metric]?.[row][column] ?? null,
    error: data.errorOf.get(`${row}|${column}`),
    published: data.metrics[metric] ? publishedDeviation(data, metric, row, column) : null,
  };
}

/* All results of a pipeline that both releases have, in the order of the instances. */
export function compareInstances(before, after, metric, key) {
  const oldRow = before.rowOf.get(key);
  const newRow = after.rowOf.get(key);
  return after.instances.filter(instance => before.columnOf.has(instance)).map(instance => {
    const old = cell(before, metric, oldRow, before.columnOf.get(instance));
    const current = cell(after, metric, newRow, after.columnOf.get(instance));
    const both = old.value !== null && current.value !== null;
    const kind = changeKind(old, current, metric);
    const difference = !both ? null : kind === "same" ? 0 : current.value - old.value;
    return {
      instance,
      before: old,
      after: current,
      kind,
      difference,
      // No percentage of 0, for example if an order was on time before.
      percent: difference === 0 ? 0 : !both || old.value === 0 ? null : difference / Math.abs(old.value) * 100,
    };
  });
}

export function countKinds(rows) {
  const count = { better: 0, worse: 0, fails: 0, fixed: 0, failed: 0, same: 0, none: 0 };
  for (const row of rows) count[row.kind] += 1;
  count.changed = rows.length - count.same - count.failed;
  return count;
}

/* One row per pipeline of both releases, largest change first. The means only cover instances with both values. */
export function comparePipelines(before, after, metric) {
  const rows = after.pipelines.filter(stages => before.rowOf.has(pipelineKey(stages))).map(stages => {
    const key = pipelineKey(stages);
    const instances = compareInstances(before, after, metric, key);
    const both = instances.filter(row => row.difference !== null);
    const publishedBoth = both.filter(row => row.before.published !== null && row.after.published !== null);
    return {
      key,
      stages,
      instances: instances.length,
      ...countKinds(instances),
      before: mean(both.map(row => row.before.value)),
      after: mean(both.map(row => row.after.value)),
      percent: mean(both.map(row => row.percent)),
      publishedBefore: mean(publishedBoth.map(row => row.before.published)),
      publishedAfter: mean(publishedBoth.map(row => row.after.published)),
      publishedInstances: publishedBoth.length,
    };
  });
  rows.sort((a, b) =>
    (b.fails + b.fixed) - (a.fails + a.fixed)
    || Math.abs(b.percent ?? 0) - Math.abs(a.percent ?? 0)
    || b.changed - a.changed
    || a.key.localeCompare(b.key)
  );
  return rows;
}

/* Pipelines or instances that only one release has. They cannot be compared. */
export function onlyInOne(before, after) {
  const missing = (keys, map) => [...keys].filter(key => !map.has(key));
  return {
    pipelinesBefore: missing(before.rowOf.keys(), after.rowOf),
    pipelinesAfter: missing(after.rowOf.keys(), before.rowOf),
    instances: missing(before.columnOf.keys(), after.columnOf).length
      + missing(after.columnOf.keys(), before.columnOf).length,
  };
}

/* Number of results of an instance set where one of the metrics changed. */
export function countChangedResults(before, after, metrics) {
  let changed = 0;
  for (const stages of after.pipelines) {
    const key = pipelineKey(stages);
    if (!before.rowOf.has(key)) continue;
    const perMetric = metrics.map(metric => compareInstances(before, after, metric, key));
    perMetric[0]?.forEach((_, index) => {
      if (perMetric.some(rows => !["same", "failed"].includes(rows[index].kind))) changed += 1;
    });
  }
  return changed;
}
