// Calculations of the website. Run with: node --test tests/results.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import {
  compareInstances, comparePipelines, countChangedResults, countKinds, onlyInOne, pipelineRows, prepare,
  publishedDeviation,
} from "../experiments/evaluation/website/site/results.js";

const A = ["", "Fifo", "SShape", ""];
const B = ["", "Fifo", "Midpoint", ""];

function results(pipelines, instances, distances, { errors = [], published = null, metrics = {} } = {}) {
  return prepare({
    pipelines, instances, errors, published,
    metrics: { total_distance: distances, total_cpu_time: distances.map(row => row.map(() => 1)), ...metrics },
  });
}

test("shows which results changed and by how much", () => {
  const before = results([A, B], ["i1", "i2", "i3"], [[100, 200, 50], [100, 100, 100]]);
  const after = results([A, B], ["i1", "i2", "i3"], [[100, 200, 50], [90, 120, 100.00000001]]);

  const [first, second] = comparePipelines(before, after, "total_distance");
  assert.deepEqual(first.stages, B);
  assert.equal(first.changed, 2);
  assert.equal(first.better, 1);
  assert.equal(first.worse, 1);
  assert.ok(Math.abs(first.percent - 10 / 3) < 1e-9);
  assert.equal(second.changed, 0);
  assert.deepEqual(compareInstances(before, after, "total_distance", B.join("|")).map(row => row.difference), [-10, 20, 0]);
  assert.equal(countChangedResults(before, after, ["total_distance"]), 2);
});

test("matches pipelines and instances by name", () => {
  const before = results([A, B], ["i1", "i2"], [[1, 2], [3, 4]]);
  const after = results([B], ["i2", "i1", "i4"], [[4, 3, 9]]);
  const [row] = comparePipelines(before, after, "total_distance");
  assert.equal(row.instances, 2);
  assert.equal(row.changed, 0);
  assert.deepEqual(onlyInOne(before, after), { pipelinesBefore: [A.join("|")], pipelinesAfter: [], instances: 1 });
});

test("a failed pipeline is a change and never 0", () => {
  const before = results([A], ["i1", "i2", "i3"], [[100, null, null]], { errors: [[0, 1, "x"], [0, 2, "x"]] });
  const after = results([A], ["i1", "i2", "i3"], [[null, 80, null]], { errors: [[0, 0, "y"], [0, 2, "y"]] });
  const rows = compareInstances(before, after, "total_distance", A.join("|"));
  assert.deepEqual(rows.map(row => row.kind), ["fails", "fixed", "failed"]);
  assert.deepEqual(rows.map(row => row.difference), [null, null, null]);
  assert.equal(countKinds(rows).changed, 2);
  const [row] = comparePipelines(before, after, "total_distance");
  assert.deepEqual([row.before, row.after, row.percent], [null, null, null]);
});

test("a higher on-time rate is better, and there is no percentage of 0", () => {
  const before = results([A], ["i1", "i2"], [[1, 1]], { metrics: { on_time_rate: [[50, 100]], max_tardiness: [[0, 4]] } });
  const after = results([A], ["i1", "i2"], [[1, 1]], { metrics: { on_time_rate: [[75, 50]], max_tardiness: [[5, 2]] } });
  assert.deepEqual(compareInstances(before, after, "on_time_rate", A.join("|")).map(row => row.kind), ["better", "worse"]);
  assert.deepEqual(compareInstances(before, after, "max_tardiness", A.join("|")).map(row => row.percent), [null, -50]);
});

test("deviation from published values", () => {
  const published = {
    metric: "total_distance", on_time_only: false, source: "S", values: [100, null, 50], optimal: [true, false, true],
  };
  const data = results([A], ["i1", "i2", "i3"], [[110, 7, null]], { published, errors: [[0, 2, "x"]] });
  assert.equal(publishedDeviation(data, "total_cpu_time", 0, 0), null);
  assert.deepEqual(pipelineRows(data, "total_distance")[0].published, { deviation: 10, instances: 1 });
});

test("a late solution is not compared with a published value for solutions on time", () => {
  const published = {
    metric: "total_picking_time", on_time_only: true, source: "S", values: [100, 100], optimal: [true, true],
  };
  const data = results([A], ["i1", "i2"], [[1, 1]], {
    published, metrics: { total_picking_time: [[120, 80]], max_lateness: [[-3, 12]] },
  });
  assert.equal(publishedDeviation(data, "total_picking_time", 0, 0), 20);
  assert.equal(publishedDeviation(data, "total_picking_time", 0, 1), null);
});
