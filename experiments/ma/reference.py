"""Validate and re-evaluate the authors' released route records.

The MAT records omit pick quantities. Stock validity therefore means a
feasible allocation exists, not that the authors used that allocation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.io import loadmat
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ware_ops_pipes.data_loaders.ma.loader import MaCase


@dataclass(frozen=True)
class PublishedBatch:
    orders: tuple[int, ...]
    picker: int
    sequence: int
    route: tuple[int, ...]


def read_solution(path: Path) -> tuple[PublishedBatch, ...]:
    records = loadmat(path, squeeze_me=True,
                      struct_as_record=False)["optimal_solution"]
    result = []
    for record in np.atleast_1d(records):
        if "batch_order" not in record._fieldnames:
            raise ValueError(f"missing batch membership in {path}")
        result.append(PublishedBatch(
            tuple(int(x) for x in np.asarray(record.batch_order).reshape(-1)),
            int(record.picker), int(record.sequence),
            tuple(int(x) for x in np.asarray(record.path).reshape(-1)),
        ))
    return tuple(result)


def _stock_allocation_exists(case: MaCase, batches: tuple[PublishedBatch, ...]) -> bool:
    """Prove integer pick quantities exist, with a pick at each route stop."""
    demands = [Counter() for _ in batches]
    for batch_id, batch in enumerate(batches):
        for order_id in batch.orders:
            demands[batch_id].update(case.orders[order_id - 1])
    variables = [(batch_id, location, sku)
                 for batch_id, batch in enumerate(batches)
                 for location in batch.route[1:-1]
                 for sku in demands[batch_id]
                 if case.stock[location - 1].get(sku, 0)]
    constraints = ([("demand", b, sku) for b, demand in enumerate(demands)
                    for sku in demand]
                   + [("stock", loc, sku) for loc, contents in enumerate(case.stock, 1)
                      for sku in contents]
                   + [("visit", b, loc) for b, batch in enumerate(batches)
                      for loc in batch.route[1:-1]])
    if not variables:
        return False
    rows = {key: i for i, key in enumerate(constraints)}
    matrix = lil_matrix((len(constraints), len(variables)))
    upper = np.empty(len(variables))
    for column, (batch_id, location, sku) in enumerate(variables):
        matrix[rows["demand", batch_id, sku], column] = 1
        matrix[rows["stock", location, sku], column] = 1
        matrix[rows["visit", batch_id, location], column] = 1
        upper[column] = min(demands[batch_id][sku], case.stock[location - 1][sku])
    lower_bound, upper_bound = [], []
    for kind, a, b in constraints:
        if kind == "demand":
            lower_bound.append(demands[a][b])
            upper_bound.append(demands[a][b])
        elif kind == "stock":
            lower_bound.append(0)
            upper_bound.append(case.stock[a - 1][b])
        else:
            lower_bound.append(1)
            upper_bound.append(np.inf)
    result = milp(np.zeros(len(variables)), integrality=np.ones(len(variables)),
                  bounds=Bounds(0, upper), constraints=LinearConstraint(
                      matrix.tocsr(), lower_bound, upper_bound))
    if result.status not in (0, 2):
        raise RuntimeError(f"stock allocation solver status {result.status}: {result.message}")
    return result.status == 0


def _demand_can_be_picked(case: MaCase, batches: tuple[PublishedBatch, ...]) -> bool:
    """Fast per-SKU flow check, without the positive-pick route requirement."""
    for sku in {sku for order in case.orders for sku in order}:
        graph = nx.DiGraph()
        total = 0
        for batch_id, batch in enumerate(batches):
            demand = sum(case.orders[o - 1].get(sku, 0) for o in batch.orders)
            if not demand:
                continue
            total += demand
            graph.add_edge("source", ("batch", batch_id), capacity=demand)
            for location in batch.route[1:-1]:
                if case.stock[location - 1].get(sku, 0):
                    graph.add_edge(("batch", batch_id), ("location", location),
                                   capacity=demand)
        for location, contents in enumerate(case.stock, start=1):
            if contents.get(sku, 0):
                graph.add_edge(("location", location), "sink",
                               capacity=contents[sku])
        if total and (not graph.has_node("sink") or
                      nx.maximum_flow_value(graph, "source", "sink") < total):
            return False
    return True


def evaluate(case: MaCase, batches: tuple[PublishedBatch, ...], *,
             batch_count: int, cart_capacity: int,
             profiles: tuple[tuple[float, float], ...], setup: float) -> dict:
    """Return validity and KPIs under an explicit assumed picker profile."""
    errors = []
    depot = len(case.stock) + 1
    if len(batches) != batch_count:
        errors.append("batch count")
    if Counter(o for b in batches for o in b.orders) != Counter(
            range(1, len(case.orders) + 1)):
        errors.append("order coverage")
    for batch in batches:
        if not batch.orders or len(batch.orders) > cart_capacity:
            errors.append("cart capacity")
        if not 1 <= batch.picker <= len(profiles):
            errors.append("picker id")
        if (len(batch.route) < 3 or batch.route[0] != depot or
                batch.route[-1] != depot or
                any(not 1 <= loc <= len(case.stock) for loc in batch.route[1:-1]) or
                len(set(batch.route[1:-1])) != len(batch.route[1:-1])):
            errors.append("depot route or repeated location")
    for picker in range(1, len(profiles) + 1):
        positions = sorted(b.sequence for b in batches if b.picker == picker)
        if positions != list(range(1, len(positions) + 1)):
            errors.append("picker sequence")
    if errors:
        return {"valid": False, "errors": sorted(set(errors))}
    if not _demand_can_be_picked(case, batches):
        return {"valid": False, "errors": ["visited stock cannot meet batch demand"]}
    if not _stock_allocation_exists(case, batches):
        return {"valid": False, "errors": ["route includes a stop with no feasible positive pick"]}

    clocks = defaultdict(float)
    total_time = total_distance = total_tardiness = 0.0
    on_time = 0
    per_picker = defaultdict(float)
    for batch in sorted(batches, key=lambda b: (b.picker, b.sequence)):
        speed, seconds_per_unit = profiles[batch.picker - 1]
        distance = sum(case.distances[a - 1, b - 1]
                       for a, b in zip(batch.route, batch.route[1:]))
        units = sum(sum(case.orders[o - 1].values()) for o in batch.orders)
        duration = setup + distance / speed + units * seconds_per_unit
        clocks[batch.picker] += duration
        per_picker[batch.picker] += duration
        total_distance += distance
        total_time += duration
        for order_id in batch.orders:
            late = clocks[batch.picker] - case.due_dates[order_id - 1]
            total_tardiness += max(0.0, late)
            on_time += late <= 0
    makespan = max(clocks.values(), default=0.0)
    return {
        "valid": True, "errors": [], "allocation": "exists; quantities unpublished",
        "total_distance": float(total_distance), "total_time": float(total_time),
        "makespan": float(makespan), "total_tardiness": float(total_tardiness),
        "comprehensive": float(total_time + makespan + total_tardiness),
        "avg_tardiness": float(total_tardiness / len(case.orders)),
        "on_time_rate": float(100 * on_time / len(case.orders)),
        "picker_work_time": {picker: float(time) for picker, time in per_picker.items()},
    }
