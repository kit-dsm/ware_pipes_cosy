"""The authors' released solutions of the Ma et al. instances, as schedules.

Each instance folder holds ``k_optimal_solution.mat`` for ``k = 1..4``, the
best solution found for total picking time, makespan, tardiness and their
sum. A record lists per batch its orders, picker, position in that picker's
sequence and route; it omits how many units each visited location supplies.
:func:`released_schedule` finds such quantities, if they exist, and returns
the solution as the ``ScheduledJob`` list a scheduling pipeline produces, so
both are scored by :func:`ware_ops_pipes.ranking.objectives.schedule_objectives`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.io import loadmat

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, Job, PickPosition, Route, ScheduledJob, WarehouseOrder,
)
from ware_ops_algos.algorithms.scheduling.scheduling import _processing_time
from ware_ops_algos.domain_models.base_domain import BaseWarehouseDomain

from ware_ops_pipes.data_loaders.base_data_loader import DataLoader
from ware_ops_pipes.data_loaders.ma.ma_loader import MaInstance, location_node

OBJECTIVES = {1: "total_picking_time", 2: "makespan", 3: "total_tardiness", 4: "comprehensive"}


@dataclass(frozen=True)
class ReleasedBatch:
    orders: tuple[int, ...]
    picker: int
    sequence: int
    route: tuple[int, ...]      # archive location ids; the depot is L + 1


def _ids(value) -> tuple[int, ...]:
    return tuple(int(item) for item in np.atleast_1d(value).reshape(-1))


class MaResultsLoader(DataLoader):
    def load(self, instance_path: str | Path) -> dict[str, tuple[ReleasedBatch, ...] | None]:
        """Released solution per objective; ``None`` if it lacks batch membership."""
        folder = Path(instance_path)
        folder = folder if folder.is_absolute() else self.data_dir / folder
        solutions = {}
        for k, objective in OBJECTIVES.items():
            raw = loadmat(folder / f"{k}_optimal_solution.mat", squeeze_me=True,
                          struct_as_record=False)["optimal_solution"]
            records = np.atleast_1d(raw)
            if any("batch_order" not in record._fieldnames for record in records):
                solutions[objective] = None
                continue
            solutions[objective] = tuple(
                ReleasedBatch(_ids(r.batch_order), int(r.picker), int(r.sequence), _ids(r.path))
                for r in records)
        return solutions


def released_schedule(batches: tuple[ReleasedBatch, ...], instance: MaInstance,
                      domain: BaseWarehouseDomain) -> list[ScheduledJob]:
    """Check a released solution against the instance and return its schedule.

    Raises ``ValueError`` if batches, pickers, positions or routes are invalid,
    or if no allocation of the finite stock at the visited locations covers
    every batch.
    """
    depot = len(instance.stock) + 1
    if len(batches) != instance.batch_count:
        raise ValueError(f"{len(batches)} batches, {instance.batch_count} prescribed")
    if Counter(o for b in batches for o in b.orders) != Counter(range(1, len(instance.orders) + 1)):
        raise ValueError("Orders must each be in exactly one batch")
    if any(len(b.orders) > instance.cart_capacity for b in batches):
        raise ValueError("A batch exceeds the cart capacity")
    if any(not 1 <= b.picker <= instance.picker_count for b in batches):
        raise ValueError("A batch has an unknown picker")
    for picker in range(1, instance.picker_count + 1):
        positions = sorted(b.sequence for b in batches if b.picker == picker)
        if positions != list(range(1, len(positions) + 1)):
            raise ValueError(f"Picker {picker} has positions {positions}")
    for b in batches:
        if (len(b.route) < 2 or b.route[0] != depot or b.route[-1] != depot
                or depot in b.route[1:-1] or not all(1 <= i <= depot for i in b.route)):
            raise ValueError(f"Route {b.route} must run from the depot to the depot")

    picks = _allocate(batches, instance)
    pickers = {picker.id: picker for picker in domain.resources.resources}
    due = dict(enumerate(instance.due_dates, start=1))
    scheduled = []
    for picker_id in sorted(pickers):
        clock = 0.0
        picker = pickers[picker_id]
        for index, b in sorted(((i, b) for i, b in enumerate(batches) if b.picker == picker_id),
                               key=lambda item: item[1].sequence):
            batch = BatchObject(index, [
                WarehouseOrder(order_id=o, due_date=due[o], order_date=0.0,
                               pick_positions=tuple(picks[index][o])) for o in b.orders])
            route = Route(
                distance=float(sum(instance.distances[i - 1, j - 1]
                                   for i, j in zip(b.route, b.route[1:]))),
                item_sequence=[location_node(i, instance.n_faces) for i in b.route[1:-1]],
                batch=batch)
            processing = _processing_time(route, picker)
            job = Job(job_id=index, processing_time=processing, release_time=0.0,
                      due_date=batch.earliest_due_date, n_picks=len(route.item_sequence),
                      route=route, batch=batch)
            end = clock + picker.tour_setup_time + processing
            scheduled.append(ScheduledJob(job=job, picker_id=picker_id,
                                          start_time=clock, end_time=end))
            clock = end
    return scheduled


def _allocate(batches, instance: MaInstance) -> dict[int, dict[int, list[PickPosition]]]:
    """Per batch and order, pick positions drawn from the batch's visited
    locations without exceeding any location's stock (one max flow per SKU)."""
    picks = {index: {o: [] for o in b.orders} for index, b in enumerate(batches)}
    skus = {sku for order in instance.orders for sku in order}
    for sku in sorted(skus):
        graph = nx.DiGraph()
        demand = 0
        for index, b in enumerate(batches):
            units = sum(instance.orders[o - 1].get(sku, 0) for o in b.orders)
            if not units:
                continue
            demand += units
            graph.add_edge("source", ("batch", index), capacity=units)
            for location in set(b.route[1:-1]):
                if instance.stock[location - 1].get(sku, 0):
                    graph.add_edge(("batch", index), ("location", location), capacity=units)
        for location, shelf in enumerate(instance.stock, start=1):
            if shelf.get(sku, 0) and graph.has_node(("location", location)):
                graph.add_edge(("location", location), "sink", capacity=shelf[sku])
        if not demand:
            continue
        if not graph.has_node("sink"):
            raise ValueError(f"No visited location stocks SKU {sku}")
        value, flow = nx.maximum_flow(graph, "source", "sink")
        if value < demand:
            raise ValueError(f"Visited locations cannot supply SKU {sku}")
        for index, b in enumerate(batches):
            supply = [(node[1], units) for node, units in flow.get(("batch", index), {}).items()
                      if units > 0]
            for o in b.orders:
                need = instance.orders[o - 1].get(sku, 0)
                while need:
                    location, units = supply.pop()
                    take = min(need, units)
                    picks[index][o].append(PickPosition(
                        order_number=o, article_id=sku, amount=instance.orders[o - 1][sku],
                        pick_node=location_node(location, instance.n_faces), in_store=take))
                    need -= take
                    if units > take:
                        supply.append((location, units - take))
    return picks
