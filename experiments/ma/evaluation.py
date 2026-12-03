"""Ma feasibility checks over completed CoSy pipeline stage artifacts."""

from __future__ import annotations

from collections import Counter, defaultdict

from ware_ops_pipes.pipelines.io_helpers import load_pickle
from ware_ops_pipes.ranking.ranking import RankingEvaluator


class MaRankingEvaluator(RankingEvaluator):
    def __init__(self, *, domain, batch_count: int, **kwargs):
        super().__init__(**kwargs)
        self.domain = domain
        self.batch_count = batch_count

    def evaluate_summary(self, summary: dict) -> float:
        paths = {p["stage"]: p["target_path"]
                 for p in summary.get("provenance", ())}
        required = {"item_assignment", "batching", "routing", "scheduling"}
        if not required <= paths.keys():
            raise ValueError("Ma comparison requires all four pipeline stages")
        assignment = load_pickle(paths["item_assignment"])
        batching = load_pickle(paths["batching"])
        routing = load_pickle(paths["routing"])
        scheduling = load_pickle(paths["scheduling"])
        batches = batching.batches
        if len(batches) != self.batch_count:
            raise ValueError("wrong batch count")

        expected = {o.order_id: o for o in self.domain.orders.orders}
        counts = Counter(o.order_id for b in batches for o in b.orders)
        if counts != Counter(expected.keys()):
            raise ValueError("orders are missing or duplicated")
        capacity = self.domain.resources.resources[0].pick_cart.capacities[0]
        if any(not b.orders or len(b.orders) > capacity for b in batches):
            raise ValueError("cart order capacity exceeded")

        assigned = {o.order_id: o for o in assignment.resolved_orders}
        if set(assigned) != set(expected):
            raise ValueError("item assignment does not cover orders")
        for batch in batches:
            for order in batch.orders:
                if Counter(order.pick_positions) != Counter(
                        assigned[order.order_id].pick_positions):
                    raise ValueError("batch changed assigned pick quantities")
        stock = defaultdict(float)
        for loc in self.domain.storage.locations:
            stock[(loc.x, loc.y, loc.article_id)] += loc.amount
        used = defaultdict(float)
        for order_id, source in expected.items():
            demand = defaultdict(float)
            picked = defaultdict(float)
            for position in source.order_positions:
                demand[position.article_id] += position.amount
            for position in assigned[order_id].pick_positions:
                if position.in_store <= 0:
                    raise ValueError("nonpositive pick quantity")
                picked[position.article_id] += position.in_store
                used[(*position.pick_node, position.article_id)] += position.in_store
            if dict(picked) != dict(demand):
                raise ValueError("item assignment does not meet demand")
        if any(quantity > stock[key] for key, quantity in used.items()):
            raise ValueError("location stock reused")

        routes = [x.route for x in routing]
        if len(routes) != len(batches):
            raise ValueError("routing does not cover batches")
        for route, batch in zip(routes, batches):
            if route.batch is None or route.batch.order_numbers != batch.order_numbers:
                raise ValueError("route and batch disagree")
            # item_sequence is per pick position; consecutive positions at
            # one location represent a single physical visit.
            visited = tuple(node for i, node in enumerate(route.item_sequence)
                            if i == 0 or node != route.item_sequence[i - 1])
            needed = {p.pick_node for p in batch.pick_positions}
            if len(visited) != len(set(visited)) or set(visited) != needed:
                raise ValueError("route must visit each picked location exactly once")

        jobs = scheduling.jobs
        if Counter(r.batch.order_numbers for r in routes) != Counter(
                j.job.route.batch.order_numbers for j in jobs):
            raise ValueError("schedule does not cover routes")
        picker_ids = {p.id for p in self.domain.resources.resources}
        clocks = defaultdict(float)
        for job in sorted(jobs, key=lambda x: (x.picker_id, x.start_time)):
            if job.picker_id not in picker_ids or job.start_time < clocks[job.picker_id]:
                raise ValueError("invalid or overlapping picker assignment")
            if job.end_time < job.start_time:
                raise ValueError("negative job duration")
            picker = next(p for p in self.domain.resources.resources
                          if p.id == job.picker_id)
            expected_duration = (picker.tour_setup_time
                                 + job.job.route.distance / picker.speed
                                 + picker.time_per_pick * sum(
                                     p.in_store for p in job.job.route.batch.pick_positions))
            if abs(job.end_time - job.start_time - expected_duration) > 1e-6:
                raise ValueError("scheduled duration disagrees with picker and picks")
            clocks[job.picker_id] = job.end_time

        total_time = sum(j.end_time - j.start_time for j in jobs)
        makespan = max((j.end_time for j in jobs), default=0.0)
        tardiness = sum(max(0.0, j.end_time - expected[order_id].due_date)
                        for j in jobs for order_id in j.job.order_numbers)
        return total_time + makespan + tardiness
