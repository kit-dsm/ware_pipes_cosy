"""Objective values read from warehouse pipeline summaries."""

import math
from typing import Any, Protocol

from ware_ops_pipes.pipelines.io_helpers import load_json


class Metric(Protocol):
    name: str
    direction: str

    def compute(self, summary: dict) -> float: ...


class DistanceMetric:
    name = "distance"
    direction = "min"

    def compute(self, summary: dict) -> float:
        return float(summary["tours_summary"]["total_distance"])


class MakespanMetric:
    name = "makespan"
    direction = "min"

    def compute(self, summary: dict) -> float:
        return float(summary.get("makespan", math.inf))


class TardinessMetric:
    name = "tardiness"
    direction = "min"

    def compute(self, summary: dict) -> float:
        return float(summary.get("avg_tardiness", math.inf))


class PickingTimeMetric:
    """Total time pickers spend on all batches: setup, travel and picking."""
    name = "picking_time"
    direction = "min"

    def compute(self, summary: dict) -> float:
        return float(summary.get("total_picking_time", math.inf))


class ComprehensiveMetric:
    """Total picking time + makespan + total tardiness (Ma et al., EJOR 2026)."""
    name = "comprehensive"
    direction = "min"

    def compute(self, summary: dict) -> float:
        return float(summary.get("comprehensive", math.inf))


OBJECTIVE_TO_METRIC = {
    "distance": DistanceMetric,
    "makespan": MakespanMetric,
    "completion_time": MakespanMetric,
    "tardiness": TardinessMetric,
    "picking_time": PickingTimeMetric,
    "comprehensive": ComprehensiveMetric,
}


def metric_for(data_card: Any) -> Metric:
    objective = (data_card["objective"] if isinstance(data_card, dict)
                 else data_card.objective)
    try:
        return OBJECTIVE_TO_METRIC[objective]()
    except KeyError as error:
        raise ValueError(f"No metric registered for objective {objective!r}") from error


class SummaryValueReader:
    def __init__(self, metric: Metric):
        self.metric = metric

    def __call__(self, pipeline) -> float:
        return self.metric.compute(load_json(pipeline.output()["summary"].path))
