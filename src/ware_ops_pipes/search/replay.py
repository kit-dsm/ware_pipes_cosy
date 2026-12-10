"""Replay searches on recorded benchmark results (the release Parquet table).

The table is an observation oracle: for every instance the candidates are the
strategies recorded for it, with their objective value and CPU time. Trees
are rebuilt from the recorded stage task classes with the same builder live
search uses, so candidate keys (``str(tree)``) match between replay, live
search and :class:`~ware_ops_pipes.search.priors.History`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd
from cosy.core.tree import Tree

from .priors import History

STAGES = ("item_assignment", "batching", "routing", "scheduling")
DUPLICATE_POLICIES = ("mean", "drop-instance")
FEATURE_COLUMNS = ("n_orders", "n_order_lines", "n_pick_locations", "n_aisles",
                   "n_blocks", "n_resources")


@dataclass(frozen=True)
class Candidate:
    strategy: str
    value: float
    stage_classes: tuple[str, ...]
    cost: float | None = field(default=None, compare=False)


@lru_cache(maxsize=1)
def component_classes() -> dict[str, type]:
    """Map recorded ``<stage>_task_class`` names to CoSy component classes."""
    from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards

    from ware_ops_pipes.pipelines.component_registry import build_component_registry
    from ware_ops_pipes.pipelines.templates import SingleOrderBatching

    registry = build_component_registry(load_packaged_algo_cards())
    components = {component.__name__: component for component in registry.values()}
    components[SingleOrderBatching.__name__] = SingleOrderBatching
    return components


@lru_cache(maxsize=None)
def _tree_for(stage_classes: tuple[str, ...]) -> Tree[str]:
    from ware_ops_pipes.pipelines.pipeline_tree import stage_chain_to_tree

    components = component_classes()
    stages = [components.get(name) or type(name, (), {}) for name in stage_classes if name]
    if not stages:
        raise ValueError(f"No task classes in {stage_classes!r}")
    return stage_chain_to_tree(stages)


def pipeline_tree(candidate: Candidate) -> Tree[str]:
    """The tree live search would build for this candidate.

    Task classes no longer in the registry (older releases) fall back to a
    bare class of that name, i.e. a node labelled by the task class.
    """
    return _tree_for(candidate.stage_classes)


def candidate_key(candidate: Candidate) -> str:
    return str(pipeline_tree(candidate))


@dataclass
class InstanceCandidates:
    candidates: dict[str, list[Candidate]]
    features: dict[str, dict[str, float]]
    excluded: set[str]


def candidate_sets(frame: pd.DataFrame, instance_set: str, metric: str,
                   ia_fingerprint: str | None = None, duplicates: str = "mean",
                   cost: str | None = "total_cpu_time") -> InstanceCandidates:
    """Candidates per instance of one set.

    A strategy can have several recorded values for one instance, e.g.
    stochastic batchers re-run under a newer implementation. ``"mean"`` scores
    it by its mean value; ``"drop-instance"`` removes every instance with such
    a conflict.
    """
    if duplicates not in DUPLICATE_POLICIES:
        raise ValueError(f"duplicates must be one of {DUPLICATE_POLICIES}")
    selected = frame.loc[frame["instance_set"].eq(instance_set)].copy()
    if ia_fingerprint is not None:
        selected = selected.loc[selected["item_assignment_algo_fingerprint"].eq(ia_fingerprint)]
    if selected.empty:
        raise ValueError(f"No results for instance set {instance_set!r}")
    selected[metric] = pd.to_numeric(selected[metric], errors="coerce")
    selected = selected.loc[selected[metric].map(math.isfinite)]
    selected = selected.dropna(subset=["instance_name", "strategy"])
    has_cost = cost is not None and cost in selected
    if has_cost:
        selected[cost] = pd.to_numeric(selected[cost], errors="coerce")

    keys = ["instance_name", "strategy"]
    groups = selected.groupby(keys, sort=True)[metric]
    spread = groups.transform("max") - groups.transform("min")
    excluded = set()
    if duplicates == "drop-instance":
        excluded = set(selected.loc[spread.abs() > 1e-9, "instance_name"])
        selected = selected.loc[~selected["instance_name"].isin(excluded)]
    else:
        selected[metric] = selected.groupby(keys)[metric].transform("mean")
    if has_cost:
        selected[cost] = selected.groupby(keys)[cost].transform("mean")
    selected = selected.sort_values([*keys, "pipeline_chain_fingerprint"]).drop_duplicates(keys)

    by_instance, features = {}, {}
    for name, rows in selected.groupby("instance_name", sort=True):
        candidates = []
        for _, row in rows.iterrows():
            classes = tuple("" if pd.isna(row.get(f"{stage}_task_class"))
                            else str(row[f"{stage}_task_class"]) for stage in STAGES)
            if any(classes):
                value = float(row[cost]) if has_cost else math.nan
                candidates.append(Candidate(str(row["strategy"]), float(row[metric]),
                                            classes, value if math.isfinite(value) else None))
        if candidates:
            by_instance[name] = candidates
            first = rows.iloc[0]
            features[name] = {column: float(first[column]) for column in FEATURE_COLUMNS
                              if column in rows and pd.notna(first[column])}
    return InstanceCandidates(by_instance, features, excluded)


def history_from_candidates(sets: dict[str, InstanceCandidates],
                            direction: str = "min") -> History:
    """History over all instances of the given sets, ids ``"<set>|<instance>"``."""
    records, features, groups = [], {}, {}
    for set_name, data in sets.items():
        for name, candidates in data.candidates.items():
            instance = instance_id(set_name, name)
            groups[instance] = set_name
            features[instance] = data.features.get(name, {})
            records.extend((instance, candidate_key(candidate), candidate.value, candidate.cost)
                           for candidate in candidates)
    return History(records, direction, features, groups)


def instance_id(instance_set: str, instance_name: str) -> str:
    return f"{instance_set}|{instance_name}"


class ReplayEvaluator:
    """Reads a candidate's recorded value and CPU time."""

    def evaluate(self, candidate: Candidate) -> float:
        return candidate.value

    def evaluate_many(self, candidates) -> list[float]:
        return [candidate.value for candidate in candidates]

    def cost(self, candidate: Candidate) -> float | None:
        return candidate.cost
