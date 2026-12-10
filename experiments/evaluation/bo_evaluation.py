"""Compare finite-candidate BO with random search on released benchmark results.

The release Parquet table is an observation oracle: no Luigi tasks or local
summary files are required. For every instance the candidates are the
strategies recorded for it, and three policies are compared at each budget:

* ``bo``: :class:`BayesianSearch` with the same tree kernel and the same trees
  as live search (built by ``stage_chain_to_tree``);
* ``random``: the same initial design, then the remaining candidates in random
  order;
* ``static``: one evaluation of the strategy with the best mean rank on all
  *other* instances of the set (leave-one-instance-out). A search policy is
  only useful where it beats this.

Regret is reported both in metric units and relative to the instance optimum,
so that instances of different size can be averaged.

A strategy can have several recorded values for one instance, e.g. stochastic
batchers re-run under a newer implementation version. ``--duplicates mean``
(default) scores such a strategy by its mean value; ``drop-instance`` removes
every instance with such a conflict.
"""

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from cosy.core.tree import Tree
from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards

from ware_ops_pipes.execution.evaluator import ExistingResultEvaluator
from ware_ops_pipes.pipelines.component_registry import build_component_registry
from ware_ops_pipes.pipelines.pipeline_tree import stage_chain_to_tree
from ware_ops_pipes.pipelines.templates import SingleOrderBatching
from ware_ops_pipes.search.kernel import OrderedRootedSubtreeKernel
from ware_ops_pipes.search.search import BayesianSearch


STAGES = ("item_assignment", "batching", "routing", "scheduling")
DUPLICATE_POLICIES = ("mean", "drop-instance")


@dataclass(frozen=True)
class Candidate:
    strategy: str
    value: float
    stage_classes: tuple[str, ...]


def component_classes() -> dict[str, type]:
    """Map recorded ``<stage>_task_class`` names to CoSy component classes."""
    registry = build_component_registry(load_packaged_algo_cards())
    components = {component.__name__: component for component in registry.values()}
    components[SingleOrderBatching.__name__] = SingleOrderBatching
    return components


def pipeline_tree(candidate: Candidate, components: dict[str, type]) -> Tree[str]:
    """Rebuild the tree live search would use for this candidate.

    Task classes no longer in the registry (older releases) fall back to a
    bare class of that name, i.e. a node labelled by the task class.
    """
    stages = [components.get(name) or type(name, (), {})
              for name in candidate.stage_classes if name]
    if not stages:
        raise ValueError(f"Strategy {candidate.strategy!r} has no task classes")
    return stage_chain_to_tree(stages)


def candidate_sets(frame: pd.DataFrame, instance_set: str, metric: str,
                   ia_fingerprint: str | None = None, duplicates: str = "mean"):
    """Return ``({instance: [Candidate]}, excluded_instances)`` for one set."""
    if duplicates not in DUPLICATE_POLICIES:
        raise ValueError(f"duplicates must be one of {DUPLICATE_POLICIES}")
    selected = frame.loc[frame["instance_set"].eq(instance_set)].copy()
    if ia_fingerprint is not None:
        selected = selected.loc[
            selected["item_assignment_algo_fingerprint"].eq(ia_fingerprint)
        ]
    if selected.empty:
        raise ValueError(f"No results for instance set {instance_set!r}")
    selected[metric] = pd.to_numeric(selected[metric], errors="coerce")
    selected = selected.loc[selected[metric].map(math.isfinite)]
    selected = selected.dropna(subset=["instance_name", "strategy"])

    keys = ["instance_name", "strategy"]
    groups = selected.groupby(keys, sort=True)[metric]
    spread = groups.transform("max") - groups.transform("min")
    excluded = set()
    if duplicates == "drop-instance":
        excluded = set(selected.loc[spread.abs() > 1e-9, "instance_name"])
        selected = selected.loc[~selected["instance_name"].isin(excluded)]
    else:
        selected[metric] = selected.groupby(keys)[metric].transform("mean")
    selected = selected.sort_values(
        [*keys, "pipeline_chain_fingerprint"]
    ).drop_duplicates(keys)

    by_instance = {}
    for name, rows in selected.groupby("instance_name", sort=True):
        candidates = []
        for _, row in rows.iterrows():
            classes = tuple(
                "" if pd.isna(row[f"{stage}_task_class"])
                else str(row[f"{stage}_task_class"])
                for stage in STAGES
            )
            if any(classes):
                candidates.append(Candidate(str(row["strategy"]),
                                            float(row[metric]), classes))
        if candidates:
            by_instance[name] = candidates
    return by_instance, excluded


def static_choices(candidates_by_instance, direction: str = "min") -> dict[str, str]:
    """Leave-one-instance-out choice: best mean rank on the other instances."""
    ranks = pd.DataFrame(
        [(name, candidate.strategy, candidate.value)
         for name, candidates in candidates_by_instance.items()
         for candidate in candidates],
        columns=["instance_name", "strategy", "value"],
    )
    ranks["rank"] = ranks.groupby("instance_name")["value"].rank(
        method="min", ascending=direction == "min")
    choices = {}
    for name, candidates in candidates_by_instance.items():
        others = ranks.loc[ranks["instance_name"].ne(name)]
        order = (others.groupby("strategy")["rank"].mean().sort_values().index
                 if not others.empty else [])
        available = {candidate.strategy for candidate in candidates}
        choices[name] = next((strategy for strategy in order if strategy in available),
                             candidates[0].strategy)
    return choices


def _relative(regret: float, oracle: float) -> float:
    return regret / abs(oracle) if oracle != 0 else math.nan


def compare(candidates_by_instance, max_budget: int, seeds: int,
            n_initial: int = 3, direction: str = "min",
            kernel_factory=OrderedRootedSubtreeKernel) -> pd.DataFrame:
    if max_budget < 1 or seeds < 1 or n_initial < 1:
        raise ValueError("max_budget, seeds, and n_initial must be positive")
    if direction not in {"min", "max"}:
        raise ValueError("direction must be min or max")

    rows = []
    sign = 1 if direction == "min" else -1
    components = component_classes()
    static = static_choices(candidates_by_instance, direction)
    evaluator = ExistingResultEvaluator(lambda candidate: candidate.value)
    for instance_name, candidates in candidates_by_instance.items():
        count = len(candidates)
        budget = min(max_budget, count)
        oracle = min(sign * candidate.value for candidate in candidates)
        static_value = next(sign * candidate.value for candidate in candidates
                            if candidate.strategy == static[instance_name])
        static_regret = max(static_value - oracle, 0.0)
        for seed in range(seeds):
            search = BayesianSearch(
                kernel_factory(),
                lambda candidate: pipeline_tree(candidate, components), budget,
                n_initial=n_initial, seed=seed, direction=direction,
            )
            bo_results = search.run(candidates, evaluator)
            rng = random.Random(seed)
            initial = rng.sample(range(count), min(n_initial, budget))
            remaining = [index for index in range(count) if index not in initial]
            rng.shuffle(remaining)
            random_order = initial + remaining
            bo_best = random_best = math.inf
            for step, (_, value) in enumerate(bo_results, start=1):
                bo_best = min(bo_best, sign * value)
                random_best = min(random_best,
                                  sign * candidates[random_order[step - 1]].value)
                bo_regret = max(bo_best - oracle, 0.0)
                random_regret = max(random_best - oracle, 0.0)
                rows.append({
                    "instance_name": instance_name,
                    "seed": seed,
                    "budget": step,
                    "candidates": count,
                    "exhaustive_best": sign * oracle,
                    "bo_best": sign * bo_best,
                    "random_best": sign * random_best,
                    "static_strategy": static[instance_name],
                    "static_best": sign * static_value,
                    "bo_regret": bo_regret,
                    "random_regret": random_regret,
                    "static_regret": static_regret,
                    "bo_relative_regret": _relative(bo_regret, oracle),
                    "random_relative_regret": _relative(random_regret, oracle),
                    "static_relative_regret": _relative(static_regret, oracle),
                    "bo_hit_optimum": bo_regret <= 1e-9,
                    "random_hit_optimum": random_regret <= 1e-9,
                    "static_hit_optimum": static_regret <= 1e-9,
                })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean regret and optimum rate per budget for every policy."""
    columns = {"instances": ("instance_name", "nunique"),
               "candidate_count": ("candidates", "median")}
    for policy in ("bo", "random", "static"):
        columns[f"{policy}_mean_relative_regret"] = (f"{policy}_relative_regret", "mean")
        columns[f"{policy}_mean_regret"] = (f"{policy}_regret", "mean")
        columns[f"{policy}_optimum_rate"] = (f"{policy}_hit_optimum", "mean")
    return results.groupby("budget").agg(**columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset", type=Path,
                        default=Path("experiments/evaluation/benchmark-results.parquet"))
    parser.add_argument("--instance-set", default="HennWaescherUniform")
    parser.add_argument("--metric", default="total_distance")
    parser.add_argument("--ia-fingerprint", default=None,
                        help="Restrict results to one item-assignment implementation version")
    parser.add_argument("--duplicates", choices=DUPLICATE_POLICIES, default="mean",
                        help="How to handle a strategy with several values on one instance")
    parser.add_argument("--no-label-features", action="store_true",
                        help="Kernel ablation: complete subtrees only, no node labels")
    parser.add_argument("--direction", choices=["min", "max"], default="min")
    parser.add_argument("--max-budget", type=int, default=10)
    parser.add_argument("--initial", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/evaluation/bo_replay_comparison.csv"))
    args = parser.parse_args()

    candidates, excluded = candidate_sets(
        pd.read_parquet(args.asset), args.instance_set, args.metric,
        args.ia_fingerprint, args.duplicates,
    )
    print(f"{args.instance_set}: {len(candidates)} instances; "
          f"excluded {len(excluded)} with conflicting strategy values")
    if not candidates:
        raise ValueError("No instances remain")
    include_labels = not args.no_label_features
    results = compare(candidates, args.max_budget, args.seeds,
                      args.initial, args.direction,
                      lambda: OrderedRootedSubtreeKernel(include_labels=include_labels))
    summary = summarize(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    summary.to_csv(args.output.with_suffix(".summary.csv"))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.round(4).to_string())
    print(f"Saved per-instance trajectories to {args.output}")


if __name__ == "__main__":
    main()
