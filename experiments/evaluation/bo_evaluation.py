"""Compare search policies on released benchmark results (no pipelines run).

Every policy in ``--policies`` (default: experiments/configs/search_policies.yaml)
is replayed on every instance of the chosen sets, for several seeds, until it
has evaluated ``--max-budget`` candidates (default: all of them). Warm-start
components see the other instances as history (leave-one-instance-out);
``--history-scope all`` also adds the other requested sets.

Outputs (``--output`` prefix):

* ``<prefix>_steps.csv``: one row per evaluation (best-so-far, regret,
  cumulative CPU cost);
* ``<prefix>_by_budget.csv``: mean relative regret and optimum rate per
  set, policy and number of evaluations;
* ``<prefix>_overview.csv``: per set and policy, regret after 1/3/5/10
  evaluations, mean evaluations and CPU-cost fraction until the optimum is
  found.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import yaml

from ware_ops_pipes.search import SearchContext, build_search
from ware_ops_pipes.search.replay import (
    DUPLICATE_POLICIES, ReplayEvaluator, candidate_key, candidate_sets,
    history_from_candidates, instance_id, pipeline_tree,
)

DEFAULT_POLICIES = Path(__file__).parents[1] / "configs" / "search_policies.yaml"


def load_policies(path: Path, names=None) -> dict[str, dict]:
    policies = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if names:
        missing = set(names) - set(policies)
        if missing:
            raise ValueError(f"Unknown policies {sorted(missing)} in {path}")
        policies = {name: policies[name] for name in names}
    return {name: {**(config or {}), "name": name} for name, config in policies.items()}


def replay(sets, policies: dict[str, dict], seeds: int, max_budget: int | None,
           direction: str = "min", history_scope: str = "same") -> pd.DataFrame:
    """Run every policy on every instance; one row per evaluation."""
    sign = 1 if direction == "min" else -1
    evaluator = ReplayEvaluator()
    histories = ({name: history_from_candidates({name: data}, direction)
                  for name, data in sets.items()} if history_scope == "same"
                 else dict.fromkeys(sets, history_from_candidates(sets, direction)))
    rows = []
    for set_name, data in sets.items():
        for instance, candidates in data.candidates.items():
            oracle = min(sign * candidate.value for candidate in candidates)
            total_cost = sum(candidate.cost or 0.0 for candidate in candidates)
            context = SearchContext(histories[set_name], instance_id(set_name, instance),
                                    data.features.get(instance))
            for policy, config in policies.items():
                config = {**config, "budget": max_budget or len(candidates)}
                for seed in range(seeds):
                    search = build_search(config, features=pipeline_tree, key=candidate_key,
                                          direction=direction, seed=seed, context=context)
                    best, spent = math.inf, 0.0
                    for step, result in enumerate(search.run_steps(candidates, evaluator), 1):
                        best = min(best, sign * result.value)
                        spent += result.cost
                        regret = max(best - oracle, 0.0)
                        rows.append({
                            "instance_set": set_name, "instance_name": instance,
                            "policy": policy, "seed": seed, "budget": step,
                            "candidates": len(candidates), "strategy": result.candidate.strategy,
                            "value": result.value, "best": sign * best,
                            "optimum": sign * oracle, "regret": regret,
                            "relative_regret": regret / abs(oracle) if oracle else math.nan,
                            "hit_optimum": regret <= 1e-9 * max(abs(oracle), 1.0),
                            "cost": result.cost, "cumulative_cost": spent,
                            "cost_fraction": spent / total_cost if total_cost else math.nan,
                        })
    return pd.DataFrame(rows)


def by_budget(steps: pd.DataFrame) -> pd.DataFrame:
    return (steps.groupby(["instance_set", "policy", "budget"])
            .agg(instances=("instance_name", "nunique"),
                 mean_relative_regret=("relative_regret", "mean"),
                 optimum_rate=("hit_optimum", "mean"),
                 mean_cost_fraction=("cost_fraction", "mean"))
            .reset_index())


def overview(steps: pd.DataFrame, budgets=(1, 3, 5, 10)) -> pd.DataFrame:
    keys = ["instance_set", "policy"]
    runs = keys + ["instance_name", "seed"]
    first_hit = (steps.loc[steps["hit_optimum"]].groupby(runs)
                 [["budget", "cost_fraction"]].min())
    reached = first_hit.groupby(level=keys).agg(
        evaluations_to_optimum=("budget", "mean"),
        cost_fraction_to_optimum=("cost_fraction", "mean"))
    runs_total = steps.groupby(keys).apply(
        lambda frame: frame[["instance_name", "seed"]].drop_duplicates().shape[0])
    reached["found_optimum"] = first_hit.groupby(level=keys).size() / runs_total
    table = reached
    for budget in budgets:
        # Runs shorter than the budget (fewer candidates) keep their final value.
        at = steps.loc[steps["budget"] <= budget].groupby(runs).last()
        table[f"rel_regret@{budget}"] = at.groupby(level=keys)["relative_regret"].mean()
        table[f"optimum@{budget}"] = at.groupby(level=keys)["hit_optimum"].mean()
    return table.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset", type=Path,
                        default=Path("experiments/evaluation/benchmark-results.parquet"))
    parser.add_argument("--instance-sets", nargs="+", default=["HennWaescherUniform"])
    parser.add_argument("--metric", default="total_distance")
    parser.add_argument("--direction", choices=["min", "max"], default="min")
    parser.add_argument("--policies", type=Path, default=DEFAULT_POLICIES)
    parser.add_argument("--only", nargs="+", help="Run only these policy names")
    parser.add_argument("--history-scope", choices=["same", "all"], default="same")
    parser.add_argument("--ia-fingerprint", default=None,
                        help="Restrict results to one item-assignment implementation version")
    parser.add_argument("--duplicates", choices=DUPLICATE_POLICIES, default="mean")
    parser.add_argument("--max-budget", type=int, default=None,
                        help="Evaluations per run (default: all candidates)")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/evaluation/bo_replay"))
    args = parser.parse_args()

    frame = pd.read_parquet(args.asset)
    sets = {}
    for name in args.instance_sets:
        sets[name] = candidate_sets(frame, name, args.metric, args.ia_fingerprint,
                                    args.duplicates)
        print(f"{name}: {len(sets[name].candidates)} instances, "
              f"{len(sets[name].excluded)} excluded")
    steps = replay(sets, load_policies(args.policies, args.only), args.seeds,
                   args.max_budget, args.direction, args.history_scope)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    steps.to_csv(f"{args.output}_steps.csv", index=False)
    by_budget(steps).to_csv(f"{args.output}_by_budget.csv", index=False)
    table = overview(steps)
    table.to_csv(f"{args.output}_overview.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
