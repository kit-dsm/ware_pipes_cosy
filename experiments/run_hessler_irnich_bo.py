"""Run a configured search policy on a Hessler-Irnich instance set.

The policy is a named entry of ``--policies`` (default
experiments/configs/search_policies.yaml). Warm-start policies read their
history from ``--history`` (a released results Parquet table); the current
instance is left out of it.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from ware_ops_algos.domain_models import load_and_flatten_data_card

from ware_ops_pipes.benchmark import WarehouseBenchmark, text_instances
from ware_ops_pipes.data_loaders import HesslerIrnichLoader
from ware_ops_pipes.pipelines.pipeline_tree import pipeline_to_tree
from ware_ops_pipes.search import SearchContext, build_search
from ware_ops_pipes.search.replay import candidate_sets, history_from_candidates, instance_id

from run_hessler_irnich import INSTANCE_DATA_CARDS

ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_set", choices=INSTANCE_DATA_CARDS,
                        nargs="?", default="HennWaescherUniform")
    parser.add_argument("--policy", default="bo")
    parser.add_argument("--policies", type=Path,
                        default=ROOT / "experiments" / "configs" / "search_policies.yaml")
    parser.add_argument("--history", type=Path, default=None,
                        help="Results Parquet table for warm-start policies")
    parser.add_argument("--budget", type=int, default=None,
                        help="Override the policy's evaluation budget")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replay", action="store_true",
                        help="Read existing summaries without running Luigi")
    args = parser.parse_args()

    config = yaml.safe_load(args.policies.read_text(encoding="utf-8"))[args.policy] or {}
    config = {**config, "name": args.policy}
    if args.budget is not None:
        config["budget"] = args.budget
    history = None
    if args.history is not None:
        metric = "total_distance"
        data = candidate_sets(pd.read_parquet(args.history), args.instance_set, metric)
        history = history_from_candidates({args.instance_set: data})

    directory = ROOT / "data" / "instances" / args.instance_set
    excluded = ["ExactSolving"]
    if args.instance_set != "BahceciOencan":
        excluded.append("CombinedBatchingRoutingAssigning")

    def search_strategy_factory(cards_by_name, metric, instance_name):
        current = instance_id(args.instance_set, instance_name)
        context = SearchContext(history, current,
                                history.features.get(current) if history else None)
        return build_search(config, features=pipeline_to_tree,
                            direction=metric.direction, seed=args.seed, context=context)

    benchmark = WarehouseBenchmark(
        args.instance_set, text_instances(directory),
        HesslerIrnichLoader(str(directory), str(ROOT / "data" / "instances" / "caches" / args.instance_set)),
        ROOT, load_and_flatten_data_card(ROOT / "data" / "data_cards" /
                                         INSTANCE_DATA_CARDS[args.instance_set]),
        excluded=excluded, time_limit_sec=240,
        strategy_factory=search_strategy_factory, replay=args.replay,
    )
    benchmark.run_all()


if __name__ == "__main__":
    main()
