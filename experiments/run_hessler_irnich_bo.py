import argparse
from pathlib import Path

from ware_ops_algos.domain_models import load_and_flatten_data_card

from ware_ops_pipes.benchmark import WarehouseBenchmark, text_instances
from ware_ops_pipes.data_loaders import HesslerIrnichLoader
from ware_ops_pipes.pipelines.pipeline_tree import pipeline_to_tree
from ware_ops_pipes.search.kernel import OrderedRootedSubtreeKernel
from ware_ops_pipes.search.search import BayesianSearch

from run_hessler_irnich import INSTANCE_DATA_CARDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance_set", choices=INSTANCE_DATA_CARDS,
                        nargs="?", default="HennWaescherUniform")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--initial", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replay", action="store_true",
                        help="Read existing summaries without running Luigi")
    args = parser.parse_args()
    root = Path(__file__).parent.parent
    directory = root / "data" / "instances" / args.instance_set
    excluded = ["ExactSolving"]
    if args.instance_set != "BahceciOencan":
        excluded.append("CombinedBatchingRoutingAssigning")

    def search_strategy_factory(cards_by_name, metric):
        return BayesianSearch(
            kernel=OrderedRootedSubtreeKernel(),
            features=lambda pipeline: pipeline_to_tree(pipeline, cards_by_name),
            budget=args.budget, n_initial=args.initial, seed=args.seed,
            direction=metric.direction,
        )

    benchmark = WarehouseBenchmark(
        args.instance_set, text_instances(directory),
        HesslerIrnichLoader(str(directory), str(root / "data" / "instances" / "caches" / args.instance_set)),
        root, load_and_flatten_data_card(root / "data" / "data_cards" /
                                         INSTANCE_DATA_CARDS[args.instance_set]),
        excluded=excluded, time_limit_sec=240,
        strategy_factory=search_strategy_factory, replay=args.replay,
    )
    benchmark.run_all()


if __name__ == "__main__":
    main()
