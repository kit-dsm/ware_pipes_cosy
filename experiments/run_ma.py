"""Run the pipeline benchmark on the Ma et al. (EJOR 2026) instances.

    python experiments/run_ma.py MaUnitDemand --objective comprehensive

Pipelines are ranked by one of the paper's objectives: picking_time (total
picking time), makespan, tardiness or comprehensive (their sum). Every
summary records all of them, together with ``total_tardiness``.
"""

import argparse
import re
from pathlib import Path

from ware_ops_algos.domain_models import load_and_flatten_data_card

from ware_ops_pipes.benchmark import WarehouseBenchmark
from ware_ops_pipes.data_loaders.ma import MaLoader, ma_instances
from ware_ops_pipes.pipelines.io_helpers import load_json
from ware_ops_pipes.ranking.ranking import RankingEvaluator

INSTANCE_SETS = {
    "MaUnitDemand": ("Unit_demand_instances", "ma_unit_demand.yaml"),
    "MaGeneralDemand": ("General_demand_instances", "ma_general_demand.yaml"),
}
OBJECTIVES = ("picking_time", "makespan", "tardiness", "comprehensive")


class PrescribedBatchCountRanking(RankingEvaluator):
    """Rank only pipelines with the instance's prescribed number of batches.

    Ma et al. fix the batch count (the ``B`` in ``..._B5_P2``); single-order
    batching, for one, uses more batches and so solves a different problem.
    """

    def evaluate(self, summary_paths=None, output_path=None):
        batches = int(re.search(r"_B(\d+)_P\d+$", self.instance_name)[1])
        paths = (sorted(self.output_dir.rglob("*summary.json")) if summary_paths is None
                 else list(summary_paths))
        kept = [path for path in paths if load_json(str(path))["n_batches"] == batches]
        if len(kept) < len(paths):
            print(f"Not ranked: {len(paths) - len(kept)} pipelines without {batches} batches")
        return super().evaluate(summary_paths=kept, output_path=output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance_set", choices=INSTANCE_SETS, nargs="?", default="MaUnitDemand")
    parser.add_argument("--objective", choices=OBJECTIVES, default="comprehensive")
    parser.add_argument("--instance", action="append",
                        help="run only these instances, e.g. unit_L5_O10_S10_B5_P2")
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    folder, card_file = INSTANCE_SETS[args.instance_set]
    directory = root / "data" / "instances" / "Ma" / folder
    instances = ma_instances(directory)
    if args.instance:
        instances = [item for item in instances if item[0] in args.instance]
    data_card = load_and_flatten_data_card(root / "data" / "data_cards" / card_file)
    data_card.objective = args.objective
    WarehouseBenchmark(
        args.instance_set, instances, MaLoader(directory), root, data_card,
        # ExactSolving routes each batch optimally on the published distances,
        # which Ratliff-Rosenthal's uniform aisle model cannot represent; with
        # no time limit every tour is proven optimal. The joint
        # batching-routing MIP stays out.
        excluded=["CombinedBatchingRoutingAssigning"],
        ranker=PrescribedBatchCountRanking,
    ).run_all()


if __name__ == "__main__":
    main()
