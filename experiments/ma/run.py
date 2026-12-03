"""Run Ma cases through the standard CoSy synthesis and Luigi pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.domain_models import load_and_flatten_data_card
from ware_ops_pipes.data_loaders.ma import MaLoader
from ware_ops_pipes.synthesis.runner import PipelineRunner

from experiments.ma.evaluation import MaRankingEvaluator


class MaRunner(PipelineRunner):
    def __init__(self, folder: Path, batch_count: int, cart_capacity: int,
                 picker_profiles: list[dict], setup_seconds: float):
        project_root = Path(__file__).resolve().parents[2]
        card = load_and_flatten_data_card(Path(__file__).with_name("ma.yaml"))
        settings = dict(batch_count=batch_count, cart_capacity=cart_capacity,
                        picker_profiles=picker_profiles, setup_seconds=setup_seconds)
        suffix = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
        included = {"GreedyIA", "NNIA", "FiFo", "OrderNrFiFo", "DueDate",
                    "NearestNeighbourhood", "EDDScheduler", "SPTScheduler"}
        super().__init__(
            f"ma_{suffix}", folder,
            project_root / "experiments" / "output" / "_data_cache",
            project_root,
            data_card=card,
            excluded=[c.algo_name for c in load_packaged_algo_cards()
                      if c.algo_name not in included],
            cleanup=False, verbose=False, max_pipelines=32,
        )
        self.loader = MaLoader(folder, batch_count, picker_profiles,
                               setup_seconds, cart_capacity)

    def discover_instances(self):
        path = self.instances_dir.resolve()
        source_id = hashlib.sha256(str(path).encode()).hexdigest()[:10]
        name = f"{path.parent.name}_{path.name}_{source_id}".replace(",", "_")
        return [(name, [path])]

    def load_domain(self, instance_name, file_paths):
        return self.loader.load(file_paths[0])

    def run_instance(self, instance_name, file_paths):
        domain = self.load_domain(instance_name, file_paths)
        self.ranker = partial(MaRankingEvaluator, domain=domain,
                              batch_count=self.loader.batch_count)
        return super().run_instance(instance_name, file_paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--batches", type=int, required=True)
    parser.add_argument("--cart-capacity", type=int, required=True)
    parser.add_argument("--setup", type=float, required=True)
    parser.add_argument("--profiles", nargs="+", required=True,
                        help="picker profiles as travel_speed:seconds_per_unit")
    args = parser.parse_args()
    profiles = [dict(zip(("travel_speed", "seconds_per_unit"),
                         map(float, item.split(":")), strict=True))
                for item in args.profiles]
    MaRunner(args.folder.resolve(), args.batches, args.cart_capacity,
             profiles, args.setup).run_all()


if __name__ == "__main__":
    main()
