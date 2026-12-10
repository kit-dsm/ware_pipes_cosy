import argparse
from pathlib import Path

from ware_ops_algos.domain_models import load_and_flatten_data_card

from ware_ops_pipes.benchmark import WarehouseBenchmark, text_instances
from ware_ops_pipes.data_loaders import HesslerIrnichLoader


INSTANCE_DATA_CARDS = {
    "SPRP": "sprp.yaml", "SPRP-SS": "sprp_ss.yaml",
    "BahceciOencan": "bahceci_oencan.yaml",
    "HennWaescherUniform": "henn_waescher.yaml",
    "HennWaescherClassBased": "henn_waescher.yaml",
    "MuterOencan": "muter_oencan.yaml",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance_set", choices=INSTANCE_DATA_CARDS,
                        nargs="?", default="HennWaescherUniform")
    instance_set = parser.parse_args().instance_set
    root = Path(__file__).parent.parent
    directory = root / "data" / "instances" / instance_set
    excluded = ["ExactSolving"]
    if instance_set != "BahceciOencan":
        excluded.append("CombinedBatchingRoutingAssigning")
    benchmark = WarehouseBenchmark(
        instance_set, text_instances(directory),
        HesslerIrnichLoader(str(directory), str(root / "data" / "instances" / "caches" / instance_set)),
        root, load_and_flatten_data_card(root / "data" / "data_cards" /
                                         INSTANCE_DATA_CARDS[instance_set]),
        excluded=excluded, time_limit_sec=240,
    )
    benchmark.run_all()


if __name__ == "__main__":
    main()
