import argparse
from pathlib import Path

from ware_ops_algos.domain_models import load_and_flatten_data_card

from ware_ops_pipes.benchmark import WarehouseBenchmark, text_instances
from ware_ops_pipes.data_loaders import IBRSPLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance_set", choices=["KrisSmallDataCorrected", "KrisLargeData"],
                        nargs="?", default="KrisSmallDataCorrected")
    instance_set = parser.parse_args().instance_set
    root = Path(__file__).parent.parent
    directory = root / "data" / "instances" / instance_set
    benchmark = WarehouseBenchmark(
        instance_set, text_instances(directory),
        IBRSPLoader(str(directory), str(root / "data" / "instances" / "caches" / instance_set)),
        root, load_and_flatten_data_card(root / "data" / "data_cards" / "kris.yaml"),
        excluded=["ExactSolving", "CombinedBatchingRoutingAssigning"],
        time_limit_sec=240,
    )
    benchmark.run_all()
    print(benchmark.pipeline_runtimes)


if __name__ == "__main__":
    main()
