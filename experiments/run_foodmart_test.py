from pathlib import Path

from ware_ops_algos.domain_models import load_and_flatten_data_card

from ware_ops_pipes.benchmark import WarehouseBenchmark, text_instances
from ware_ops_pipes.data_loaders import FoodmartLoader


def main():
    root = Path(__file__).parent.parent
    directory = root / "data" / "instances" / "FoodmartDataTest"
    benchmark = WarehouseBenchmark(
        "FoodmartDataTest", text_instances(directory),
        FoodmartLoader(directory, root / "data" / "instances" / "caches" / "FoodmartDataTest"),
        root, load_and_flatten_data_card(root / "data" / "data_cards" / "foodmart.yaml"),
        excluded=["ExactSolving", "CombinedBatchingRoutingAssigning"],
        time_limit_sec=240,
    )
    benchmark.run_all()
    print(benchmark.pipeline_runtimes)


if __name__ == "__main__":
    main()
