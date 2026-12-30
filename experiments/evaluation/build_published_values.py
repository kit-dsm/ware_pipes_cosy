"""Write ``published_values.csv``, the published values of the instances in ``benchmark_samples.json``.

    python build_published_values.py <ware_ops_pipes>/data/reference/processed/reference_values.csv

The Muter instances are not in this table. Their values come from ``data/results/results_Muter.csv``.
Run it again if the sample or the published values change.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "published_values.csv"
# Instance set of the benchmark: instance set in the table, name of the instance in the table
NAMES = {
    "FoodmartData": ("Foodmart", lambda name: name.removeprefix("instances_").removesuffix("_MAL")),
    "SPRP": ("SPRP", lambda name: name),
    "SPRP-SS": ("SPRP-SS", lambda name: name),
    "BahceciOencan": ("BahceciOencan", lambda name: name),
    "HennWaescherUniform": ("HennWaescher", lambda name: f"{name}_u"),
    "HennWaescherClassBased": ("HennWaescher", lambda name: f"{name}_cb"),
    "KrisSmallDataCorrected": ("Kris", lambda name: f"{name}_small"),
}


def muter_values() -> pd.DataFrame:
    table = pd.read_csv(ROOT / "data" / "results" / "results_Muter.csv",
                        sep=";", decimal=",", thousands=".", skiprows=1)
    table = table[table["policy"] == "optimal"]
    # The seeds count from 1, the names of the instances from 0.
    names = [f"{int(orders)}_{int(capacity)}_{int(seed) - 1}" for orders, capacity, seed
             in zip(table["number of orders"], table["capacity"], table["random seed"])]
    return pd.DataFrame({
        "instance_name": names,
        "value": table["UB"].astype(float).to_numpy(),
        "optimal": (table["opt?"].astype(str).str.lower() == "true").to_numpy(),
        "source": "Heßler & Irnich (2022)",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference_values", type=Path)
    args = parser.parse_args()

    reference = pd.read_csv(args.reference_values, encoding="utf-8")
    samples = json.loads((ROOT / "experiments" / "benchmark_samples.json").read_text(encoding="utf-8"))["sets"]

    tables = []
    for instance_set, (reference_set, reference_name) in NAMES.items():
        table = reference[reference["instance_set"] == reference_set]
        names = pd.DataFrame({"instance_name": samples[instance_set]})
        names["reference_name"] = names["instance_name"].map(reference_name)
        found = names.merge(table, left_on="reference_name", right_on="instance_name",
                            suffixes=("", "_reference"), validate="one_to_one")
        tables.append(pd.DataFrame({
            "instance_set": instance_set,
            "instance_name": found["instance_name"],
            "value": found["reference_value"],
            "optimal": found["reference_is_opt"].astype(bool),
            "source": found["reference_source"],
        }))

    muter = muter_values()
    muter = muter[muter["instance_name"].isin(samples["MuterOencan"])]
    tables.append(muter.assign(instance_set="MuterOencan")[tables[0].columns])

    result = pd.concat(tables).sort_values(["instance_set", "instance_name"])
    if result.duplicated(["instance_set", "instance_name"]).any():
        raise ValueError("An instance has more than one published value")
    result.to_csv(OUTPUT, index=False, encoding="utf-8", lineterminator="\n")
    print(result.groupby(["instance_set", "source", "optimal"]).size().to_string())


if __name__ == "__main__":
    main()
