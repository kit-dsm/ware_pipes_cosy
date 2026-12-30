"""Collect the results of one benchmark run.

Every instance has a file ``pipelines.json`` that lists the pipelines of this run. Other summaries in the
folder come from the cache of earlier runs and are ignored.

Writes ``results.parquet`` with one row per instance and pipeline, and ``run.json``, which says how they
were computed.
"""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eval_commons import _load_one, create_summary_dataframe

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
STAGES = ["item_assignment", "batching", "routing", "scheduling"]
KEY = ["instance_set", "instance_name", *STAGES]
METRICS = [
    "total_distance",
    "total_cpu_time",
    "total_picking_time",
    "makespan",
    "on_time_rate",
    "max_tardiness",
    "avg_tardiness",
    "avg_lateness",
    "max_lateness",
]

# Component of a pipeline -> name on the website. Other components keep their name.
SHORT_NAMES = {
    "GreedyIA": "GIA",
    "SinglePosIA": "SPIA",
    "SingleOrderBatching": "RawInput",
    "OrderNrFiFo": "OrdNr",
    "Random": "RAND",
    "ClarkAndWrightNN": "SavingsNN",
    "ClarkAndWrightRR": "SavingsRR",
    "ClarkAndWrightSShape": "SavingsSShape",
    "ClosestDepotMinDistanceSeedBatching": "SEEDCDMinDist",
    "ClosestDepotMaxSharedArticlesSeedBatching": "SEEDCDMaxArticles",
    "LSBatchingNNRand": "LSRANDNN",
    "LSBatchingNNFiFo": "LSFiFoNN",
    "LSBatchingNNDueDate": "LSDueDateNN",
    "LSBatchingNNFiFoOrderNr": "LSOrdNrNN",
    "LSBatchingRR": "LSRANDRR",
    "LSBatchingRRFiFo": "LSFiFoRR",
    "LSBatchingRRDueDate": "LSDueDateRR",
    "LSBatchingRROrderNrFiFo": "LSOrdNrRR",
    "LSBatchingSShapeFiFo": "LSFiFoSShape",
    "LSBatchingSShapeDueDate": "LSDueDateSShape",
    "LSBatchingSShapeFiFoOrderNr": "LSOrdNrSShape",
    "CombinedBatchingRoutingAssigning": "CBR",
    "LargestGap": "LG",
    "Midpoint": "MP",
    "NearestNeighbourhood": "NN",
    "Return": "RET",
    "RatliffRosenthal": "RR",
    "EDDScheduler": "EDD",
    "LPTScheduler": "LPT",
    "SPTScheduler": "SPT",
}


def short_name(component: str | None) -> str:
    return SHORT_NAMES.get(component, component) or ""


def load_pipelines(output: Path, instance_sets: dict[str, list[str]]) -> pd.DataFrame:
    """One row per instance and pipeline. ``summary`` is missing if the pipeline failed.

    All instances of a set have the same pipelines, so a pipeline that is missing for an instance failed.
    """
    rows = []
    for instance_set, instances in instance_sets.items():
        found = {}
        errors = {}
        for instance in instances:
            entries = json.loads((output / instance_set / instance / "pipelines.json").read_text(encoding="utf-8"))
            if isinstance(entries, dict):
                errors[instance], entries = entries["error"], []
            found[instance] = {tuple(short_name(entry[stage]) for stage in STAGES): entry for entry in entries}
        pipelines = sorted(set().union(*found.values()))
        if not pipelines:
            raise RuntimeError(f"No pipeline was built for {instance_set}")
        for instance in instances:
            for pipeline in pipelines:
                entry = found[instance].get(pipeline, {"summary": None, "error": errors.get(instance, "Not started")})
                rows.append({
                    **dict(zip(KEY, (instance_set, instance, *pipeline))),
                    "summary": entry["summary"] and str(output / instance_set / instance / entry["summary"]),
                    "error": entry["error"],
                })
    return pd.DataFrame(rows)


def load_results(pipelines: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Add the results to the pipelines. A failed pipeline has an error and no values."""
    summaries = [_load_one(Path(path), output) for path in pipelines["summary"].dropna()]
    details = create_summary_dataframe([summary for summary in summaries if summary is not None])
    if details.empty:
        raise RuntimeError("All pipelines failed")

    times = details[["routing_input_time", "total_route_time"]].apply(pd.to_numeric, errors="coerce")
    details["total_cpu_time"] = times.fillna(0.0).sum(axis=1)
    details = details.rename(columns={"file_path": "summary"}).drop(columns=["instance_set", "instance_name"])
    df = pipelines.merge(details, on="summary", how="left", validate="many_to_one")

    # Methods with Gurobi returned the distance 0 before ware_ops_algos 0.4.0 if they found no solution.
    unusable = df["error"].isna() & ~(df["total_distance"].gt(0) & np.isfinite(df["total_distance"]))
    df.loc[unusable, "error"] = [
        f"No usable solution, the distance is {distance}" for distance in df.loc[unusable, "total_distance"]
    ]
    df["failed"] = df["error"].notna()
    df.loc[df["failed"], METRICS] = np.nan
    # The error can name a folder of the machine that ran the benchmark.
    df["error"] = df["error"].map(lambda error: re.sub(r"\S*[\\/](?=[^\\/\s]+)", "", error), na_action="ignore")
    for column in df.columns[df.columns.str.endswith("_config")]:
        df[column] = df[column].map(json.dumps, na_action="ignore")
    paths = [column for column in df if column.endswith("_path")]
    return df.drop(columns=["summary", "result_aggregation", *paths])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="release of ware_ops_algos, for example v0.3.0")
    parser.add_argument("--algos-commit", required=True)
    parser.add_argument("--pipes-commit", required=True)
    parser.add_argument("--instance-sets", required=True, type=json.loads, help="JSON list of names")
    parser.add_argument("--sample-size", required=True, type=int)
    parser.add_argument("--fresh", action="store_true", help="nothing came from the cache")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    samples = json.loads((EXPERIMENTS_DIR / "benchmark_samples.json").read_text(encoding="utf-8"))["sets"]
    instance_sets = {name: samples[name][:args.sample_size] for name in args.instance_sets}
    base = EXPERIMENTS_DIR / "output"
    df = load_results(load_pipelines(base, instance_sets), base)

    counts = df.groupby("instance_set").agg(
        instances=("instance_name", "nunique"), results=("failed", "size"), failed=("failed", "sum"))
    print(counts)
    for (instance_set, *pipeline, error), rows in df[df["failed"]].groupby(["instance_set", *STAGES, "error"]):
        print("FAILED", instance_set, *(part or "-" for part in pipeline), f"{len(rows)}x", error)

    args.output.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output / "results.parquet", index=False)
    run = {
        "version": args.version,
        "ware_ops_algos": args.algos_commit,
        "ware_pipes_cosy": args.pipes_commit,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "fresh": args.fresh,
        "run": os.environ.get("RUN_URL"),
        "counts": json.loads(counts.to_json(orient="index")),
        "instances": instance_sets,
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
