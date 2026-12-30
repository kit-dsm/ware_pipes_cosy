"""Write the data of the website from the results of the releases.

Reads ``<releases>/<version>/results.parquet`` and ``run.json``, as built by ``build_results.py``. Writes

- ``releases.json``: the runs, newest release first,
- ``<version>/<instance set>.json``: the values of all pipelines (rows) on all instances (columns).
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SITE_DATA_DIR = Path(__file__).resolve().parent / "site" / "data"
STAGES = ["item_assignment", "batching", "routing", "scheduling"]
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


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.removeprefix("v").split("."))


def instance_set_data(df: pd.DataFrame, instances: list[str]) -> dict:
    """The results of one instance set. A failed pipeline has null as value and an entry in ``errors``."""
    pipelines = sorted(set(df[STAGES].itertuples(index=False, name=None)))
    row_of = {pipeline: row for row, pipeline in enumerate(pipelines)}
    column_of = {instance: column for column, instance in enumerate(instances)}
    rows = [row_of[pipeline] for pipeline in df[STAGES].itertuples(index=False, name=None)]
    columns = [column_of[instance] for instance in df["instance_name"]]

    metrics = {}
    for metric in METRICS:
        if df[metric].isna().all():
            continue
        values = [[None] * len(instances) for _ in pipelines]
        for row, column, value in zip(rows, columns, df[metric]):
            if pd.notna(value):
                values[row][column] = round(float(value), 6)
        metrics[metric] = values

    return {
        "instances": instances,
        "pipelines": pipelines,
        "metrics": metrics,
        "errors": [[row, column, error] for row, column, failed, error
                   in zip(rows, columns, df["failed"], df["error"]) if failed],
    }


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("releases", type=Path)
    args = parser.parse_args()

    runs = []
    for folder in sorted(args.releases.iterdir(), key=lambda path: version_key(path.name), reverse=True):
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        instances = run.pop("instances")
        df = pd.read_parquet(folder / "results.parquet")
        for instance_set, rows in df.groupby("instance_set"):
            write_json(SITE_DATA_DIR / folder.name / f"{instance_set}.json",
                       instance_set_data(rows, instances[instance_set]))
        runs.append(run)
        print(f"{folder.name}: {len(df)} results, {df['failed'].sum()} failed")
    if not runs:
        raise FileNotFoundError(f"No results in {args.releases}")

    built = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(SITE_DATA_DIR / "releases.json", {"built": built, "releases": runs})


if __name__ == "__main__":
    main()
