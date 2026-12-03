"""Audit all released MAT records under explicit, provisional assumptions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ware_ops_pipes.data_loaders.ma import MaLoader

from experiments.ma.reference import evaluate, read_solution


def profiles_for(count: int) -> tuple[tuple[float, float], ...]:
    if count == 1:
        return ((0.8, 8.5),)
    return tuple((0.4 + 0.8 * i / (count - 1),
                  12 - 7 * i / (count - 1)) for i in range(count))


def audit(root: Path, setup: float = 120.0) -> list[dict]:
    rows = []
    for folder in sorted(root.glob("*_demand_instances/locations=*")):
        for variant in sorted(folder.glob("*_optimal_solution")):
            batch_count, picker_count = map(int, variant.name.split("_")[:2])
            profiles = profiles_for(picker_count)
            # Capacity is absent from the archive. This is the smallest value
            # that could hold all orders in the prescribed number of batches.
            source = next(folder.glob("O1-order_1_sku-Convert*.mat"))
            order_count = len(np.atleast_1d(loadmat(source, squeeze_me=True,
                struct_as_record=False)["order"]))
            capacity = math.ceil(order_count / batch_count)
            loader = MaLoader(folder, batch_count, [dict(travel_speed=s,
                seconds_per_unit=t) for s, t in profiles], setup, capacity)
            case = loader.parse_instance(folder)
            for objective in range(1, 5):
                path = variant / f"{objective}_optimal_solution.mat"
                if not path.exists():
                    continue
                row = dict(demand=folder.parent.name, scenario=folder.name,
                           batches=batch_count, pickers=picker_count,
                           capacity_tested=capacity, capacity_source="minimum feasible; unconfirmed",
                           objective_record=objective, setup_assumed=setup,
                           profiles_assumed=json.dumps(profiles))
                try:
                    result = evaluate(case, read_solution(path),
                        batch_count=batch_count, cart_capacity=capacity,
                        profiles=profiles, setup=setup)
                    row.update(result)
                except (ValueError, KeyError) as exc:
                    row.update(valid=False, errors=[str(exc)])
                row["errors"] = json.dumps(row.get("errors", []))
                row["picker_work_time"] = json.dumps(row.get("picker_work_time", {}))
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--setup", type=float, default=120.0)
    args = parser.parse_args()
    rows = audit(args.archive_root, args.setup)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(
            key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} records; {sum(row['valid'] for row in rows)} valid")


if __name__ == "__main__":
    main()
