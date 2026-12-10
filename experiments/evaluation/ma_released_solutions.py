"""Score the authors' released solutions of the Ma et al. instances.

    python experiments/evaluation/ma_released_solutions.py

Writes one row per instance and objective with the solution's four objective
values, or the reason it is invalid, to
``experiments/output/Ma/released_solutions.csv``. The values compare with
the published tables and with the pipeline rankings, which use the same
objective code.
"""

from pathlib import Path

import pandas as pd

from ware_ops_pipes.data_loaders.ma import (
    MaLoader, MaResultsLoader, ma_instances, released_schedule,
)
from ware_ops_pipes.ranking.objectives import schedule_objectives


def released_solution_table(directory: Path) -> pd.DataFrame:
    loader, results = MaLoader(directory), MaResultsLoader(directory)
    rows = []
    for name, (folder,) in ma_instances(directory):
        instance = loader.parse_instance(folder)
        domain = loader.build_domain_with_layout(instance, loader.build_layout(instance))
        for objective, batches in results.load(folder).items():
            row = {"instance": name, "released_for": objective}
            if batches is None:
                row["invalid"] = "record lists no batch membership"
            else:
                try:
                    row.update(schedule_objectives(
                        released_schedule(batches, instance, domain), domain.orders))
                except ValueError as error:
                    row["invalid"] = str(error)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parents[2]
    table = released_solution_table(root / "data" / "instances" / "Ma")
    output = root / "experiments" / "output" / "Ma" / "released_solutions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    valid = table["invalid"].isna() if "invalid" in table else pd.Series(True, index=table.index)
    print(f"{valid.sum()}/{len(table)} released solutions are valid; saved {output}")


if __name__ == "__main__":
    main()
