"""Scattered Ratliff/Rosenthal routing builds its own orders, and they need the dates to be scheduled."""

import pickle
from types import SimpleNamespace

import luigi
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs

from ware_ops_pipes.data_loaders import HesslerIrnichLoader
from ware_ops_pipes.pipelines.subproblems.routing.rr_ss import RatliffRosenthalNF

INSTANCE = """TYPE : Order_batching
PICKER_CAPACITY : 9
NUM_AISLES : 2
NUM_CELLS : 4
DEPOT_AISLE : 0
DEPOT_LOCATION : bottom
DISTANCE_AISLE_TO_AISLE : 3
DISTANCE_CELL_TO_CELL : 1
DISTANCE_TOP_TO_CELL : 1
DISTANCE_BOTTOM_TO_CELL : 1
DISTANCE_TOP_OR_BOTTOM_TO_DEPOT : 0
ARTICLE_SECTION
ID 0 WEIGHT 1
ID 1 WEIGHT 1
SKU_SECTION
ID 0 AISLE 0 CELL 1 QUANTITY 2 LEFT_RIGHT_HAND_SIDE left
ID 0 AISLE 1 CELL 3 QUANTITY 2 LEFT_RIGHT_HAND_SIDE left
ID 1 AISLE 1 CELL 2 QUANTITY 2 LEFT_RIGHT_HAND_SIDE left
ORDER_SECTION
NUM_ARTICLES_IN_ORDER 2
ID 0 QUANTITY 1
ID 1 QUANTITY 1
NUM_ARTICLES_IN_ORDER 1
ID 0 QUANTITY 3
EOF
"""


def test_scattered_tours_have_the_dates_of_their_orders(tmp_path):
    (tmp_path / "small.txt").write_text(INSTANCE)
    domain = HesslerIrnichLoader(tmp_path).load("small.txt")
    for order in domain.orders.orders:
        order.order_date, order.due_date = 5 + order.order_id, 100 - order.order_id
    domain.resources.resources[0].time_per_pick = 3

    files = {}
    for name in ("orders", "resources", "storage", "layout", "routing_sol"):
        files[name] = luigi.LocalTarget(str(tmp_path / f"{name}.pkl"))
        with open(files[name].path, "wb") as file:
            pickle.dump(getattr(domain, name, None), file)
    # Only the files of the step matter, so the steps before it are not built.
    step = SimpleNamespace(input=lambda: {"instance": files}, output=lambda: files)
    for name in ("_get_inited_router", "_load_resources", "_load_storage", "_load_layout",
                 "dump_output_pickle"):
        setattr(step, name, getattr(RatliffRosenthalNF, name).__get__(step))
    RatliffRosenthalNF.run(step)

    with open(files["routing_sol"].path, "rb") as file:
        routes = [solution.route for solution in pickle.load(file)]
    jobs = build_jobs(routes, domain.resources)
    assert [(job.release_time, job.due_date) for job in jobs] == [(5, 100), (6, 99)]
