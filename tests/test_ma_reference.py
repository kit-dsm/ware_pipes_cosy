from __future__ import annotations

import numpy as np

from experiments.ma.reference import PublishedBatch, evaluate
from experiments.ma.run import MaRunner
from ware_ops_pipes.data_loaders.ma.loader import MaCase


def test_published_route_kpis_and_stock_proof():
    case = MaCase(
        orders=({1: 2}, {1: 1}),
        stock=({1: 2}, {1: 1}),
        due_dates=(20, 35),
        distances=np.array([[0, 3, 5], [3, 0, 7], [5, 7, 0]]),
    )
    batches = (PublishedBatch((1,), 1, 1, (3, 1, 3)),
               PublishedBatch((2,), 1, 2, (3, 2, 3)))
    result = evaluate(case, batches, batch_count=2, cart_capacity=1,
                      profiles=((1, 2),), setup=1)
    assert result["valid"]
    assert result["total_distance"] == 24
    assert result["total_time"] == 32
    assert result["makespan"] == 32
    assert result["total_tardiness"] == 0
    assert result["comprehensive"] == 64

    # Both routes try to use the first location's two units.
    impossible = (batches[0], PublishedBatch((2,), 1, 2, (3, 1, 3)))
    result = evaluate(case, impossible, batch_count=2, cart_capacity=1,
                      profiles=((1, 2),), setup=1)
    assert result["errors"] == ["visited stock cannot meet batch demand"]


def test_every_visited_location_must_supply_a_pick():
    case = MaCase(orders=({1: 1},), stock=({1: 1}, {2: 1}),
                  due_dates=(100,), distances=np.zeros((3, 3)))
    result = evaluate(case, (PublishedBatch((1,), 1, 1, (3, 1, 2, 3)),),
                      batch_count=1, cart_capacity=1,
                      profiles=((1, 1),), setup=0)
    assert result["errors"] == ["route includes a stop with no feasible positive pick"]


def test_demand_families_have_distinct_pipeline_instance_ids(tmp_path):
    settings = dict(batch_count=1, cart_capacity=1,
                    picker_profiles=[dict(travel_speed=1, seconds_per_unit=1)],
                    setup_seconds=0)
    unit = MaRunner(tmp_path / "Unit_demand_instances" / "locations=5", **settings)
    general = MaRunner(tmp_path / "General_demand_instances" / "locations=5", **settings)
    assert unit.discover_instances()[0][0] != general.discover_instances()[0][0]
