import random
from dataclasses import replace
from pathlib import Path

import pytest

from ware_ops_algos.algorithms import (
    LargestGapRouting, MidpointRouting, NearestNeighbourhoodRouting, ReturnRouting, SShapeRouting,
)
from ware_ops_algos.algorithms.algorithm_interfaces import PickPosition
from ware_ops_algos.domain_models import (
    DimensionType, LayoutType, OrderType, StorageType,
    load_and_flatten_data_card,
)

from ware_ops_pipes.data_loaders.ma import (
    MaLoader, MaResultsLoader, PICKER_PROFILES, ma_instances, released_schedule,
)
from ware_ops_pipes.data_loaders.ma.ma_loader import DEPOT, location_node
from ware_ops_pipes.pipelines.algorithm_kwargs import layout_kwargs, node_index_kwargs
from ware_ops_pipes.ranking.objectives import schedule_objectives


ROOT = Path(__file__).resolve().parents[1]
MA = ROOT / "data" / "instances" / "Ma"
UNIT = MA / "Unit_demand_instances"
GENERAL = MA / "General_demand_instances"


def _instance(directory, name):
    return dict(ma_instances(directory))[name][0]


def test_every_released_instance_is_found():
    assert len(ma_instances(UNIT)) == 16
    assert len(ma_instances(GENERAL)) == 16


def test_instance_maps_onto_the_domain():
    loader = MaLoader(UNIT)
    folder = _instance(UNIT, "unit_L5_O10_S10_B5_P2")
    parsed = loader.parse_instance(folder)
    domain = loader.load(folder)

    assert parsed.cart_capacity == 2
    assert domain.orders.tpe is OrderType.UNIT_DEMAND
    assert len(domain.orders.orders) == 10
    assert domain.orders.orders[9].due_date == 77.0
    cart = domain.resources.resources[0].pick_cart
    assert (cart.capacities, cart.dimensions) == ([2], [DimensionType.ORDERS])
    assert [(p.speed, p.time_per_pick, p.tour_setup_time) for p in domain.resources.resources] == [
        (0.5, 10.0, 120.0), (0.7, 9.0, 120.0)]
    assert domain.storage.tpe is StorageType.SCATTERED and domain.storage.finite_stock
    # Location 1, the first slot of the only face, stocks one unit each of
    # SKUs 1 and 10 and lies 5 m from the depot.
    assert {(l.article_id, l.amount) for l in domain.storage.locations
            if (l.x, l.y) == (1, 1)} == {(1, 1), (10, 1)}
    network = domain.layout.layout_network
    assert domain.layout.tpe is LayoutType.CONVENTIONAL
    assert network.distance_matrix.at[(1, 1), (0, 0)] == 5.0
    assert network.distance_matrix.at[(1, 1), (1, 3)] == 2.0


def _one_instance_per_scenario():
    scenarios = {}
    for directory in (UNIT, GENERAL):
        for _, (folder,) in ma_instances(directory):
            scenarios.setdefault(folder.parent, (directory, folder))
    return list(scenarios.values())


@pytest.mark.parametrize("directory, folder", _one_instance_per_scenario(),
                         ids=lambda value: value.parent.name if isinstance(value, Path) and
                         value.name.endswith("_solution") else "")
def test_aisle_layout_reproduces_the_released_distances(directory, folder):
    loader = MaLoader(directory)
    parsed = loader.parse_instance(folder)
    matrix = loader.load(folder).layout.layout_network.distance_matrix
    nodes = [location_node(i, parsed.n_faces) for i in range(1, len(parsed.stock) + 1)] + [DEPOT]
    assert (matrix.loc[nodes, nodes].to_numpy() == parsed.distances).all()


def test_layout_rejects_a_matrix_of_another_geometry():
    loader = MaLoader(UNIT)
    parsed = loader.parse_instance(_instance(UNIT, "unit_L5_O10_S10_B5_P2"))
    distances = parsed.distances.copy()
    distances[0, 1] = distances[1, 0] = 2.0
    with pytest.raises(ValueError, match="does not match the aisle layout"):
        loader.build_layout(replace(parsed, distances=distances))


@pytest.mark.parametrize("router", [SShapeRouting, ReturnRouting, MidpointRouting,
                                    LargestGapRouting, NearestNeighbourhoodRouting])
def test_aisle_routers_walk_the_distance_they_report(router):
    loader = MaLoader(UNIT)
    folder = _instance(UNIT, "unit_L30_O60_S180_B30_P5")
    parsed, domain = loader.parse_instance(folder), loader.load(folder)
    matrix = domain.layout.layout_network.distance_matrix
    rng = random.Random(0)
    for _ in range(20):
        nodes = {location_node(i, parsed.n_faces) for i in rng.sample(range(1, 31), 6)}
        picks = [PickPosition(order_number=1, article_id=k, amount=1, pick_node=node, in_store=1)
                 for k, node in enumerate(nodes)]
        route = router(**layout_kwargs(domain.layout, domain.resources),
                       **node_index_kwargs(domain.layout),
                       gen_tour=True, gen_item_sequence=True).solve(picks).route
        walk = list(route.route) + [DEPOT] * (route.route[-1] != DEPOT)
        assert walk[0] == DEPOT and set(route.item_sequence) == nodes
        assert route.distance == pytest.approx(sum(matrix.at[a, b] for a, b in zip(walk, walk[1:])))


def test_general_demand_and_five_pickers():
    domain = MaLoader(GENERAL).load(_instance(GENERAL, "general_L5_O10_S10_B5_P5"))
    assert domain.orders.tpe is OrderType.GENERAL_DEMAND
    assert [(p.speed, p.time_per_pick) for p in domain.resources.resources] == list(PICKER_PROFILES)


@pytest.mark.parametrize("directory, card", [(UNIT, "ma_unit_demand.yaml"),
                                             (GENERAL, "ma_general_demand.yaml")])
def test_domain_matches_the_data_card_types(directory, card):
    domain = MaLoader(directory).load(ma_instances(directory)[0][1][0])
    data_card = load_and_flatten_data_card(ROOT / "data" / "data_cards" / card)
    for section in ("layout", "articles", "orders", "resources", "storage"):
        assert getattr(domain, section).get_type_value() == getattr(data_card, section)["type"], section
    assert (domain.problem_class, domain.objective) == (data_card.problem_class, data_card.objective)


def test_source_files_cover_the_scenario():
    folder = _instance(UNIT, "unit_L5_O10_S10_B5_P2")
    assert {path.name for path in MaLoader(UNIT).source_files(folder)} == {
        "Distance.xlsx", "O1-order_1_sku-Convert.mat", "O2-rack_for_1_sku.mat",
        "orderDuedate.xlsx"}


# Published minima (Tables H.1-H.4 and K.1-K.4): total picking time,
# makespan, total tardiness, comprehensive.
PUBLISHED = {
    (UNIT, "unit_L5_O10_S10_B5_P2"): (880.14, 482.57, 1108.85, 2514.71),
    (UNIT, "unit_L5_O15_S10_B5_P2"): (919.00, 510.43, 1568.43, 3044.43),
    (UNIT, "unit_L5_O15_S10_B3_P3"): (641.00, 217.71, 676.81, 1579.48),
    (UNIT, "unit_L5_O10_S10_B5_P5"): (878.86, 194.67, 457.00, 1542.00),
    (GENERAL, "general_L5_O10_S10_B5_P2"): (1008.57, 520.00, 1554.86, 3130.29),
    (GENERAL, "general_L5_O10_S10_B5_P3"): (991.52, 372.86, 978.10, 2392.81),
}


@pytest.mark.parametrize("directory, name", PUBLISHED)
def test_released_solutions_reproduce_published_objectives(directory, name):
    loader = MaLoader(directory)
    folder = _instance(directory, name)
    instance = loader.parse_instance(folder)
    domain = loader.load(folder)
    released = MaResultsLoader(directory).load(folder)
    for objective, published in zip(
            ("total_picking_time", "makespan", "total_tardiness", "comprehensive"),
            PUBLISHED[(directory, name)]):
        value = schedule_objectives(
            released_schedule(released[objective], instance, domain), domain.orders)[objective]
        # The tables truncate to two decimals.
        assert value == pytest.approx(published, abs=0.01), objective


def test_released_solution_that_overdraws_stock_is_rejected():
    loader = MaLoader(GENERAL)
    folder = _instance(GENERAL, "general_L5_O20_S15_B5_P2")
    released = MaResultsLoader(GENERAL).load(folder)["total_picking_time"]
    with pytest.raises(ValueError, match="cannot supply SKU 9"):
        released_schedule(released, loader.parse_instance(folder), loader.load(folder))
