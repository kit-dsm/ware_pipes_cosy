from types import SimpleNamespace

from ware_ops_algos.algorithms import (
    NearestNeighbourhoodRouting, RatliffRosenthalRouting, SeedBatching,
)
from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards

from ware_ops_pipes.pipelines.algorithm_kwargs import inner_routing_kwargs
from ware_ops_pipes.pipelines.component_registry import build_component_registry


def _layout():
    network = SimpleNamespace(
        start_node=(0, 0), end_node=(0, 0), closest_node_to_start=(0, 1),
        min_aisle_position=0, max_aisle_position=10,
        distance_matrix="D", predecessor_matrix="P",
    )
    graph = SimpleNamespace(
        n_aisles=4, n_pick_locations=10, dist_aisle=2.0, dist_pick_locations=1.0,
        dist_bottom_to_pick_location=0.5, dist_start=1.0, dist_end=1.0,
    )
    return SimpleNamespace(layout_network=network, graph_data=graph)


def test_aisle_geometry_only_for_routers_that_need_it():
    resources = SimpleNamespace(resources=["picker"])
    rr = inner_routing_kwargs(RatliffRosenthalRouting, _layout(), resources, gen_tour=False)
    nn = inner_routing_kwargs(NearestNeighbourhoodRouting, _layout(), resources, gen_tour=False)
    assert rr["n_aisles"] == 4 and rr["dist_aisle_location"] == 0.5
    assert "n_aisles" not in nn
    assert nn["picker"] == ["picker"] and nn["gen_tour"] is False


def test_card_components_carry_their_card_and_classes():
    registry = build_component_registry(load_packaged_algo_cards())
    savings = registry["ClarkAndWrightRR"]
    assert savings.__name__ == "ClarkAndWrightRR"
    assert savings.routing_class is RatliffRosenthalRouting
    local_search = registry["LSBatchingRRFiFo"]
    assert local_search.routing_class is RatliffRosenthalRouting
    assert local_search.start_batching_cls.__name__ == "FifoBatching"
    seed = registry["ClosestDepotMaxSharedArticlesSeedBatching"]
    assert seed.algo_cls is SeedBatching
    # Seed batching routes nothing internally, so the routing constraint must ignore it.
    assert getattr(seed, "routing_class", None) is None


def test_exact_tsp_routing_has_a_component():
    registry = build_component_registry(load_packaged_algo_cards())
    assert registry["ExactSolving"].__name__ == "ExactSolving"
