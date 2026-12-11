"""Map resolved algorithm cards to CoSy-Luigi task classes."""

from ware_ops_pipes.pipelines.subproblems.batching.card_configured import (
    CARD_COMPONENTS, make_card_component,
)
from ware_ops_pipes.pipelines.subproblems.batching.simple import DueDate, FiFo, OrderNrFiFo, Random
from ware_ops_pipes.pipelines.subproblems.item_assignment.assigners import (
    GreedyIA, MinMaxIA, MinMinIA, NNIA, SinglePosIA,
)
from ware_ops_pipes.pipelines.subproblems.routing.exact_algo import ExactSolving
from ware_ops_pipes.pipelines.subproblems.routing.joint_batching_routing_assigning import (
    CombinedBatchingRoutingAssigning,
)
from ware_ops_pipes.pipelines.subproblems.routing.routers import (
    LargestGap, Midpoint, NearestNeighbourhood, RatliffRosenthal, Return, SShape,
)
from ware_ops_pipes.pipelines.subproblems.scheduling.schedulers import (
    EDDScheduler, LPTScheduler, SPTScheduler,
)


# Cards whose algorithm needs no configuration map to a fixed component, by card name.
_STATIC_COMPONENTS = {component.__name__: component for component in (
    GreedyIA, NNIA, SinglePosIA, MinMinIA, MinMaxIA,
    FiFo, OrderNrFiFo, DueDate, Random,
    SShape, LargestGap, Midpoint, Return, NearestNeighbourhood, RatliffRosenthal, ExactSolving,
    CombinedBatchingRoutingAssigning,
    EDDScheduler, LPTScheduler, SPTScheduler,
)}


def build_component_registry(algorithm_cards) -> dict[str, type]:
    """Return ``{card name: component class}`` for every card with a component.

    Cards of a configurable family (see ``CARD_COMPONENTS``) get a generated
    component; cards without a component are left out.
    """
    registry = {}
    for card in algorithm_cards:
        class_name = (card.implementation or {}).get("class_name")
        if card.algo_name in _STATIC_COMPONENTS:
            registry[card.algo_name] = _STATIC_COMPONENTS[card.algo_name]
        elif class_name in CARD_COMPONENTS:
            registry[card.algo_name] = make_card_component(card)
    return registry
