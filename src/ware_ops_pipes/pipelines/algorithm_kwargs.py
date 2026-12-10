"""Constructor arguments that ware_ops_algos algorithms read off the layout.

Routers, savings and local-search batchers and some item assigners all take
the same layout-derived arguments. They are built here once, so each call
site only states what is specific to it (mostly the ``gen_tour`` and
``gen_item_sequence`` flags).
"""

import inspect

from ware_ops_algos.domain_models import LayoutData, Resources


def layout_kwargs(layout: LayoutData, resources: Resources) -> dict:
    """Depot, aisle bounds, shortest-path matrices and pickers."""
    network = layout.layout_network
    return {
        "start_node": network.start_node,
        "end_node": network.end_node,
        "closest_node_to_start": network.closest_node_to_start,
        "min_aisle_position": network.min_aisle_position,
        "max_aisle_position": network.max_aisle_position,
        "distance_matrix": network.distance_matrix,
        "predecessor_matrix": network.predecessor_matrix,
        "picker": resources.resources,
    }


def node_index_kwargs(layout: LayoutData) -> dict:
    """Node list and node <-> matrix index maps used by graph-based routers."""
    network = layout.layout_network
    nodes = list(network.graph.nodes)
    return {
        "node_list": network.node_list,
        "node_to_idx": {node: idx for idx, node in enumerate(nodes)},
        "idx_to_node": {idx: node for idx, node in enumerate(nodes)},
    }


def aisle_geometry_kwargs(layout: LayoutData) -> dict:
    """Rectangular-warehouse dimensions needed by Ratliff-Rosenthal routing."""
    graph = layout.graph_data
    return {
        "n_aisles": graph.n_aisles,
        "n_pick_locations": graph.n_pick_locations,
        "dist_aisle": graph.dist_aisle,
        "dist_pick_locations": graph.dist_pick_locations,
        "dist_aisle_location": graph.dist_bottom_to_pick_location,
        "dist_start": graph.dist_start,
        "dist_end": graph.dist_end,
    }


def needs_aisle_geometry(routing_class: type) -> bool:
    return "n_aisles" in inspect.signature(routing_class.__init__).parameters


def inner_routing_kwargs(routing_class: type, layout: LayoutData,
                         resources: Resources, **extra) -> dict:
    """Arguments for a router that another algorithm constructs internally.

    Savings and local-search batching and single-position item assignment
    evaluate candidate solutions with a router of ``routing_class``; routers
    that need the aisle geometry get it added.
    """
    kwargs = layout_kwargs(layout, resources)
    if needs_aisle_geometry(routing_class):
        kwargs.update(aisle_geometry_kwargs(layout))
    kwargs.update(extra)
    return kwargs
