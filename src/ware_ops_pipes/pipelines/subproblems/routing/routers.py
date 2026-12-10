"""Picker-routing components that route each batch separately.

The heuristics only name their algorithm; ``PickerRouting`` constructs it from
the layout. Ratliff-Rosenthal also needs the rectangular aisle geometry and
starts at the depot's connection point.
"""

from ware_ops_algos.algorithms import (
    LargestGapRouting, MidpointRouting, NearestNeighbourhoodRouting, RatliffRosenthalRouting,
    ReturnRouting, SShapeRouting,
)

from ware_ops_pipes.pipelines.algorithm_kwargs import aisle_geometry_kwargs, layout_kwargs
from ware_ops_pipes.pipelines.templates.cosy_template import PickerRouting


class LargestGap(PickerRouting):
    abstract = False
    algo_cls = LargestGapRouting


class Midpoint(PickerRouting):
    abstract = False
    algo_cls = MidpointRouting


class NearestNeighbourhood(PickerRouting):
    abstract = False
    algo_cls = NearestNeighbourhoodRouting


class Return(PickerRouting):
    abstract = False
    algo_cls = ReturnRouting


class SShape(PickerRouting):
    abstract = False
    algo_cls = SShapeRouting


class RatliffRosenthal(PickerRouting):
    abstract = False
    algo_cls = RatliffRosenthalRouting

    def _get_inited_router(self):
        layout = self.load("instance", "layout")
        kwargs = layout_kwargs(layout, self.load("instance", "resources"))
        kwargs["start_node"] = layout.graph_data.start_connection_point
        return RatliffRosenthalRouting(**kwargs, **aisle_geometry_kwargs(layout))
