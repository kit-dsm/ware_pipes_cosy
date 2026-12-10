"""Item-assignment components: choose a storage location for every order line."""

from abc import ABC

from ware_ops_algos.algorithms import (
    GreedyItemAssignment, MinMaxItemAssignment, MinMinItemAssignment,
    NearestNeighborItemAssignment, RatliffRosenthalRouting, SinglePositionItemAssignment,
)

from ware_ops_pipes.pipelines.algorithm_kwargs import inner_routing_kwargs
from ware_ops_pipes.pipelines.templates.cosy_template import AbstractItemAssignment


class GreedyIA(AbstractItemAssignment):
    abstract = False
    algo_cls = GreedyItemAssignment

    def get_inited_item_assigner(self):
        return GreedyItemAssignment(self.load("instance", "storage"))


class _DistanceBasedIA(AbstractItemAssignment, ABC):
    """Assigners that pick locations by distance from the depot."""

    def get_inited_item_assigner(self):
        network = self.load("instance", "layout").layout_network
        return self.algo_cls(
            self.load("instance", "storage"),
            distance_matrix=network.distance_matrix,
            start_node=network.start_node,
        )


class NNIA(_DistanceBasedIA):
    abstract = False
    algo_cls = NearestNeighborItemAssignment


class MinMinIA(_DistanceBasedIA):
    abstract = False
    algo_cls = MinMinItemAssignment


class MinMaxIA(_DistanceBasedIA):
    abstract = False
    algo_cls = MinMaxItemAssignment


class SinglePosIA(AbstractItemAssignment):
    abstract = False
    algo_cls = SinglePositionItemAssignment

    def get_inited_item_assigner(self):
        layout = self.load("instance", "layout")
        return SinglePositionItemAssignment(
            storage_locations=self.load("instance", "storage"),
            distance_matrix=layout.layout_network.distance_matrix,
            routing_class=RatliffRosenthalRouting,
            routing_class_kwargs=inner_routing_kwargs(
                RatliffRosenthalRouting, layout, self.load("instance", "resources"),
                gen_tour=False, gen_item_sequence=False,
            ),
        )
