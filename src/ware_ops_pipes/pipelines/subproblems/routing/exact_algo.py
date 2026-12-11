from ware_ops_algos.algorithms import ExactTSPRoutingDistance
from ware_ops_pipes.pipelines.templates.cosy_template import PickerRouting


class ExactSolving(PickerRouting):
    abstract = False
    algo_cls = ExactTSPRoutingDistance

    def _get_inited_router(self):
        resources = self.load("instance", "resources")
        layout = self.load("instance", "layout")
        layout_network = layout.layout_network

        router = ExactTSPRoutingDistance(
            distance_matrix=layout_network.distance_matrix,
            predecessor_matrix=layout_network.predecessor_matrix,
            big_m=1000,
            start_node=layout_network.start_node,
            end_node=layout_network.end_node,
            closest_node_to_start=layout_network.closest_node_to_start,
            min_aisle_position=layout_network.min_aisle_position,
            max_aisle_position=layout_network.max_aisle_position,
            picker=resources.resources,
            gen_tour=False,
            gen_item_sequence=True,
            # The router treats 0 as no limit; it cannot compare None.
            set_time_limit=self.pipeline_params.time_limit_sec or 0,
            node_list=layout_network.node_list,
            node_to_idx={node: idx for idx, node in enumerate(list(layout_network.graph.nodes))},
            idx_to_node={idx: node for idx, node in enumerate(list(layout_network.graph.nodes))},
        )
        return router



