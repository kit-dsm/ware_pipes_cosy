"""Batching components configured by their algorithm card.

One generic component exists per algorithm family (seed, savings, local
search). :func:`make_card_component` creates a subclass for every card,
named after the card and carrying it as ``algorithm_card``, so that pipeline
names, fingerprints and output paths stay tied to the card. Classes the card
names (``routing_class``, ``start_batching_class``) are resolved into class
attributes, because synthesis constraints inspect them before execution.
"""

import inspect
from abc import ABC

from ware_ops_algos.algorithms import ClarkAndWrightBatching, LocalSearchBatching, SeedBatching
from ware_ops_algos.algorithms.batching.component_registry import (
    NEIGHBORHOODS, SEED_CRITERIA, SIMILARITY_MEASURES,
)

from ware_ops_pipes.pipelines.algorithm_kwargs import inner_routing_kwargs, node_index_kwargs
from ware_ops_pipes.pipelines.resolve_algo_class_names import resolve_algorithm_class
from ware_ops_pipes.pipelines.templates.cosy_template import (
    MultiOrderBatching, class_fingerprint_payload,
)


class CardConfiguredBatching(MultiOrderBatching, ABC):
    algorithm_card = None

    @property
    def implementation(self) -> dict:
        return self.algorithm_card.implementation or {}


class SeedBatchingComponent(CardConfiguredBatching):
    algo_cls = SeedBatching

    def config_fingerprint_payload(self) -> dict:
        return {
            "seed_criterion": self.implementation["seed_criterion"],
            "similarity_measure": self.implementation["similarity_measure"],
        }

    def get_inited_batcher(self):
        network = self.load("instance", "layout").layout_network
        measure = SIMILARITY_MEASURES[self.implementation["similarity_measure"]]
        # Distance-based measures need the distance matrix; article overlap needs nothing.
        needs_distances = "distance_matrix" in inspect.signature(measure).parameters
        return SeedBatching(
            pick_cart=self.load("instance", "resources").resources[0].pick_cart,
            articles=self.load("instance", "articles"),
            seed_criterion=SEED_CRITERIA[self.implementation["seed_criterion"]](
                distance_matrix=network.distance_matrix,
                start_node=network.start_node,
            ),
            similarity_measure=(measure(distance_matrix=network.distance_matrix)
                                if needs_distances else measure()),
        )


class SavingsBatchingComponent(CardConfiguredBatching):
    """Clarke-and-Wright savings, evaluating merges with ``routing_class``."""

    algo_cls = ClarkAndWrightBatching

    def config_fingerprint_payload(self) -> dict:
        return {
            "routing_class": class_fingerprint_payload(self.routing_class),
            "time_limit": self.pipeline_params.time_limit_sec,
        }

    def get_inited_batcher(self):
        resources = self.load("instance", "resources")
        return ClarkAndWrightBatching(
            pick_cart=resources.resources[0].pick_cart,
            articles=self.load("instance", "articles"),
            routing_class=self.routing_class,
            routing_class_kwargs=inner_routing_kwargs(
                self.routing_class, self.load("instance", "layout"), resources,
                gen_tour=False, gen_item_sequence=False,
            ),
            time_limit=self.pipeline_params.time_limit_sec,
        )


class LocalSearchBatchingComponent(CardConfiguredBatching):
    """Shift/swap local search from ``start_batching_cls``, evaluated with ``routing_class``."""

    algo_cls = LocalSearchBatching

    def config_fingerprint_payload(self) -> dict:
        return {
            "algo_name": self.algorithm_card.algo_name,
            "implementation": self.implementation,
            "routing_class": class_fingerprint_payload(self.routing_class),
            "start_batching_cls": class_fingerprint_payload(self.start_batching_cls),
            "runtime": {
                "time_limit_sec": self.pipeline_params.time_limit_sec,
                "gen_tour": self.pipeline_params.gen_tour,
            },
        }

    def get_inited_batcher(self):
        resources = self.load("instance", "resources")
        layout = self.load("instance", "layout")
        gen_tour = self.pipeline_params.gen_tour
        return LocalSearchBatching(
            pick_cart=resources.resources[0].pick_cart,
            articles=self.load("instance", "articles"),
            routing_class=self.routing_class,
            routing_class_kwargs=inner_routing_kwargs(
                self.routing_class, layout, resources, **node_index_kwargs(layout),
                gen_tour=gen_tour, gen_item_sequence=gen_tour,
            ),
            start_batching_class=self.start_batching_cls,
            neighborhood_classes=[NEIGHBORHOODS["SHIFT"], NEIGHBORHOODS["SWAP"]],
            time_limit=self.pipeline_params.time_limit_sec,
        )


CARD_COMPONENTS = {
    "SeedBatching": SeedBatchingComponent,
    "ClarkAndWrightBatching": SavingsBatchingComponent,
    "LocalSearchBatching": LocalSearchBatchingComponent,
}

_GENERATED: dict[str, type] = {}


def make_card_component(card) -> type:
    """Return the component class for ``card``, creating it on first use."""
    name = card.algo_name
    if name in _GENERATED:
        return _GENERATED[name]
    implementation = card.implementation or {}
    attributes = {
        "abstract": False,
        "algorithm_card": card,
        "__module__": __name__,
        "__qualname__": name,
    }
    if "routing_class" in implementation:
        attributes["routing_class"] = resolve_algorithm_class(implementation["routing_class"])
    if "start_batching_class" in implementation:
        attributes["start_batching_cls"] = resolve_algorithm_class(
            implementation["start_batching_class"])
    cls = type(name, (CARD_COMPONENTS[implementation["class_name"]],), attributes)
    _GENERATED[name] = cls
    # Make the generated class importable by name, so Luigi can pickle tasks.
    globals()[name] = cls
    return cls
