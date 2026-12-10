"""Warehouse-specific construction of the finite CoSy pipeline space."""

from cosy.maestro import Maestro
from cosy_luigi import CoSyLuigiRepo
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgorithmMapper
from ware_ops_algos.taxonomy.taxonomy import TAXONOMY

from ware_ops_pipes.pipelines.templates import AlgorithmRunConfig, LayoutLoader, SingleOrderBatching
from ware_ops_pipes.pipelines.templates.cosy_template import (
    InstanceLoader, ResultAggregationDistance, ResultAggregationDueDate,
)


class PipelineSpaceBuilder:
    def __init__(self, algorithm_cards, component_registry, data_card,
                 excluded=(), max_candidates=None, verbose=False):
        if max_candidates is not None and max_candidates < 1:
            raise ValueError("max_candidates must be positive or None")
        self.algorithm_cards = list(algorithm_cards)
        self.cards_by_name = {card.algo_name: card for card in self.algorithm_cards}
        self.component_registry = component_registry
        self.data_card = data_card
        self.excluded = set(excluded)
        self.max_candidates = max_candidates
        self.verbose = verbose

    def registered_cards(self):
        cards = []
        for card in self.algorithm_cards:
            if card.algo_name in self.excluded:
                if self.verbose:
                    print(f"WARNING: Excluded by config: {card.algo_name}")
            elif card.algo_name not in self.component_registry:
                if self.verbose:
                    print(f"WARNING: No CoSy component registered for algorithm: {card.algo_name}")
            else:
                cards.append(card)
        applicable = DomainAlgorithmMapper(TAXONOMY).filter(cards, self.data_card)
        if self.verbose:
            print(f"OK: {len(applicable)}/{len(cards)} registered algorithms applicable")
        return applicable

    def build(self):
        cards = self.registered_cards()
        classes = []
        for card in cards:
            component = self.component_registry[card.algo_name]
            if component not in classes:
                classes.append(component)

        problem = self.data_card.problem_class
        variables = TAXONOMY[problem]["variables"]
        endpoint = (ResultAggregationDueDate
                    if problem == "scheduling" or "scheduling" in variables
                    else ResultAggregationDistance)
        repo_classes = [LayoutLoader, InstanceLoader, AlgorithmRunConfig,
                        SingleOrderBatching, *classes, endpoint]
        if self.verbose:
            print("\nCoSy repository classes:")
            for component in repo_classes:
                print(f"  - {component.__name__}")

        repo = CoSyLuigiRepo(*repo_classes)
        query = Maestro(repo.cls_repo, repo.taxonomy).query(endpoint.target(), None)
        pipelines = []
        for pipeline in query:
            pipelines.append(pipeline)
            if self.max_candidates is not None and len(pipelines) >= self.max_candidates:
                break
        if self.verbose:
            print(f"OK: Found {len(pipelines)} pipelines")
        return pipelines
