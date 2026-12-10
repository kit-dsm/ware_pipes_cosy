"""Production synthesis uses the domain mapper on resolved cards."""

import copy
from pathlib import Path

from luigi.task_register import Register
from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgorithmMapper
from ware_ops_algos.domain_models import load_and_flatten_data_card
from ware_ops_algos.taxonomy.taxonomy import TAXONOMY

from ware_ops_pipes.data_loaders import FoodmartLoader
from ware_ops_pipes.pipelines.component_registry import build_component_registry
from ware_ops_pipes.pipelines.pipeline_params import get_pipeline_params, set_pipeline_params
from ware_ops_pipes.synthesis.pipeline_space import PipelineSpaceBuilder


def test_builder_registers_only_mapper_applicable_cards():
    root = Path(__file__).parents[1]
    cards = load_packaged_algo_cards()
    registry = build_component_registry(cards)
    mapper = DomainAlgorithmMapper(TAXONOMY)
    for path in (root / "data" / "data_cards").glob("*.yaml"):
        data_card = load_and_flatten_data_card(path)
        registered = [card for card in cards if card.algo_name in registry]
        expected = {card.algo_name for card in mapper.filter(registered, data_card)}
        actual = {card.algo_name for card in
                  PipelineSpaceBuilder(cards, registry, data_card).registered_cards()}
        assert actual == expected, path.name


def test_inapplicable_card_does_not_change_synthesized_pipelines(tmp_path):
    root = Path(__file__).parents[1]
    directory = root / "data" / "instances" / "FoodmartData"
    instance = next(directory.glob("*.txt"))
    data_card = load_and_flatten_data_card(root / "data" / "data_cards" / "foodmart.yaml")
    cards = load_packaged_algo_cards()
    registry = build_component_registry(cards)
    previous = copy.deepcopy(get_pipeline_params())
    try:
        set_pipeline_params(
            instance_set_name="FoodmartData", instance_name=instance.stem,
            instance_path=str(instance), instances_dir=str(directory),
            output_folder=str(tmp_path), data_cache_folder=str(tmp_path),
            loader_cls=FoodmartLoader,
            loader_kwargs={"cache_dir": str(tmp_path)},
        )
        extra = next(card for card in cards if card.algo_name == "DueDate")
        applicable = PipelineSpaceBuilder(cards, registry, data_card).registered_cards()
        assert extra not in applicable
        pipeline_sets = []
        for candidate_cards in (applicable, [*applicable, extra]):
            Register.clear_instance_cache()
            pipeline_sets.append({pipeline.task_id for pipeline in
                                  PipelineSpaceBuilder(candidate_cards, registry,
                                                       data_card).build()})
        assert pipeline_sets[0]
        assert pipeline_sets[0] == pipeline_sets[1]
    finally:
        get_pipeline_params().__dict__.update(vars(previous))
        Register.clear_instance_cache()
