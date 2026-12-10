import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "evaluation"))
from bo_evaluation import (
    Candidate, candidate_sets, compare, component_classes, pipeline_tree, static_choices,
)
from ware_ops_pipes.pipelines.pipeline_tree import stage_chain_to_tree


def _row(instance, strategy, value, fingerprint):
    return {
        "instance_set": "set", "instance_name": instance,
        "strategy": strategy, "total_distance": value,
        "pipeline_chain_fingerprint": fingerprint,
        "item_assignment_algo_fingerprint": "version",
        "item_assignment_task_class": "GreedyIA",
        "batching_task_class": "Random", "routing_task_class": "Return",
        "scheduling_task_class": None,
    }


class ReleaseReplayTests(unittest.TestCase):
    def test_conflicting_versions_exclude_the_whole_instance(self):
        rows = []
        for instance, strategy, value, fingerprint in (
            ("clean", "A", 10, "a"), ("clean", "A", 10, "b"),
            ("clean", "B", 12, "c"),
            ("conflict", "A", 10, "d"), ("conflict", "A", 11, "e"),
        ):
            rows.append({
                "instance_set": "set", "instance_name": instance,
                "strategy": strategy, "total_distance": value,
                "pipeline_chain_fingerprint": fingerprint,
                "item_assignment_algo_fingerprint": "version",
                "item_assignment_task_class": "GreedyIA",
                "batching_task_class": "Random" if strategy == "A" else "SingleOrderBatching",
                "routing_task_class": "Return", "scheduling_task_class": None,
            })
        candidates, excluded = candidate_sets(
            pd.DataFrame(rows), "set", "total_distance", "version",
            duplicates="drop-instance",
        )
        self.assertEqual(excluded, {"conflict"})
        self.assertEqual([candidate.strategy for candidate in candidates["clean"]],
                         ["A", "B"])
        results = compare(candidates, max_budget=2, seeds=2, n_initial=1)
        self.assertEqual(set(results["budget"]), {1, 2})
        self.assertTrue((results["bo_regret"] >= 0).all())
        self.assertTrue((results["random_regret"] >= 0).all())
        self.assertTrue((results["static_relative_regret"] >= 0).all())

    def test_mean_policy_keeps_instances_with_stochastic_duplicates(self):
        rows = [
            _row("noisy", "A", 10, "a"), _row("noisy", "A", 12, "b"),
            _row("noisy", "B", 13, "c"),
        ]
        candidates, excluded = candidate_sets(pd.DataFrame(rows), "set", "total_distance")
        self.assertEqual(excluded, set())
        self.assertEqual({c.strategy: c.value for c in candidates["noisy"]},
                         {"A": 11.0, "B": 13.0})

    def test_static_choice_ignores_the_instance_itself(self):
        candidates = {
            "i1": [Candidate("A", 1, ()), Candidate("B", 2, ())],
            "i2": [Candidate("A", 1, ()), Candidate("B", 2, ())],
            "i3": [Candidate("A", 9, ()), Candidate("B", 2, ())],
        }
        self.assertEqual(static_choices(candidates),
                         {"i1": "A", "i2": "A", "i3": "A"})

    def test_replay_tree_matches_live_tree_builder(self):
        components = component_classes()
        candidate = Candidate("GIA+SavingsRR+RR", 1.0,
                              ("GreedyIA", "ClarkAndWrightRR", "RatliffRosenthal", ""))
        expected = stage_chain_to_tree([components["GreedyIA"],
                                        components["ClarkAndWrightRR"],
                                        components["RatliffRosenthal"]])
        tree = pipeline_tree(candidate, components)
        self.assertEqual(tree, expected)
        self.assertEqual(tree.root, "RatliffRosenthalRouting")
        self.assertEqual(tree.children[0].children[0].root, "Config")

    def test_unknown_task_class_falls_back_to_its_name(self):
        tree = pipeline_tree(Candidate("old", 1.0, ("GreedyIA", "LSBatchingOld", "", "")),
                             component_classes())
        self.assertEqual(tree.root, "LSBatchingOld")


if __name__ == "__main__":
    unittest.main()
