import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "evaluation"))
from bo_evaluation import DEFAULT_POLICIES, load_policies, overview, replay
from ware_ops_pipes.pipelines.pipeline_tree import stage_chain_to_tree
from ware_ops_pipes.search.replay import (
    Candidate, candidate_sets, component_classes, pipeline_tree,
)


def _row(instance, strategy, value, fingerprint, batching="Random", cost=1.0):
    return {
        "instance_set": "set", "instance_name": instance,
        "strategy": strategy, "total_distance": value, "total_cpu_time": cost,
        "pipeline_chain_fingerprint": fingerprint,
        "item_assignment_algo_fingerprint": "version",
        "item_assignment_task_class": "GreedyIA",
        "batching_task_class": batching, "routing_task_class": "Return",
        "scheduling_task_class": None, "n_orders": 10,
    }


class ReleaseReplayTests(unittest.TestCase):
    def test_conflicting_versions_exclude_the_whole_instance(self):
        rows = [
            _row("clean", "A", 10, "a"), _row("clean", "A", 10, "b"),
            _row("clean", "B", 12, "c", "SingleOrderBatching"),
            _row("conflict", "A", 10, "d"), _row("conflict", "A", 11, "e"),
        ]
        data = candidate_sets(pd.DataFrame(rows), "set", "total_distance", "version",
                              duplicates="drop-instance")
        self.assertEqual(data.excluded, {"conflict"})
        self.assertEqual([c.strategy for c in data.candidates["clean"]], ["A", "B"])
        self.assertEqual(data.features["clean"], {"n_orders": 10.0})

    def test_mean_policy_keeps_instances_with_stochastic_duplicates(self):
        rows = [_row("noisy", "A", 10, "a"), _row("noisy", "A", 12, "b"),
                _row("noisy", "B", 13, "c", "SingleOrderBatching")]
        data = candidate_sets(pd.DataFrame(rows), "set", "total_distance")
        self.assertEqual(data.excluded, set())
        self.assertEqual({c.strategy: c.value for c in data.candidates["noisy"]},
                         {"A": 11.0, "B": 13.0})

    def test_all_configured_policies_replay(self):
        rows = []
        for instance, offset in (("i1", 0), ("i2", 1), ("i3", 2)):
            rows += [_row(instance, "A", 10 + offset, f"a{instance}"),
                     _row(instance, "B", 12 - offset, f"b{instance}", "SingleOrderBatching", 3.0),
                     _row(instance, "C", 11, f"c{instance}", "FiFo")]
        data = candidate_sets(pd.DataFrame(rows), "set", "total_distance")
        steps = replay({"set": data}, load_policies(DEFAULT_POLICIES), seeds=2,
                       max_budget=None)
        self.assertEqual(steps.groupby(["policy", "instance_name", "seed"]).size().max(), 3)
        self.assertTrue((steps["regret"] >= 0).all())
        final = steps.loc[steps["budget"] == 3]
        self.assertTrue(final["hit_optimum"].all())
        table = overview(steps)
        self.assertTrue((table["found_optimum"] == 1).all())

    def test_replay_tree_matches_live_tree_builder(self):
        components = component_classes()
        candidate = Candidate("GIA+SavingsRR+RR", 1.0,
                              ("GreedyIA", "ClarkAndWrightRR", "RatliffRosenthal", ""))
        expected = stage_chain_to_tree([components["GreedyIA"],
                                        components["ClarkAndWrightRR"],
                                        components["RatliffRosenthal"]])
        tree = pipeline_tree(candidate)
        self.assertEqual(tree, expected)
        self.assertEqual(tree.root, "RatliffRosenthalRouting")
        self.assertEqual(tree.children[0].children[0].root, "Config")

    def test_unknown_task_class_falls_back_to_its_name(self):
        tree = pipeline_tree(Candidate("old", 1.0, ("GreedyIA", "LSBatchingOld", "", "")))
        self.assertEqual(tree.root, "LSBatchingOld")


if __name__ == "__main__":
    unittest.main()
