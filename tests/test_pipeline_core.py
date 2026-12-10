import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ware_ops_pipes.execution.evaluator import ExistingResultEvaluator, LuigiPipelineEvaluator
from ware_ops_pipes.ranking.metrics import DistanceMetric, SummaryValueReader
from ware_ops_pipes.ranking.ranking import RankingEvaluator
from ware_ops_pipes.search.search import BayesianSearch, ExhaustiveSearch
from ware_ops_pipes.synthesis.runner import PipelineRunner


class _Space:
    def build(self):
        return ["a", "b", "c"]


class _Evaluator:
    def __init__(self):
        self.batches = []

    def evaluate_many(self, pipelines):
        self.batches.append(list(pipelines))
        return [3.0, 2.0, 1.0]


class _Task:
    def __init__(self, path):
        self.path = path

    def output(self):
        return {"summary": SimpleNamespace(path=str(self.path))}


class PipelineCoreTests(unittest.TestCase):
    def test_exhaustive_uses_one_batch(self):
        evaluator = _Evaluator()
        runner = PipelineRunner(_Space(), ExhaustiveSearch(), evaluator)
        self.assertEqual(runner.run(), [("a", 3.0), ("b", 2.0), ("c", 1.0)])
        self.assertEqual(evaluator.batches, [["a", "b", "c"]])

    def test_bayesian_search_is_deterministic_and_never_repeats(self):
        candidates = list(range(6))

        class Kernel:
            def __call__(self, features):
                return np.eye(len(features))

        evaluator = SimpleNamespace(evaluate=lambda candidate: float(candidate + 1))
        def run():
            return BayesianSearch(Kernel(), lambda candidate: candidate,
                                  budget=4, n_initial=2, seed=11).run(
                                      candidates, evaluator
                                  )
        first = run()
        self.assertEqual(first, run())
        self.assertEqual(len(first), 4)
        self.assertEqual(len({candidate for candidate, _ in first}), 4)

    @patch("ware_ops_pipes.execution.evaluator.luigi.interface.InterfaceLogging.setup")
    @patch("ware_ops_pipes.execution.evaluator.luigi.build")
    def test_luigi_evaluates_many_in_one_build(self, build, _logging):
        build.return_value.scheduling_succeeded = True
        evaluator = LuigiPipelineEvaluator(lambda task: float(task), workers=1)
        self.assertEqual(evaluator.evaluate_many([1, 2]), [1.0, 2.0])
        self.assertEqual(build.call_count, 1)
        self.assertEqual(build.call_args.args[0], [1, 2])

    def test_replay_reads_value_and_reports_missing_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            task = _Task(path)
            evaluator = ExistingResultEvaluator(SummaryValueReader(DistanceMetric()))
            with self.assertRaises(FileNotFoundError):
                evaluator.evaluate(task)
            path.write_text(json.dumps({"tours_summary": {"total_distance": 12.5}}))
            self.assertEqual(evaluator.evaluate(task), 12.5)

    def test_ranking_uses_only_selected_summaries(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            paths = []
            for name, value in (("selected", 10), ("stale", 1)):
                path = folder / f"{name}summary.json"
                path.write_text(json.dumps({
                    "routing_algo": name,
                    "tours_summary": {"total_distance": value},
                }))
                paths.append(path)
            ranker = RankingEvaluator(
                str(folder), "case", {"problem_class": "OBRP", "objective": "distance"},
                {"OBRP": {"objectives": ["distance"]}},
            )
            bo_path = folder / "ranking_bo.csv"
            ranking = ranker.evaluate(summary_paths=paths[:1], output_path=bo_path)
            self.assertEqual(len(ranking), 1)
            self.assertEqual(float(ranking.iloc[0]["value"]), 10.0)
            self.assertTrue(bo_path.exists())
            self.assertFalse((folder / "ranking_distance.csv").exists())


if __name__ == "__main__":
    unittest.main()
