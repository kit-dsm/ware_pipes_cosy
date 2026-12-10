import unittest
from types import SimpleNamespace

import numpy as np

from ware_ops_pipes.search import ExhaustiveSearch, History, SearchContext, build_search, register
from ware_ops_pipes.search.acquisition import ExpectedImprovementPerCost
from ware_ops_pipes.search.core import Posterior, SearchState
from ware_ops_pipes.search.priors import FeatureRBFSimilarity, HistoryCostModel, HistoryPrior


def _history():
    # Candidate "a" is best on i1 and i2, "c" on i3; i3 is the large instance.
    records = []
    for instance, values in {"i1": (1, 2, 3), "i2": (1, 3, 2), "i3": (3, 2, 1)}.items():
        records += [(instance, key, value, cost)
                    for key, value, cost in zip("abc", values, (1.0, 1.0, 10.0))]
    features = {"i1": {"n_orders": 10}, "i2": {"n_orders": 12}, "i3": {"n_orders": 1000}}
    return History(records, features=features)


def _evaluator(values):
    return SimpleNamespace(evaluate=lambda key: values[key])


class SearchComponentTests(unittest.TestCase):
    def test_history_prior_leaves_the_current_instance_out(self):
        history = _history()
        prior = HistoryPrior(transform="z")
        on_i3 = prior.mean(list("abc"), SearchContext(history, "i3"))
        self.assertEqual(int(np.argmin(on_i3)), 0)  # only i1, i2 count
        on_i1 = prior.mean(list("abc"), SearchContext(history, "i1"))
        # i2 and i3 cancel out on "a"; "c" is mid on i2 and best on i3.
        np.testing.assert_allclose(on_i1, [0.0, 0.6124, -0.6124], atol=1e-4)

    def test_unseen_candidates_get_an_average_prior(self):
        prior = HistoryPrior().mean(["a", "b", "new"], SearchContext(_history(), "i1"))
        self.assertEqual(prior[2], 0.0)

    def test_feature_similarity_prefers_similar_instances(self):
        history = _history()
        weights = FeatureRBFSimilarity(lengthscale=0.5).weights(
            history, history.rows_except("i1"), SearchContext(history, "i1"))
        self.assertGreater(weights[0], weights[1])  # i2 is closer to i1 than i3

    def test_cost_model_is_relative_to_each_instance(self):
        cost = HistoryCostModel().predict(list("abc"), SearchContext(_history(), "i1"))
        np.testing.assert_allclose(cost, [1.0, 1.0, 10.0])

    def test_cost_cooling_reaches_plain_ei_when_budget_is_spent(self):
        state = SearchState(list("ab"), np.eye(2), rng=None, budget=2,
                            predicted_cost=np.array([1.0, 10.0]), observed=[0, 1])
        posterior = Posterior([0, 1], np.array([0.0, -1.0]), np.ones(2), 0.0)
        cooled = ExpectedImprovementPerCost().scores(state, posterior)
        self.assertGreater(cooled[1], cooled[0])

    def test_warm_start_evaluates_the_prior_best_first(self):
        search = build_search(
            {"design": {"name": "prior", "n": 1}, "prior": "history", "budget": 1,
             "kernel": "identity"},
            features=lambda key: key, context=SearchContext(_history(), "i3"))
        result = search.run(list("abc"), _evaluator({"a": 3.0, "b": 2.0, "c": 1.0}))
        self.assertEqual(result, [("a", 3.0)])

    def test_cost_budget_stops_the_search(self):
        evaluator = SimpleNamespace(evaluate=lambda key: 1.0, cost=lambda key: 2.0)
        search = build_search({"budget": 10, "cost_budget": 3.0, "kernel": "identity",
                               "design": {"name": "random", "n": 1}},
                              features=lambda key: key)
        self.assertEqual(len(search.run(list("abcd"), evaluator)), 2)

    def test_exhaustive_policy_and_unknown_settings(self):
        self.assertIsInstance(build_search({"policy": "exhaustive"}, features=str),
                              ExhaustiveSearch)
        with self.assertRaises(ValueError):
            build_search({"kernal": "subtree"}, features=str)
        with self.assertRaises(ValueError):
            build_search({"acquisition": "nope"}, features=str)

    def test_registered_components_are_usable_by_name(self):
        @register("acquisition", "test_last")
        class Last:
            needs_model = False

            def scores(self, state, posterior):
                return np.arange(len(state.remaining), dtype=float)

        search = build_search({"budget": 3, "acquisition": "test_last", "kernel": "identity",
                               "design": {"name": "random", "n": 1}},
                              features=lambda key: key, seed=0)
        order = [key for key, _ in search.run(list("abcd"), _evaluator(dict.fromkeys("abcd", 0.0)))]
        remaining = [key for key in "abcd" if key != order[0]]
        self.assertEqual(order[1:], [remaining[-1], remaining[-2]])


if __name__ == "__main__":
    unittest.main()
