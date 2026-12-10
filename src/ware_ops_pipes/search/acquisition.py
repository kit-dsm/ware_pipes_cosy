"""Acquisition functions: score every remaining candidate, highest goes next.

Besides model-based acquisitions this module holds the baselines as
acquisitions, so that random search and "reuse what worked elsewhere" run
through the same loop and the same evaluation code as BO.
"""

from __future__ import annotations

import math

import numpy as np

from .core import Posterior, SearchState


def expected_improvement(posterior: Posterior, xi: float = 0.0) -> np.ndarray:
    improvement = posterior.best - posterior.mean - xi
    scores = np.maximum(improvement, 0.0)
    positive = posterior.std >= 1e-12
    z = improvement[positive] / posterior.std[positive]
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    density = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    scores[positive] = improvement[positive] * cdf + posterior.std[positive] * density
    return scores


class ExpectedImprovement:
    needs_model = True

    def __init__(self, xi: float = 0.0):
        self.xi = xi

    def scores(self, state: SearchState, posterior: Posterior) -> np.ndarray:
        return expected_improvement(posterior, self.xi)


class ExpectedImprovementPerCost:
    """EI divided by predicted cost ** exponent (EIps, Snoek et al. 2012).

    With ``cooling`` the exponent decays to zero as the budget is spent
    (CArBO, Lee et al. 2020): cheap candidates first, plain EI at the end.
    Without a cost model this is plain EI.
    """

    needs_model = True

    def __init__(self, exponent: float = 1.0, cooling: bool = True, xi: float = 0.0):
        self.exponent = exponent
        self.cooling = cooling
        self.xi = xi

    def scores(self, state: SearchState, posterior: Posterior) -> np.ndarray:
        ei = expected_improvement(posterior, self.xi)
        if state.predicted_cost is None:
            return ei
        exponent = self.exponent * ((1 - state.budget_used()) if self.cooling else 1.0)
        cost = np.maximum(state.predicted_cost[posterior.indices], 1e-9)
        return ei / cost ** exponent


class LowerConfidenceBound:
    needs_model = True

    def __init__(self, beta: float = 2.0):
        self.beta = beta

    def scores(self, state: SearchState, posterior: Posterior) -> np.ndarray:
        return -(posterior.mean - self.beta * posterior.std)


class PosteriorMean:
    """Pure exploitation of the surrogate."""

    needs_model = True

    def scores(self, state: SearchState, posterior: Posterior) -> np.ndarray:
        return -posterior.mean


class PriorOrder:
    """Evaluate in the order of the warm-start prior, ignoring observations.

    With a history prior this is "reuse the pipelines that ranked best on
    other instances": the transfer-only baseline BO has to beat. Ties and a
    missing prior fall back to random order.
    """

    needs_model = False

    def scores(self, state: SearchState, posterior: Posterior | None) -> np.ndarray:
        remaining = state.remaining
        noise = np.array([state.rng.random() for _ in remaining]) * 1e-9
        if state.prior_mean is None:
            return noise
        return -state.prior_mean[remaining] + noise


class RandomOrder:
    needs_model = False

    def scores(self, state: SearchState, posterior: Posterior | None) -> np.ndarray:
        return np.array([state.rng.random() for _ in state.remaining])
