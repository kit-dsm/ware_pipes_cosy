"""Lean Bayesian optimisation over a finite set of candidate pipelines.

The loop below is fixed. Everything that varies between experiments is a
plug-in component, chosen by name in a configuration (see ``config.py``):

========================  ====================================================
component                 role
========================  ====================================================
``kernel``                similarity matrix between candidates (``kernel.py``)
``prior``                 warm-start mean from other instances (``priors.py``)
``similarity``            weights of those instances, e.g. by instance
                          features (``priors.py``)
``design``                candidates evaluated before the model is used
                          (``design.py``)
``acquisition``           score of every remaining candidate
                          (``acquisition.py``)
``cost_model``            predicted evaluation cost for cost-aware
                          acquisitions (``priors.py``)
========================  ====================================================

The surrogate is a GP on the candidate kernel matrix with mean function
``alpha + beta * prior``. Without a prior the mean is zero and the search is
plain finite-domain GP-EI.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


# --------------------------------------------------------------------------- #
# Data passed between the loop and its components
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SearchContext:
    """What a search may know besides the candidates of the current instance.

    ``history`` holds results of other instances (see :class:`priors.History`);
    ``instance`` is excluded from it, so replay over a set is leave-one-out.
    """

    history: Any = None
    instance: str | None = None
    instance_features: Mapping[str, float] | None = None


@dataclass
class SearchState:
    """Everything components may read while the search runs.

    Losses are objective values with the sign flipped for maximisation, so
    every component minimises.
    """

    keys: list[str]
    kernel_matrix: np.ndarray
    rng: random.Random
    budget: int
    cost_budget: float | None = None
    prior_mean: np.ndarray | None = None
    predicted_cost: np.ndarray | None = None
    observed: list[int] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    costs: list[float] = field(default_factory=list)

    @property
    def remaining(self) -> list[int]:
        seen = set(self.observed)
        return [index for index in range(len(self.keys)) if index not in seen]

    @property
    def spent_cost(self) -> float:
        return float(sum(self.costs))

    def budget_used(self) -> float:
        """Fraction of the budget spent, by cost if a cost budget is set."""
        if self.cost_budget:
            return min(self.spent_cost / self.cost_budget, 1.0)
        return len(self.observed) / max(self.budget, 1)


@dataclass(frozen=True)
class Posterior:
    """GP prediction for ``indices`` in standardised loss units."""

    indices: list[int]
    mean: np.ndarray
    std: np.ndarray
    best: float


@dataclass(frozen=True)
class Step:
    index: int
    candidate: Any
    value: float
    cost: float


# --------------------------------------------------------------------------- #
# Component interfaces
# --------------------------------------------------------------------------- #

class Kernel(Protocol):
    def __call__(self, features: Sequence[Any]) -> np.ndarray: ...


class Prior(Protocol):
    def mean(self, keys: Sequence[str], context: SearchContext) -> np.ndarray | None:
        """Prior loss per candidate in standardised units, or ``None``."""


class CostModel(Protocol):
    def predict(self, keys: Sequence[str], context: SearchContext) -> np.ndarray | None: ...


class Design(Protocol):
    def initial(self, state: SearchState) -> list[int]: ...


class Acquisition(Protocol):
    needs_model: bool

    def scores(self, state: SearchState, posterior: Posterior | None) -> np.ndarray:
        """Score per ``state.remaining`` index; the highest is evaluated next."""


# --------------------------------------------------------------------------- #
# Surrogate
# --------------------------------------------------------------------------- #

def _cholesky(matrix: np.ndarray) -> np.ndarray:
    for jitter in (1e-8, 1e-6, 1e-4, 1e-2):
        try:
            return np.linalg.cholesky(matrix + jitter * np.eye(len(matrix)))
        except np.linalg.LinAlgError:
            continue
    raise ValueError("kernel covariance is not positive semidefinite")


def _mean_function(targets: np.ndarray, prior: np.ndarray, ridge: float):
    """Fit ``alpha + beta * prior`` to the targets, shrunk towards (0, 1).

    The ridge keeps the prior's ordering with one or two observations and
    lets the data rescale (or switch off) the prior once there are more.
    """
    design = np.column_stack([np.ones_like(prior), prior])
    lhs = design.T @ design + ridge * np.eye(2)
    rhs = design.T @ targets + ridge * np.array([0.0, 1.0])
    alpha, beta = np.linalg.solve(lhs, rhs)
    return float(alpha), float(beta)


def gp_posterior(state: SearchState, indices: Sequence[int],
                 prior_ridge: float = 1.0) -> Posterior:
    """GP posterior for ``indices`` given the observations in ``state``."""
    indices = list(indices)
    observed = state.observed
    losses = np.asarray(state.losses, dtype=float)
    scale = float(losses.std()) or 1.0
    targets = (losses - float(losses.mean())) / scale

    if state.prior_mean is not None:
        alpha, beta = _mean_function(targets, state.prior_mean[observed], prior_ridge)
        mean_observed = alpha + beta * state.prior_mean[observed]
        mean_query = alpha + beta * state.prior_mean[indices]
    else:
        mean_observed = np.zeros(len(observed))
        mean_query = np.zeros(len(indices))

    matrix = state.kernel_matrix
    cholesky = _cholesky(matrix[np.ix_(observed, observed)])
    cross = matrix[np.ix_(observed, indices)]
    weights = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky,
                                                          targets - mean_observed))
    mean = mean_query + cross.T @ weights
    projected = np.linalg.solve(cholesky, cross)
    variance = np.maximum(np.diag(matrix)[indices] - np.sum(projected ** 2, axis=0), 0.0)
    return Posterior(indices, mean, np.sqrt(variance), float(targets.min()))


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #

class BayesianSearch:
    """Evaluate candidates one at a time, without replacement.

    ``features(candidate)`` gives what the kernel compares (a pipeline tree);
    ``key(candidate)`` identifies a candidate across instances for priors and
    cost models (default: ``str(features(candidate))``).

    Stops after ``budget`` evaluations or once ``cost_budget`` is spent. The
    cost of an evaluation is ``evaluator.cost(candidate)`` if the evaluator
    has that method and it returns a number, else the measured wall-clock
    time.
    """

    def __init__(self, kernel: Kernel, features: Callable[[Any], Any], budget: int,
                 design: Design, acquisition: Acquisition,
                 prior: Prior | None = None, cost_model: CostModel | None = None,
                 key: Callable[[Any], str] | None = None,
                 cost_budget: float | None = None, context: SearchContext | None = None,
                 seed: int = 0, direction: str = "min", prior_ridge: float = 1.0,
                 name: str = "bo"):
        if budget < 1:
            raise ValueError("budget must be positive")
        if direction not in {"min", "max"}:
            raise ValueError("direction must be 'min' or 'max'")
        self.kernel = kernel
        self.features = features
        self.budget = budget
        self.design = design
        self.acquisition = acquisition
        self.prior = prior
        self.cost_model = cost_model
        self.key = key
        self.cost_budget = cost_budget
        self.context = context or SearchContext()
        self.seed = seed
        self.direction = direction
        self.prior_ridge = prior_ridge
        self.name = name

    # Kept for reporting code that tags outputs with the initial design size.
    @property
    def n_initial(self) -> int:
        return getattr(self.design, "n", 0)

    def run(self, candidates, evaluator) -> list[tuple[Any, float]]:
        return [(step.candidate, step.value) for step in self.run_steps(candidates, evaluator)]

    def run_steps(self, candidates, evaluator) -> list[Step]:
        candidates = list(candidates)
        if not candidates:
            return []
        state = self._initial_state(candidates)
        sign = 1.0 if self.direction == "min" else -1.0
        initial = self.design.initial(state)
        steps = []
        while state.remaining and len(state.observed) < state.budget:
            if state.cost_budget is not None and state.spent_cost >= state.cost_budget:
                break
            index = (initial[len(state.observed)] if len(state.observed) < len(initial)
                     else self._suggest(state))
            value, cost = self._evaluate(evaluator, candidates[index])
            state.observed.append(index)
            state.losses.append(sign * value)
            state.costs.append(cost)
            steps.append(Step(index, candidates[index], value, cost))
        return steps

    def _initial_state(self, candidates) -> SearchState:
        features = [self.features(candidate) for candidate in candidates]
        keys = ([self.key(candidate) for candidate in candidates] if self.key
                else [str(feature) for feature in features])
        matrix = np.asarray(self.kernel(features), dtype=float)
        count = len(candidates)
        if matrix.shape != (count, count) or not np.isfinite(matrix).all():
            raise ValueError("kernel must return a finite square candidate matrix")
        state = SearchState(
            keys=keys, kernel_matrix=(matrix + matrix.T) / 2,
            rng=random.Random(self.seed), budget=min(self.budget, count),
            cost_budget=self.cost_budget,
        )
        if self.prior is not None:
            state.prior_mean = self.prior.mean(keys, self.context)
        if self.cost_model is not None:
            state.predicted_cost = self.cost_model.predict(keys, self.context)
        return state

    def _suggest(self, state: SearchState) -> int:
        remaining = state.remaining
        posterior = (gp_posterior(state, remaining, self.prior_ridge)
                     if self.acquisition.needs_model else None)
        scores = np.asarray(self.acquisition.scores(state, posterior), dtype=float)
        return remaining[int(np.argmax(scores))]

    @staticmethod
    def _evaluate(evaluator, candidate) -> tuple[float, float]:
        started = time.perf_counter()
        value = float(evaluator.evaluate(candidate))
        elapsed = time.perf_counter() - started
        if not math.isfinite(value):
            raise ValueError(f"Candidate {candidate!r} returned a non-finite objective")
        cost = evaluator.cost(candidate) if hasattr(evaluator, "cost") else None
        return value, float(elapsed if cost is None else cost)
