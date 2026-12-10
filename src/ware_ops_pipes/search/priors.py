"""Warm starts: what earlier instances say about the current candidates.

* :class:`History` stores results of earlier instances as an
  instance x candidate matrix (candidates matched by key, by default the
  pipeline tree as a string, so live search and replay agree).
* A *prior* turns the history into a prior loss per current candidate. It
  becomes the GP mean function (see ``core.gp_posterior``) and can drive the
  ``prior`` design and the ``prior_order`` acquisition.
* A *similarity* weights the earlier instances, e.g. by instance features,
  so that similar instances count more.
* A *cost model* predicts relative evaluation cost for cost-aware
  acquisitions.
"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import NormalDist

import numpy as np

from .core import SearchContext


class History:
    """Losses and costs of earlier instances, one row per instance.

    ``records`` are ``(instance, key, value, cost)``; repeated pairs are
    averaged. ``features`` maps instances to numeric descriptors and
    ``groups`` to a group label (e.g. the instance set) for similarities.
    """

    def __init__(self, records: Iterable[tuple[str, str, float, float | None]],
                 direction: str = "min",
                 features: Mapping[str, Mapping[str, float]] | None = None,
                 groups: Mapping[str, str] | None = None):
        sign = 1.0 if direction == "min" else -1.0
        values = defaultdict(list)
        costs = defaultdict(list)
        for instance, key, value, cost in records:
            values[instance, key].append(sign * float(value))
            if cost is not None and math.isfinite(float(cost)):
                costs[instance, key].append(float(cost))
        self.instances = sorted({instance for instance, _ in values})
        self.keys = sorted({key for _, key in values})
        self._row = {instance: row for row, instance in enumerate(self.instances)}
        self._column = {key: column for column, key in enumerate(self.keys)}
        self.losses = np.full((len(self.instances), len(self.keys)), np.nan)
        self.costs = np.full_like(self.losses, np.nan)
        for (instance, key), items in values.items():
            self.losses[self._row[instance], self._column[key]] = np.mean(items)
        for (instance, key), items in costs.items():
            self.costs[self._row[instance], self._column[key]] = np.mean(items)
        self.features = {name: dict(items) for name, items in (features or {}).items()}
        self.groups = dict(groups or {})

    @classmethod
    def from_frame(cls, frame, instance: str, key: str, value: str,
                   cost: str | None = None, features: Sequence[str] = (),
                   group: str | None = None, direction: str = "min") -> "History":
        """Build from a results table, one row per (instance, candidate)."""
        records = zip(frame[instance], frame[key], frame[value],
                      frame[cost] if cost else [None] * len(frame))
        per_instance = frame.drop_duplicates(instance).set_index(instance)
        feature_map = {name: {column: float(row[column]) for column in features
                              if _is_number(row[column])}
                       for name, row in per_instance.iterrows()}
        groups = per_instance[group].astype(str).to_dict() if group else None
        return cls(records, direction, feature_map, groups)

    def rows_except(self, instance: str | None) -> list[int]:
        return [row for name, row in self._row.items() if name != instance]

    def columns(self, keys: Sequence[str]) -> np.ndarray:
        """Column of every key, -1 where the history never saw it."""
        return np.array([self._column.get(key, -1) for key in keys])

    def submatrix(self, matrix: np.ndarray, rows: Sequence[int],
                  keys: Sequence[str]) -> np.ndarray:
        columns = self.columns(keys)
        result = np.full((len(rows), len(keys)), np.nan)
        known = columns >= 0
        if len(rows) and known.any():
            result[:, known] = matrix[np.ix_(rows, columns[known])]
        return result


def _is_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# Similarities between instances
# --------------------------------------------------------------------------- #

class UniformSimilarity:
    def weights(self, history: History, rows: Sequence[int],
                context: SearchContext) -> np.ndarray:
        return np.ones(len(rows))


class _FeatureDistance:
    """Distance on standardised (optionally log-transformed) features."""

    def __init__(self, features: Sequence[str] | None = None, log: bool = True):
        self.features = list(features) if features else None
        self.log = log

    def distances(self, history: History, rows: Sequence[int],
                  context: SearchContext) -> np.ndarray | None:
        current = context.instance_features or history.features.get(context.instance)
        if not current:
            return None
        names = self.features or sorted(current)
        names = [name for name in names if _is_number(current.get(name))]
        if not names:
            return None
        table = np.array([[history.features.get(history.instances[row], {}).get(name, np.nan)
                           for name in names] for row in rows], dtype=float)
        point = np.array([float(current[name]) for name in names])
        if self.log:
            table, point = np.log1p(np.abs(table)), np.log1p(np.abs(point))
        # Instances without any of the features get an infinite distance.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            centre = np.nanmean(table, axis=0)
            spread = np.nanstd(table, axis=0)
            spread[~(spread > 0)] = 1.0
            scaled = (table - centre) / spread
            scaled_point = (point - centre) / spread
            squared = np.nanmean((scaled - scaled_point) ** 2, axis=1)
        return np.where(np.isnan(squared), np.inf, squared)


class FeatureRBFSimilarity(_FeatureDistance):
    """``exp(-d^2 / (2 lengthscale^2))`` on standardised instance features."""

    def __init__(self, features: Sequence[str] | None = None,
                 lengthscale: float = 1.0, log: bool = True):
        super().__init__(features, log)
        self.lengthscale = lengthscale

    def weights(self, history, rows, context) -> np.ndarray:
        squared = self.distances(history, rows, context)
        if squared is None:
            return np.ones(len(rows))
        return np.exp(-squared / (2 * self.lengthscale ** 2))


class NearestInstances(_FeatureDistance):
    """Weight 1 for the ``k`` instances with the closest features, else 0."""

    def __init__(self, k: int = 10, features: Sequence[str] | None = None,
                 log: bool = True):
        super().__init__(features, log)
        self.k = k

    def weights(self, history, rows, context) -> np.ndarray:
        squared = self.distances(history, rows, context)
        if squared is None:
            return np.ones(len(rows))
        weights = np.zeros(len(rows))
        weights[np.argsort(squared, kind="stable")[:self.k]] = 1.0
        return weights


class GroupSimilarity:
    """Weight 1 for instances of the same group (instance set), else ``other``."""

    def __init__(self, other: float = 0.1):
        self.other = other

    def weights(self, history, rows, context) -> np.ndarray:
        group = history.groups.get(context.instance)
        return np.array([1.0 if history.groups.get(history.instances[row]) == group
                         else self.other for row in rows])


class ProductSimilarity:
    def __init__(self, parts: Sequence):
        self.parts = list(parts)

    def weights(self, history, rows, context) -> np.ndarray:
        weights = np.ones(len(rows))
        for part in self.parts:
            weights = weights * part.weights(history, rows, context)
        return weights


# --------------------------------------------------------------------------- #
# Priors and cost models
# --------------------------------------------------------------------------- #

def _normal_scores(row: np.ndarray) -> np.ndarray:
    """Rank-based normal scores of the finite entries of ``row``."""
    result = np.full_like(row, np.nan)
    finite = np.flatnonzero(np.isfinite(row))
    if len(finite) == 0:
        return result
    order = row[finite].argsort(kind="stable").argsort(kind="stable")
    normal = NormalDist()
    result[finite] = [normal.inv_cdf((rank + 0.5) / len(finite)) for rank in order]
    return result


class HistoryPrior:
    """Weighted mean of standardised losses on earlier instances.

    Losses are standardised per earlier instance over the *current*
    candidates (``transform`` ``"z"``: z-scores, ``"rank"``: rank-based
    normal scores, robust to outliers), then averaged with the similarity
    weights. Candidates the history never saw get 0, i.e. "average".
    """

    def __init__(self, transform: str = "rank", similarity=None, min_instances: int = 1):
        if transform not in {"z", "rank"}:
            raise ValueError("transform must be 'z' or 'rank'")
        self.transform = transform
        self.similarity = similarity or UniformSimilarity()
        self.min_instances = min_instances

    def mean(self, keys: Sequence[str], context: SearchContext) -> np.ndarray | None:
        history = context.history
        if history is None:
            return None
        rows = history.rows_except(context.instance)
        losses = history.submatrix(history.losses, rows, keys)
        usable = np.isfinite(losses).sum(axis=1) >= 2
        rows = [row for row, keep in zip(rows, usable) if keep]
        losses = losses[usable]
        if len(rows) < self.min_instances:
            return None
        if self.transform == "z":
            centre = np.nanmean(losses, axis=1, keepdims=True)
            spread = np.nanstd(losses, axis=1, keepdims=True)
            spread[~(spread > 0)] = 1.0
            scores = (losses - centre) / spread
        else:
            scores = np.vstack([_normal_scores(row) for row in losses])
        weights = self.similarity.weights(history, rows, context)[:, None]
        present = np.isfinite(scores)
        total = (weights * present).sum(axis=0)
        weighted = np.where(present, scores, 0.0) * weights
        return np.divide(weighted.sum(axis=0), total,
                         out=np.zeros(len(keys)), where=total > 0)


class HistoryCostModel:
    """Relative cost per candidate: geometric mean over earlier instances of
    its cost divided by that instance's median cost. Unseen candidates get 1.
    """

    def predict(self, keys: Sequence[str], context: SearchContext) -> np.ndarray | None:
        history = context.history
        if history is None:
            return None
        rows = history.rows_except(context.instance)
        costs = history.submatrix(history.costs, rows, keys)
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            logs = np.log(np.where(costs > 0, costs, np.nan))
            logs = logs - np.nanmedian(logs, axis=1, keepdims=True)
        present = np.isfinite(logs)
        counts = present.sum(axis=0)
        mean = np.divide(np.where(present, logs, 0.0).sum(axis=0), counts,
                         out=np.zeros(len(keys)), where=counts > 0)
        return np.exp(mean)
