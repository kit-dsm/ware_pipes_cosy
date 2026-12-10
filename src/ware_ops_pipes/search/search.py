"""Search policies over a finite set of candidate pipelines."""

import math
import random

import numpy as np


class ExhaustiveSearch:
    def run(self, pipelines, evaluator):
        pipelines = list(pipelines)
        values = evaluator.evaluate_many(pipelines)
        if len(values) != len(pipelines):
            raise ValueError("evaluator returned the wrong number of values")
        return list(zip(pipelines, values))


class BayesianSearch:
    """Finite-domain GP search using expected improvement without replacement."""

    def __init__(self, kernel, features, budget: int, n_initial: int = 3,
                 seed: int = 0, direction: str = "min"):
        if budget < 1 or n_initial < 1:
            raise ValueError("budget and n_initial must be positive")
        if direction not in {"min", "max"}:
            raise ValueError("direction must be 'min' or 'max'")
        self.kernel = kernel
        self.features = features
        self.budget = budget
        self.n_initial = n_initial
        self.seed = seed
        self.direction = direction

    def run(self, pipelines, evaluator):
        pipelines = list(pipelines)
        count = len(pipelines)
        if not count:
            return []
        budget = min(self.budget, count)
        trees = [self.features(pipeline) for pipeline in pipelines]
        matrix = np.asarray(self.kernel(trees), dtype=float)
        if matrix.shape != (count, count) or not np.isfinite(matrix).all():
            raise ValueError("kernel must return a finite square candidate matrix")
        matrix = (matrix + matrix.T) / 2

        initial = random.Random(self.seed).sample(
            range(count), min(self.n_initial, budget)
        )
        observed: list[int] = []
        values: list[float] = []
        for _ in range(budget):
            index = (initial[len(observed)] if len(observed) < len(initial)
                     else self._suggest(matrix, observed, values))
            value = float(evaluator.evaluate(pipelines[index]))
            if not math.isfinite(value):
                raise ValueError(f"Candidate {index} returned a non-finite objective")
            observed.append(index)
            values.append(value)
        return [(pipelines[index], value)
                for index, value in zip(observed, values)]

    def _suggest(self, matrix, observed, values) -> int:
        remaining = [index for index in range(len(matrix)) if index not in observed]
        sign = 1 if self.direction == "min" else -1
        losses = sign * np.asarray(values, dtype=float)
        mean = float(losses.mean())
        scale = float(losses.std()) or 1.0
        targets = (losses - mean) / scale

        covariance = matrix[np.ix_(observed, observed)]
        for jitter in (1e-8, 1e-6, 1e-4, 1e-2):
            try:
                cholesky = np.linalg.cholesky(
                    covariance + jitter * np.eye(len(observed))
                )
                break
            except np.linalg.LinAlgError:
                continue
        else:
            raise ValueError("kernel covariance is not positive semidefinite")

        cross = matrix[np.ix_(observed, remaining)]
        alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, targets))
        predicted = cross.T @ alpha
        projected = np.linalg.solve(cholesky, cross)
        variance = np.maximum(np.diag(matrix)[remaining] -
                              np.sum(projected ** 2, axis=0), 0.0)
        sigma = np.sqrt(variance)
        best = float(targets.min())
        improvement = best - predicted
        scores = []
        for delta, std in zip(improvement, sigma):
            if std < 1e-12:
                scores.append(max(float(delta), 0.0))
            else:
                z = float(delta / std)
                cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
                density = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
                scores.append(float(delta * cdf + std * density))
        return remaining[int(np.argmax(scores))]
