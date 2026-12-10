"""Initial designs: candidates evaluated before the surrogate is consulted."""

from __future__ import annotations

from .core import SearchState


class RandomDesign:
    """``n`` candidates drawn uniformly (seeded, so runs are reproducible)."""

    def __init__(self, n: int = 3):
        if n < 1:
            raise ValueError("an initial design needs at least one candidate")
        self.n = n

    def initial(self, state: SearchState) -> list[int]:
        # The design is drawn first from the search's fresh seeded generator,
        # so for the same seed it matches the original BayesianSearch.
        count = len(state.keys)
        return state.rng.sample(range(count), min(self.n, state.budget, count))


class PriorDesign:
    """The ``n`` candidates the warm-start prior rates best.

    Falls back to :class:`RandomDesign` when there is no prior (e.g. no
    history for this instance set).
    """

    def __init__(self, n: int = 1):
        if n < 1:
            raise ValueError("an initial design needs at least one candidate")
        self.n = n

    def initial(self, state: SearchState) -> list[int]:
        if state.prior_mean is None:
            return RandomDesign(self.n).initial(state)
        tie_break = [state.rng.random() for _ in state.keys]
        order = sorted(range(len(state.keys)),
                       key=lambda index: (state.prior_mean[index], tie_break[index]))
        return order[:min(self.n, state.budget)]
