"""Small, template-independent pipeline search orchestrator."""

import time


class PipelineRunner:
    """Build candidates, then let a strategy evaluate the chosen candidates.

    ``space.build()`` returns a finite list. ``strategy.run(candidates,
    evaluator)`` returns ``(pipeline, objective_value)`` pairs.
    """

    def __init__(self, space, strategy, evaluator):
        self.space = space
        self.strategy = strategy
        self.evaluator = evaluator
        self.timings = {}

    def run(self):
        started = time.perf_counter()
        candidates = self.space.build()
        self.timings["build_pipelines"] = time.perf_counter() - started
        started = time.perf_counter()
        results = self.strategy.run(candidates, self.evaluator)
        self.timings["run_pipelines"] = time.perf_counter() - started
        return results
