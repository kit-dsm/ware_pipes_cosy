"""Exhaustive search: evaluate every candidate (in one batch).

Model-based search lives in ``core.py``; build either with
``config.build_search``.
"""


class ExhaustiveSearch:
    def run(self, pipelines, evaluator):
        pipelines = list(pipelines)
        values = evaluator.evaluate_many(pipelines)
        if len(values) != len(pipelines):
            raise ValueError("evaluator returned the wrong number of values")
        return list(zip(pipelines, values))
