"""Execution and replay share the same task-to-value reader."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import luigi


class PipelineEvaluator(Protocol):
    def evaluate(self, pipeline: Any) -> float: ...

    def evaluate_many(self, pipelines: Sequence[Any]) -> list[float]: ...


class LuigiPipelineEvaluator:
    def __init__(self, read_value: Callable[[Any], float], workers: int = 1):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.read_value = read_value
        self.workers = workers

    def evaluate(self, pipeline) -> float:
        return self.evaluate_many([pipeline])[0]

    def evaluate_many(self, pipelines) -> list[float]:
        pipelines = list(pipelines)
        if not pipelines:
            return []
        luigi.interface.InterfaceLogging.setup(type("LogOptions", (), {
            "background": None, "logdir": None,
            "logging_conf_file": None, "log_level": "DEBUG",
        }))
        result = luigi.build(
            pipelines, local_scheduler=True, workers=self.workers,
            detailed_summary=True,
        )
        if not result.scheduling_succeeded:
            raise RuntimeError("Luigi did not schedule all pipeline tasks successfully")
        return [self.read_value(pipeline) for pipeline in pipelines]


class ExistingResultEvaluator:
    def __init__(self, read_value: Callable[[Any], float]):
        self.read_value = read_value

    def evaluate(self, pipeline) -> float:
        return self.read_value(pipeline)

    def evaluate_many(self, pipelines) -> list[float]:
        return [self.evaluate(pipeline) for pipeline in pipelines]
