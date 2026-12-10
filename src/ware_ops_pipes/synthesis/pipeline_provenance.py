from __future__ import annotations

from ware_ops_pipes.pipelines.graph import walk
from ware_ops_pipes.pipelines.io_helpers import load_pickle


# Output key of each stage's solution -> stage name used in summaries.
_SOL_KEY_TO_STAGE = {
    "item_assignment_sol": "item_assignment",
    "batching_sol": "batching",
    "routing_sol": "routing",
    "scheduling_sol": "scheduling",
}


def collect_from_graph(task) -> dict[str, dict]:
    """Collect every stage's solution and provenance from a finished pipeline.

    Returns a dict keyed by stage name, for example:

        {
            "item_assignment": {
                "stage": "item_assignment",
                "task_class": "GreedyIA",
                "algo": "GreedyItemAssignment",
                "time": 0.003,
                "solution": <ItemAssignmentSolution>,
                "target_path": ".../item_assignment_sol.pkl",
                "algo_fingerprint": "...",
                "own_fingerprint": "...",
                "chain_fingerprint": "...",
                "config": None,
            },
            "batching": { ... },
            "routing":  { ... },
        }

    Fingerprint semantics:

        algo_fingerprint:
            fingerprint of the base algorithm implementation

        own_fingerprint:
            fingerprint of the configured component itself

        chain_fingerprint:
            fingerprint of this component plus all upstream components
    """
    result: dict[str, dict] = {}
    for stage_task in walk(task):
        outputs = stage_task.output() or {}
        for sol_key, stage_name in _SOL_KEY_TO_STAGE.items():
            target = outputs.get(sol_key)
            if target is None or not target.exists():
                continue
            result[stage_name] = _stage_entry(stage_task, stage_name, target.path)
            break
    return result


def _stage_entry(task, stage_name: str, path: str) -> dict:
    """Only stage tasks (BaseComponent subclasses) produce solution outputs."""
    sol = load_pickle(path)
    if isinstance(sol, list):
        algo = sol[0].algo_name if sol else "unknown"
        time = sum(s.execution_time for s in sol)
    else:
        algo = getattr(sol, "algo_name", type(sol).__name__)
        time = getattr(sol, "execution_time", 0.0)
    return {
        "stage": stage_name,
        "task_class": type(task).__name__,
        "algo": algo,
        "time": time,
        "solution": sol,
        "target_path": path,
        "algo_fingerprint": task.algo_fingerprint() or None,
        "own_fingerprint": task.own_fingerprint() or None,
        "chain_fingerprint": task.chain_fingerprint() or None,
        "config": task.config_fingerprint_payload() or None,
    }
