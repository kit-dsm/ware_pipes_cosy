"""Traversal of synthesized CoSy-Luigi pipelines."""


def walk(*roots) -> list:
    """Return every task reachable from ``roots``, each once, depth-first pre-order.

    Dependencies are read from the declared task parameters rather than from
    ``CoSyLuigiTask.requires()``, which reflects over every attribute and is
    slow when constraints run for many candidate pipelines during synthesis.
    """
    seen: set[int] = set()
    result = []
    stack = list(reversed(roots))
    while stack:
        task = stack.pop()
        if id(task) in seen:
            continue
        seen.add(id(task))
        result.append(task)
        names = type(task)._requirements()
        stack.extend(getattr(task, name) for name in reversed(names))
    return result
