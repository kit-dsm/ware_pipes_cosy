"""Represent a warehouse CoSy pipeline as a tree for structure-based search.

The tree has one node per algorithmic stage. Its root is the last stage
(e.g. routing) and each node's children are an optional ``Config`` node
followed by the stages it depends on, so a plain chain
``item assignment -> batching -> routing`` becomes::

    RoutingAlgorithm(
        BatchingAlgorithm(Config(...), ItemAssignmentAlgorithm)
    )

Live search builds the tree from Luigi task instances
(:func:`pipeline_to_tree`); replay of stored results builds it from the
recorded task class names (:func:`stage_chain_to_tree`). Both use
:func:`component_node`, so a surrogate fitted in replay sees exactly the
trees it would see live.
"""

from collections.abc import Sequence

from cosy.core.tree import Tree

from ware_ops_pipes.pipelines.templates.cosy_template import (
    AbstractResultAggregation, AlgorithmRunConfig, InstanceLoader, LayoutLoader,
)


_INFRASTRUCTURE = (AbstractResultAggregation, AlgorithmRunConfig,
                   InstanceLoader, LayoutLoader)
_NON_CONFIG_KEYS = {"class_name", "component_name", "type"}


def component_node(component: type, children: Sequence[Tree[str]] = ()) -> Tree[str]:
    """Build the node for one pipeline stage from its CoSy component class.

    The label is the wrapped algorithm class (``algo_cls``), so components that
    only differ in configuration share a label and differ in their ``Config``.
    """
    children = list(children)
    card = getattr(component, "algorithm_card", None)
    if card is not None:
        values = {key: value for key, value in (card.implementation or {}).items()
                  if key not in _NON_CONFIG_KEYS}
        if values:
            children.insert(0, Tree("Config", [
                Tree(key, [Tree(str(item)) for item in value]
                     if isinstance(value, (tuple, list)) else [Tree(str(value))])
                for key, value in sorted(values.items())
            ]))
    algorithm = getattr(component, "algo_cls", None)
    label = algorithm.__name__ if algorithm is not None else component.__name__
    return Tree(label, children)


def stage_chain_to_tree(components: Sequence[type]) -> Tree[str]:
    """Build the tree of a linear pipeline from its stage components, first stage first."""
    tree = None
    for component in components:
        tree = component_node(component, [tree] if tree is not None else [])
    if tree is None:
        raise ValueError("A pipeline needs at least one algorithmic stage")
    return tree


def pipeline_to_tree(pipeline, cards_by_name=None) -> Tree[str]:
    """Build the tree of a live pipeline by walking its Luigi dependencies.

    ``cards_by_name`` is unused and kept for call-site compatibility.
    """
    def build(task) -> list[Tree[str]]:
        children = [tree for dependency in task.requires().values()
                    for tree in build(dependency)]
        if isinstance(task, _INFRASTRUCTURE):
            return children
        return [component_node(type(task), children)]

    roots = build(pipeline)
    if len(roots) != 1:
        raise ValueError(f"Expected one algorithmic root, got {len(roots)}")
    return roots[0]
