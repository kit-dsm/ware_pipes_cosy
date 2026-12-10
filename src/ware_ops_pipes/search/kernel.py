from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from cosy.core.tree import Tree


class OrderedRootedSubtreeKernel:
    """Count kernel over pipeline trees.

    Each tree is turned into a bag of features and the kernel is the
    (optionally cosine-normalised) dot product of the two bags:

    * node labels (``include_labels``): every algorithm or configuration value
      that occurs anywhere in the tree, i.e. a Weisfeiler-Lehman kernel at
      depth 0;
    * complete rooted subtrees: every node together with everything below it,
      so pipelines score higher the longer their identical upstream chain.

    The label features matter because the final stage (e.g. routing) is the
    root of the tree: as a subtree it only ever appears as the whole tree.
    Without labels, two pipelines that share their router but differ in
    batching look no more similar than two unrelated pipelines.

    Note that a configuration value such as ``routing_class:
    RatliffRosenthalRouting`` shares its label with the router of the same
    name, which is intended: both mean "this pipeline uses that router".
    """

    def __init__(self, normalize: bool = True, include_labels: bool = True):
        self.normalize = normalize
        self.include_labels = include_labels
        self._feature_cache: dict[Tree, Counter] = {}

    def __call__(
        self,
        X: Sequence[Tree],
        Y: Sequence[Tree] | None = None,
    ) -> np.ndarray:
        if Y is None:
            Y = X

        X_features = [self._features(tree) for tree in X]
        Y_features = [self._features(tree) for tree in Y]

        K = np.empty((len(X), len(Y)), dtype=float)

        for i, x_features in enumerate(X_features):
            for j, y_features in enumerate(Y_features):
                K[i, j] = self._dot(x_features, y_features)

        if not self.normalize:
            return K

        x_norms = np.array(
            [self._dot(features, features) for features in X_features],
            dtype=float,
        )
        y_norms = np.array(
            [self._dot(features, features) for features in Y_features],
            dtype=float,
        )

        denominator = np.sqrt(np.outer(x_norms, y_norms))

        return np.divide(
            K,
            denominator,
            out=np.zeros_like(K),
            where=denominator > 0,
        )

    def _features(self, tree: Tree) -> Counter:
        cached = self._feature_cache.get(tree)
        if cached is not None:
            return cached

        _, features = self._signature_and_features(tree)
        self._feature_cache[tree] = features

        return features

    def _signature_and_features(self, tree: Tree):
        child_results = [
            self._signature_and_features(child)
            for child in tree.children
        ]

        child_signatures = tuple(
            signature
            for signature, _ in child_results
        )

        signature = (
            tree.root,
            child_signatures,
        )

        features = Counter({("subtree", signature): 1})
        if self.include_labels:
            features[("label", tree.root)] += 1

        for _, child_features in child_results:
            features.update(child_features)

        return signature, features

    @staticmethod
    def _dot(a: Counter, b: Counter) -> float:
        # Iterate over the smaller Counter.
        if len(a) > len(b):
            a, b = b, a

        return float(
            sum(count * b.get(feature, 0)
                for feature, count in a.items())
        )


class IdentityKernel:
    """No similarity between distinct candidates.

    Ablation for the tree kernel: with it the GP learns nothing about
    unobserved candidates, so only the prior (if any) guides the search.
    """

    def __call__(self, X: Sequence[Tree], Y: Sequence[Tree] | None = None) -> np.ndarray:
        if Y is None:
            return np.eye(len(X))
        return np.array([[float(x == y) for y in Y] for x in X])
