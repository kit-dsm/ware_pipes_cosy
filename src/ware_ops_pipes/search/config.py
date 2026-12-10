"""Build searches from plain configurations.

A configuration is a mapping (e.g. loaded from YAML). Each component is
given as a name or as ``{"name": ..., **parameters}``::

    name: bo_warm_features
    budget: 10
    design: {name: prior, n: 1}
    kernel: {name: subtree, include_labels: true}
    prior:
      name: history
      transform: rank
      similarity: {name: rbf, features: [n_orders, n_aisles], lengthscale: 1.0}
    acquisition: ei

Omitted components take the defaults in :data:`DEFAULTS`. New components are
plugged in with :func:`register`; nothing else needs to change::

    @register("kernel", "my_kernel")
    class MyKernel: ...

Domain glue that is not an experimental choice (how to turn a candidate into
a tree, the optimisation direction, the seed and the instance context) is
passed to :func:`build_search` directly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from . import acquisition, design, kernel, priors
from .core import BayesianSearch, SearchContext
from .search import ExhaustiveSearch

KINDS = ("kernel", "prior", "similarity", "design", "acquisition", "cost_model")
REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {kind: {} for kind in KINDS}

DEFAULTS = {
    "budget": 10,
    "cost_budget": None,
    "design": {"name": "random", "n": 3},
    "kernel": {"name": "subtree"},
    "prior": None,
    "acquisition": "ei",
    "cost_model": None,
    "prior_ridge": 1.0,
}


def register(kind: str, name: str):
    if kind not in REGISTRY:
        raise ValueError(f"Unknown component kind {kind!r}; expected one of {KINDS}")

    def decorate(factory):
        REGISTRY[kind][name] = factory
        return factory
    return decorate


def build(kind: str, spec):
    """Instantiate one component from ``None``, a name, or a mapping."""
    if spec is None:
        return None
    if isinstance(spec, str):
        name, params = spec, {}
    else:
        params = dict(spec)
        name = params.pop("name")
    try:
        factory = REGISTRY[kind][name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY[kind]))
        raise ValueError(f"Unknown {kind} {name!r}; registered: {known}") from None
    return factory(**params)


def build_search(config: Mapping[str, Any], *, features: Callable[[Any], Any],
                 direction: str = "min", seed: int = 0,
                 context: SearchContext | None = None,
                 key: Callable[[Any], str] | None = None):
    """Build the search a configuration describes.

    ``{"policy": "exhaustive"}`` gives :class:`ExhaustiveSearch`; anything
    else a :class:`BayesianSearch` assembled from registered components.
    """
    if config.get("policy") == "exhaustive":
        return ExhaustiveSearch()
    unknown = set(config) - set(DEFAULTS) - {"name", "policy"}
    if unknown:
        raise ValueError(f"Unknown search configuration keys: {sorted(unknown)}")
    settings = {**DEFAULTS, **config}
    return BayesianSearch(
        kernel=build("kernel", settings["kernel"]),
        features=features,
        budget=int(settings["budget"]),
        design=build("design", settings["design"]),
        acquisition=build("acquisition", settings["acquisition"]),
        prior=build("prior", settings["prior"]),
        cost_model=build("cost_model", settings["cost_model"]),
        key=key,
        cost_budget=settings["cost_budget"],
        context=context,
        seed=seed,
        direction=direction,
        prior_ridge=float(settings["prior_ridge"]),
        name=str(config.get("name", "bo")),
    )


# --------------------------------------------------------------------------- #
# Built-in components
# --------------------------------------------------------------------------- #

register("kernel", "subtree")(kernel.OrderedRootedSubtreeKernel)
register("kernel", "identity")(kernel.IdentityKernel)

register("design", "random")(design.RandomDesign)
register("design", "prior")(design.PriorDesign)

register("acquisition", "ei")(acquisition.ExpectedImprovement)
register("acquisition", "ei_per_cost")(acquisition.ExpectedImprovementPerCost)
register("acquisition", "lcb")(acquisition.LowerConfidenceBound)
register("acquisition", "posterior_mean")(acquisition.PosteriorMean)
register("acquisition", "prior_order")(acquisition.PriorOrder)
register("acquisition", "random")(acquisition.RandomOrder)

register("similarity", "uniform")(priors.UniformSimilarity)
register("similarity", "rbf")(priors.FeatureRBFSimilarity)
register("similarity", "nearest")(priors.NearestInstances)
register("similarity", "group")(priors.GroupSimilarity)


@register("similarity", "product")
def _product_similarity(parts):
    return priors.ProductSimilarity([build("similarity", part) for part in parts])


@register("prior", "history")
def _history_prior(transform: str = "rank", similarity=None, min_instances: int = 1):
    return priors.HistoryPrior(transform, build("similarity", similarity), min_instances)


register("cost_model", "history")(priors.HistoryCostModel)
