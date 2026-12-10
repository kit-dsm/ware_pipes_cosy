"""Search over finite sets of synthesized pipelines.

Entry point: :func:`build_search` assembles a search from a configuration of
pluggable components (see ``config.py``).
"""

from .config import REGISTRY, build, build_search, register
from .core import BayesianSearch, SearchContext
from .priors import History
from .search import ExhaustiveSearch

__all__ = ["REGISTRY", "BayesianSearch", "ExhaustiveSearch", "History",
           "SearchContext", "build", "build_search", "register"]
