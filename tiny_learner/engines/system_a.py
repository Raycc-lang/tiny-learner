"""System A engine: a thin shim over the core scalar-graph autodiff.

System A is the default engine and the code the blog series teaches: autodiff
with SCALAR-level graph nodes (``tiny_learner.dual``) and tensors as nested lists
(``tiny_learner.tensor``). This module just re-exports the ``ENGINE_INTERFACE``
names so System A can be selected and driven through the same interface as the
tensor-node engines. No logic lives here.
"""

from tiny_learner.dual import nabla, get_r
from tiny_learner.tensor import (
    zeros_like,
    tadd,
    tsub,
    tmul,
    tdiv,
    tsqr,
    tsqrt,
    texp,
    tlog,
    tsum,
    dot,
    star,
)

__all__ = [
    "nabla",
    "get_r",
    "zeros_like",
    "tadd",
    "tsub",
    "tmul",
    "tdiv",
    "tsqr",
    "tsqrt",
    "texp",
    "tlog",
    "tsum",
    "dot",
    "star",
]
