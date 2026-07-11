"""Swappable autodiff engines: one interface, different graph granularity/backend.

The core package is "System A": reverse-mode autodiff whose graph nodes are
*scalars* (``tiny_learner.dual``), over tensors that are nested Python lists
(``tiny_learner.tensor``). This subpackage adds two "System B" engines whose
graph nodes are whole *tensors*:

    - ``system_a``        — a thin shim over the core scalar-node engine (default).
    - ``system_b``        — pure-Python tensor-node engine (nested lists).
    - ``system_b_numpy``  — the same idea backed by NumPy ``ndarray`` (optional).

Every engine exposes the same set of names (``ENGINE_INTERFACE``), so the same
optimizer and objective code runs on any of them. ``make_naked_gd(engine)`` and
``make_adam_gd(engine)`` build optimizers out of an engine's ops, which is what
makes the engines genuinely interchangeable: pick an engine, get an optimizer.

Comparing the three isolates two separate wins:

    - System A vs System B      — coarser graph nodes, WITHOUT vectorization.
    - System B vs System B-NumPy — vectorization, holding the node idea fixed.

NumPy is only imported if you actually ask for ``system_b_numpy``; the core
stays zero-dependency. Import this way::

    from tiny_learner.engines import get_engine, make_adam_gd
    engine = get_engine("system_b")
    fit = make_adam_gd(engine)
"""

from importlib import import_module
from collections import namedtuple

from tiny_learner.optimizers import GDConfig, AdamConfig, revise

# The common names every engine module exposes.
ENGINE_INTERFACE = (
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
)

_ENGINE_MODULES = {
    "system_a": "tiny_learner.engines.system_a",
    "system_b": "tiny_learner.engines.system_b",
    "system_b_numpy": "tiny_learner.engines.system_b_numpy",
}


def get_engine(name: str):
    """Return the engine module for ``name`` (lazy import).

    ``name`` is one of ``"system_a"``, ``"system_b"``, ``"system_b_numpy"``.
    The NumPy engine is imported only on demand, with a clear error if NumPy is
    missing, so the core package never requires NumPy.
    """
    if name not in _ENGINE_MODULES:
        valid = ", ".join(sorted(_ENGINE_MODULES))
        raise ValueError(f"Unknown engine {name!r}; expected one of: {valid}")

    if name == "system_b_numpy":
        try:
            import numpy  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only without numpy
            raise ImportError(
                "The 'system_b_numpy' engine requires NumPy, which is not installed. "
                "Install it (e.g. `pip install numpy`) or use 'system_a'/'system_b', "
                "which are pure-Python and need no dependencies."
            ) from exc

    return import_module(_ENGINE_MODULES[name])


# --- Optimizer factories: build an optimizer out of ANY engine's ops ---
#
# These mirror the algorithms in ``tiny_learner.optimizers`` exactly, but read
# their tensor ops (and ``nabla``) from the passed-in engine module instead of
# hard-wiring System A. That is what makes the engines swappable. ``inflate``
# uniformly runs each raw parameter through ``engine.get_r``: for System A/B that
# is a no-op on raw values, and for the NumPy engine it lifts the raw value into
# a ``FlatTensor`` so optimizer state holds real tensors (mirroring the author's
# ``naked_i`` in the NumPy notebook).

AdamP = namedtuple("AdamP", ["parameter", "velocity", "running_avg"])


def _make_gradient_descent(engine):
    """The ``gradient_descent`` builder, parameterized by an engine's ``nabla``."""

    def gradient_descent(inflate, deflate, update):
        def optimizer(objective, initial_theta, hyper):
            initial_inflated_theta = [inflate(param) for param in initial_theta]

            def revision_step(inflated_theta):
                theta = [deflate(p) for p in inflated_theta]
                gradients = engine.nabla(objective, theta)
                return [
                    update(p, g, hyper) for p, g in zip(inflated_theta, gradients)
                ]

            history = revise(revision_step, hyper.revs, initial_inflated_theta)
            return [[deflate(p) for p in i_theta] for i_theta in history]

        return optimizer

    return gradient_descent


def make_naked_gd(engine):
    """Build the naked (state-free) gradient-descent optimizer for ``engine``."""
    gradient_descent = _make_gradient_descent(engine)

    def inflate(p):
        return engine.get_r(p)

    def deflate(p):
        return p

    def update(p, g, hyper):
        return engine.tsub(p, engine.tmul(g, hyper.lr))

    return gradient_descent(inflate, deflate, update)


def make_adam_gd(engine):
    """Build the Adam optimizer for ``engine`` (beta_1=0.9, beta_2=0.999)."""
    gradient_descent = _make_gradient_descent(engine)

    def smooth(decay, average, g):
        return engine.tadd(engine.tmul(decay, average), engine.tmul(1 - decay, g))

    def inflate(p):
        r = engine.get_r(p)
        return AdamP(r, engine.zeros_like(r), engine.zeros_like(r))

    def deflate(adam_p):
        return adam_p.parameter

    def update(adam_p, g, hyper):
        v = smooth(hyper.momentum, adam_p.velocity, g)
        r = smooth(hyper.decay, adam_p.running_avg, engine.tsqr(g))
        new_lr = engine.tdiv(hyper.lr, engine.tadd(engine.tsqrt(r), hyper.eps))
        p = engine.tsub(adam_p.parameter, engine.tmul(new_lr, v))
        return AdamP(p, v, r)

    return gradient_descent(inflate, deflate, update)


__all__ = [
    "ENGINE_INTERFACE",
    "get_engine",
    "make_naked_gd",
    "make_adam_gd",
    "GDConfig",
    "AdamConfig",
]
