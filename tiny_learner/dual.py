"""Reverse-mode automatic differentiation core.

A ``Dual`` pairs a real value ``r`` with a link function ``k`` (the "continuation"
that propagates a gradient backward through the chain that produced it). Primitives
are built from ``prim1``/``prim2``, which wire up the local derivative and defer to
the inputs' links. ``nabla`` runs a function on dualized parameters and reads the
accumulated gradients back out.
"""

from collections.abc import Callable
from typing import Any
from dataclasses import dataclass, field
from itertools import count
import math

Scalar = float | int

_id_generator = count()


@dataclass(frozen=True)
class Dual:
    r: Scalar
    k: Callable = field(repr=False)
    id: int = field(default_factory=lambda: next(_id_generator), init=False)


def is_dual(d: Any) -> bool:
    """Check if a value is a dual number."""
    return isinstance(d, Dual)


def is_scalar(d: Any) -> bool:
    """Check if a value is a scalar (real number or dual)."""
    return isinstance(d, (int, float)) or is_dual(d)


def get_r(d: Scalar) -> float:
    return d.r if is_dual(d) else d


def get_k(d: Scalar) -> Callable:
    return d.k if is_dual(d) else end_of_chain


def end_of_chain(d: Scalar, z: float, sigma: dict) -> dict:
    """Terminal link: accumulate gradient ``z`` for a leaf dual into ``sigma``."""
    if is_dual(d):
        current_grad = sigma.get(d.id, 0.0)
        sigma[d.id] = current_grad + z
    return sigma


def dmap(f: Callable, y) -> Any:
    """Apply ``f`` to every scalar leaf, preserving the surrounding structure."""
    if is_scalar(y):
        return f(y)
    elif isinstance(y, list):
        return [dmap(f, item) for item in y]
    else:
        raise ValueError(f"Unsupported type for differentiable: {type(y)}")


def make_dual(d: Scalar) -> Dual:
    """Create a truncated dual (dual whose link ends the chain)."""
    return Dual(get_r(d), end_of_chain)


def get_grad(y, wrt):
    """Compute gradients of ``y`` w.r.t. ``wrt``, shaped like ``wrt``."""
    sigma = get_tape(y, {})

    def lookup_gradient(d):
        return sigma.get(d.id, 0.0)

    return dmap(lookup_gradient, wrt)


def get_tape(y, grad_tape: dict) -> dict:
    """Walk the chain(s) behind ``y`` and accumulate gradients into ``grad_tape``."""
    if is_scalar(y):
        # Base case: seed the chain for this scalar with accumulator 1.0.
        k = get_k(y)
        return k(y, 1.0, grad_tape)
    elif isinstance(y, list):
        for item in y:
            grad_tape = get_tape(item, grad_tape)
        return grad_tape
    else:
        return grad_tape


def nabla(f: Callable, theta):
    # Dualize theta, evaluate, then read gradients back out with the same shape.
    wrt = dmap(make_dual, theta)
    result = f(wrt)
    return get_grad(result, wrt)


def prim1(primal_fn: Callable, derivative_fn: Callable) -> Callable:
    """Create a unary differentiable primitive from a value fn and its derivative."""
    def primitive(da):
        ra = get_r(da)
        result = primal_fn(ra)

        if not is_dual(da):
            return result

        def link(d, g, grad_tape):
            ga = derivative_fn(ra, g)
            ka = get_k(da)
            return ka(da, ga, grad_tape)

        return Dual(result, link)

    return primitive


def prim2(primal_fn: Callable, derivative_fn: Callable) -> Callable:
    """Create a binary differentiable primitive from a value fn and its derivative."""
    def primitive(da, db):
        ra, rb = get_r(da), get_r(db)
        result_rho = primal_fn(ra, rb)

        if not is_dual(da) and not is_dual(db):
            return result_rho

        def link(d, g, grad_tape):
            ga, gb = derivative_fn(ra, rb, g)
            ka, kb = get_k(da), get_k(db)
            grad_tape = ka(da, ga, grad_tape)
            grad_tape = kb(db, gb, grad_tape)
            return grad_tape

        return Dual(result_rho, link)

    return primitive


# Scalar primitives.
add_00 = prim2(
    lambda ra, rb: ra + rb,
    lambda ra, rb, z: (z, z),
)

mul_00 = prim2(
    lambda ra, rb: ra * rb,
    lambda ra, rb, z: (rb * z, ra * z),
)

div_00 = prim2(
    lambda ra, rb: ra / rb,
    lambda ra, rb, z: (z / rb, -ra * z / (rb**2)),
)

sub_00 = prim2(
    lambda ra, rb: ra - rb,
    lambda ra, rb, z: (z, -z),
)

exp_0 = prim1(
    lambda ra: math.exp(ra),
    lambda ra, z: math.exp(ra) * z,
)

log_0 = prim1(
    lambda ra: math.log(ra),
    lambda ra, z: z / ra,
)


def pow_n(n: float):
    return prim1(
        lambda ra: ra**n,
        lambda ra, z: n * (ra ** (n - 1)) * z,
    )


square_0 = pow_n(2.0)

sqrt_0 = prim1(
    lambda ra: math.sqrt(ra),
    lambda ra, z: 0.5 * z / math.sqrt(ra),
)

sin_0 = prim1(
    math.sin,
    lambda ra, z: math.cos(ra) * z,
)

cos_0 = prim1(
    math.cos,
    lambda ra, z: -math.sin(ra) * z,
)


# Comparators: read reals only, produce no gradient.
def comparator(f):
    def compare(da, db):
        return f(get_r(da), get_r(db))
    return compare


lt_00 = comparator(lambda a, b: a < b)
gt_00 = comparator(lambda a, b: a > b)
eq_00 = comparator(lambda a, b: a == b)
