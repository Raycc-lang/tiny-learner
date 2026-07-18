"""System B (pure Python): autodiff with TENSOR-level graph nodes.

Where System A (``tiny_learner.dual`` + ``tiny_learner.tensor``) dualizes every
scalar *leaf* of a tensor, System B keeps a whole nested-list tensor inside a
single ``Dual.r``. A primitive is built by ``prim(rho_fn, nabla_fn)``: the
resulting callable does double duty. Passed the sentinel ``rho_function`` /
``nabla_function`` it hands back its forward ("rho") or gradient ("nabla") part;
passed real arguments it runs the dual computation. ``ext1``/``ext2`` pull those
two parts out of a base primitive and lift them to any rank *separately* — the
rho part descends to compute values, the nabla part descends to route gradients,
using ``reduce(add_rho, ...)`` to sum the gradient back up wherever forward
broadcasting fanned a tensor out.

This is a faithful refactor of the author's notebook; the algorithms are
unchanged, only comments/debug output were cleaned up.
"""

from collections.abc import Callable
from typing import Any
from dataclasses import dataclass, field
from itertools import count
from functools import reduce
import math

Scalar = float | int
NonDualTensor = Scalar | list["NonDualTensor"]

_id_generator = count()


@dataclass(frozen=True)
class Dual:
    r: NonDualTensor  # holds a whole tensor, not just a scalar
    k: Callable = field(repr=False)
    id: int = field(default_factory=lambda: next(_id_generator), init=False)


Tensor = NonDualTensor | Dual


def is_dual(d: Any) -> bool:
    return isinstance(d, Dual)


def is_scalar(d: Any) -> bool:
    """A scalar is a number, or a dual whose real part is a number."""
    if isinstance(d, (int, float)):
        return True
    if is_dual(d):
        return isinstance(d.r, (int, float))
    return False


def rank(t: NonDualTensor) -> int:
    return 0 if is_scalar(t) else 1 + rank(t[0])


def shape(t: NonDualTensor) -> tuple[int, ...]:
    return () if is_scalar(t) else (len(t), *shape(t[0]))


def get_r(d: Tensor) -> NonDualTensor:
    """Real part; works for both scalar and tensor duals."""
    return d.r if is_dual(d) else d


def get_k(d: Tensor) -> Callable:
    return d.k if is_dual(d) else end_of_chain


def end_of_chain(d: Tensor, z: NonDualTensor, sigma: dict) -> None:
    """Terminal link: accumulate gradient ``z`` for a leaf dual into ``sigma``."""
    if is_dual(d):
        current_grad = sigma.get(d.id, zeros_like(get_r(d)))
        sigma[d.id] = add_rho(current_grad, z)


def add_rho(t: NonDualTensor, u: NonDualTensor) -> NonDualTensor:
    return ext2_rho(lambda t, u: t + u, 0, 0)(t, u)


def zeros_like(d: Tensor) -> NonDualTensor:
    return ext1_rho(lambda t: 0.0, 0)(get_r(d))


def ones_like(d: Tensor) -> NonDualTensor:
    return ext1_rho(lambda t: 1.0, 0)(get_r(d))


def apply_k(d: Tensor, z: NonDualTensor, sigma: dict) -> None:
    """Recursively apply the continuation to a dual or a list of duals."""
    if is_dual(d):
        get_k(d)(d, z, sigma)
    elif isinstance(d, list):
        for di, zi in zip(d, z):
            apply_k(di, zi, sigma)


def apply_result_gradient(y: Tensor | list, sigma: dict) -> None:
    """Seed every differentiable result, ignoring constants."""
    if is_dual(y):
        apply_k(y, ones_like(y), sigma)
    elif isinstance(y, list):
        for item in y:
            apply_result_gradient(item, sigma)


def get_grad(y: Tensor | list, wrt: list[Dual]) -> list[NonDualTensor]:
    """Compute the gradient of ``y`` with respect to each parameter in ``wrt``."""
    sigma: dict = {}
    apply_result_gradient(y, sigma)
    return [sigma.get(w.id, zeros_like(w)) for w in wrt]


def truncated_dual(d: Tensor) -> Dual:
    """Wrap a scalar or tensor in a dual whose link ends the chain."""
    return Dual(get_r(d), end_of_chain)


def nabla(f: Callable, theta: list[Tensor]) -> list[NonDualTensor]:
    """Run ``f`` on dualized parameters and read the gradients back out."""
    wrt: list[Dual] = [truncated_dual(x) for x in theta]
    result = f(wrt)
    return get_grad(result, wrt)


# --- Primitive creation with the rho/nabla sentinel-accessor trick ---

def rho_function(prim: Callable) -> Callable:
    """Extract the rho (forward-value) function from a primitive."""
    return prim(rho_function)


def nabla_function(prim: Callable) -> Callable:
    """Extract the nabla (gradient) function from a primitive."""
    return prim(nabla_function)


def prim1_dual(rho_fn: Callable, nabla_fn: Callable, da: Tensor) -> Tensor:
    ra = get_r(da)
    result_rho = rho_fn(ra)

    if not is_dual(da):
        return result_rho

    def link(d: Dual, z: NonDualTensor, sigma: dict) -> dict:
        if is_dual(da):
            ga = nabla_fn(ra, z)
            apply_k(da, ga, sigma)
        return sigma

    return Dual(result_rho, link)


def prim2_dual(rho_fn: Callable, nabla_fn: Callable, da: Tensor, db: Tensor) -> Tensor:
    ra, rb = get_r(da), get_r(db)
    result_rho = rho_fn(ra, rb)

    if not is_dual(da) and not is_dual(db):
        return result_rho

    def link(d: Dual, z: NonDualTensor, sigma: dict) -> dict:
        if is_dual(d):
            ga, gb = nabla_fn(ra, rb, z)
            apply_k(da, ga, sigma)
            apply_k(db, gb, sigma)
        return sigma

    return Dual(result_rho, link)


def prim(rho_fn: Callable, nabla_fn: Callable) -> Callable:
    """Build a primitive that answers accessor queries or runs a dual computation.

    Called with the ``rho_function`` / ``nabla_function`` sentinel it returns the
    corresponding part; called with one or two real arguments it computes.
    """

    def primitive(*args):
        if len(args) == 1:
            arg = args[0]
            if arg is rho_function:
                return rho_fn
            elif arg is nabla_function:
                return nabla_fn
            else:
                return prim1_dual(rho_fn, nabla_fn, arg)
        elif len(args) == 2:
            return prim2_dual(rho_fn, nabla_fn, args[0], args[1])
        else:
            raise ValueError(f"prim expects 1 or 2 arguments, got {len(args)}")

    return primitive


def tmap(f: Callable, t: Tensor) -> Tensor:
    if is_scalar(t):
        return f(t)
    return [f(x) for x in t]


def of_rank(n: int, t: Tensor) -> bool:
    return rank(t) == n


def of_ranks(n: int, t: Tensor, m: int, u: Tensor) -> bool:
    return rank(t) == n and rank(u) == m


def rank_greater(t: Tensor, u: Tensor) -> bool:
    return rank(t) > rank(u)


# --- Extension of the rho and nabla parts, separately ---

def ext1_rho(f: Callable, n: int) -> Callable:
    """Lift a unary rho (forward-value) function to any higher rank."""

    def extended(t: NonDualTensor) -> NonDualTensor:
        if of_rank(n, t):
            return f(t)
        else:
            return [extended(x) for x in t]

    return extended


def ext1_nabla(nabla_fn: Callable, n: int) -> Callable:
    """Lift a unary nabla (gradient) function to any higher rank."""

    def extended(t: NonDualTensor, z: NonDualTensor) -> NonDualTensor:
        if of_rank(n, t):
            return nabla_fn(t, z)
        elif is_scalar(z):
            return [extended(ti, z) for ti in t]
        else:
            return [extended(ti, zi) for ti, zi in zip(t, z)]

    return extended


def ext1(f: Callable, n: int) -> Callable:
    """Lift a unary primitive to any rank (rho and nabla parts extended apart)."""
    rho_fn = rho_function(f)
    nabla_fn = nabla_function(f)

    extended_rho = ext1_rho(rho_fn, n)
    extended_nabla = ext1_nabla(nabla_fn, n)

    return prim(extended_rho, extended_nabla)


def tmap2(f: Callable, t: Tensor, u: Tensor, z: NonDualTensor) -> tuple:
    """Zip a binary nabla over two tensors, returning gradients for both sides."""
    zs: NonDualTensor = z if not is_scalar(z) else [z] * len(u)
    results: list[tuple] = [f(t[i], u[i], zi) for i, zi in enumerate(zs)]
    gt: NonDualTensor = [gi for gi, _ in results]
    gu: NonDualTensor = [ui for _, ui in results]
    return gt, gu


def desc_nabla_u(
    g: Callable, n: int, t: NonDualTensor, m: int, u: NonDualTensor, z: NonDualTensor
) -> tuple:
    """Descend into ``u``; ``t`` was broadcast, so sum its gradient back up."""
    zs: NonDualTensor = z if not is_scalar(z) else [z] * len(u)
    results: list[tuple] = [g(t, ui, zi) for ui, zi in zip(u, zs)]
    gt: NonDualTensor = reduce(add_rho, [gi for gi, _ in results])
    gu: NonDualTensor = [ui for _, ui in results]
    return gt, gu


def desc_nabla_t(
    g: Callable, n: int, t: NonDualTensor, m: int, u: NonDualTensor, z: NonDualTensor
) -> tuple:
    """Descend into ``t``; ``u`` was broadcast, so sum its gradient back up."""
    zs: NonDualTensor = z if not is_scalar(z) else [z] * len(t)
    results: list[tuple] = [g(ti, u, zi) for ti, zi in zip(t, zs)]
    gt: NonDualTensor = [gi for gi, _ in results]
    gu: NonDualTensor = reduce(add_rho, [ui for _, ui in results])
    return gt, gu


def desc_nabla(
    g: Callable, n: int, t: NonDualTensor, m: int, u: NonDualTensor, z: NonDualTensor
) -> tuple:
    if of_rank(n, t):
        return desc_nabla_u(g, n, t, m, u, z)
    elif of_rank(m, u):
        return desc_nabla_t(g, n, t, m, u, z)
    elif rank_greater(t, u):
        return desc_nabla_t(g, n, t, m, u, z)
    elif rank_greater(u, t):
        return desc_nabla_u(g, n, t, m, u, z)
    elif len(t) == len(u):
        return tmap2(g, t, u, z)
    elif len(t) == 1:
        zs: NonDualTensor = z if not is_scalar(z) else [z] * len(u)
        results = [g(t[0], ui, zi) for ui, zi in zip(u, zs)]
        gt = [reduce(add_rho, [gi for gi, _ in results])]
        gu = [ui for _, ui in results]
        return gt, gu
    elif len(u) == 1:
        zs = z if not is_scalar(z) else [z] * len(t)
        results = [g(ti, u[0], zi) for ti, zi in zip(t, zs)]
        gt = [gi for gi, _ in results]
        gu = [reduce(add_rho, [ui for _, ui in results])]
        return gt, gu
    else:
        raise ValueError(f"Cannot broadcast shapes {shape(t)} and {shape(u)}")


def desc_rho(
    g: Callable, n: int, t: NonDualTensor, m: int, u: NonDualTensor
) -> NonDualTensor:
    if of_rank(n, t):
        return [g(t, u[i]) for i in range(len(u))]
    elif of_rank(m, u):
        return [g(t[i], u) for i in range(len(t))]
    elif rank_greater(t, u):
        return [g(t[i], u) for i in range(len(t))]
    elif rank_greater(u, t):
        return [g(t, u[i]) for i in range(len(u))]
    elif len(t) == len(u):
        return [g(t[i], u[i]) for i in range(len(t))]
    elif len(t) == 1:
        return [g(t[0], ui) for ui in u]
    elif len(u) == 1:
        return [g(ti, u[0]) for ti in t]
    else:
        raise ValueError(f"Cannot broadcast shapes {shape(t)} and {shape(u)}")


def ext2_rho(f: Callable, n: int, m: int) -> Callable:
    """Lift a binary rho (forward-value) function to any ranks."""

    def extended(t: Tensor, u: Tensor) -> NonDualTensor:
        t, u = get_r(t), get_r(u)
        if of_ranks(n, t, m, u):
            return f(t, u)
        else:
            return desc_rho(extended, n, t, m, u)

    return extended


def ext2_nabla(nabla_fn: Callable, n: int, m: int) -> Callable:
    """Lift a binary nabla (gradient) function to any ranks."""

    def extended(t: Tensor, u: Tensor, z: NonDualTensor) -> tuple:
        t, u = get_r(t), get_r(u)
        if of_ranks(n, t, m, u):
            return nabla_fn(t, u, z)
        else:
            return desc_nabla(extended, n, t, m, u, z)

    return extended


def ext2(f: Callable, n: int, m: int) -> Callable:
    """Lift a binary primitive to any ranks (rho and nabla parts extended apart)."""
    rho_fn = rho_function(f)
    nabla_fn = nabla_function(f)

    extended_rho = ext2_rho(rho_fn, n, m)
    extended_nabla = ext2_nabla(nabla_fn, n, m)

    return prim(extended_rho, extended_nabla)


# --- Base primitives ---
add_00 = prim(lambda ra, rb: ra + rb, lambda ra, rb, z: (z, z))
mul_00 = prim(lambda ra, rb: ra * rb, lambda ra, rb, z: (rb * z, ra * z))
sub_00 = prim(lambda ra, rb: ra - rb, lambda ra, rb, z: (z, -z))
div_00 = prim(lambda ra, rb: ra / rb, lambda ra, rb, z: (z / rb, -ra * z / (rb * rb)))
exp_0 = prim(lambda ra: math.exp(ra), lambda ra, z: math.exp(ra) * z)
log_0 = prim(lambda ra: math.log(ra), lambda ra, z: z / ra)
square_0 = prim(lambda ra: ra * ra, lambda ra, z: 2 * ra * z)
sqrt_0 = prim(lambda ra: math.sqrt(ra), lambda ra, z: 0.5 * z / math.sqrt(ra))


def sum_1_rho(t: NonDualTensor) -> float:
    """Sum the elements of a rank-1 tensor."""
    return sum(t)


def sum_1_nabla(t: NonDualTensor, z: float) -> NonDualTensor:
    """Gradient of sum: broadcast ``z`` to every element."""
    return [z] * len(t)


sum_1 = prim(sum_1_rho, sum_1_nabla)

# --- Extended (rank-polymorphic) ops ---
tadd = ext2(add_00, 0, 0)
tmul = ext2(mul_00, 0, 0)
tsub = ext2(sub_00, 0, 0)
tdiv = ext2(div_00, 0, 0)
texp = ext1(exp_0, 0)
tlog = ext1(log_0, 0)
tsqr = ext1(square_0, 0)
tsqrt = ext1(sqrt_0, 0)
tsum = ext1(sum_1, 1)


def dot(t: Tensor, u: Tensor) -> Tensor:
    """Dot product, requiring equal final dimensions."""
    t_shape, u_shape = shape(get_r(t)), shape(get_r(u))
    if not t_shape or not u_shape or t_shape[-1] != u_shape[-1]:
        raise ValueError(
            f"dot requires equal final dimensions, got {t_shape} and {u_shape}"
        )
    return tsum(tmul(t, u))


def star(w: Tensor, t: Tensor) -> Tensor:
    """Matrix-vector product: rank-2 ``w`` (a list of row tensors) times rank-1 ``t``."""
    return [dot(row, t) for row in w]
