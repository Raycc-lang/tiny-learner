"""Tensors as nested Python lists, with rank-polymorphic (broadcasting) ops.

A ``Tensor`` is a scalar or a list of tensors. ``ext1``/``ext2`` lift scalar
primitives to any rank: an op declared at base rank ``n`` (and ``m``) descends
into higher-rank arguments via ``desc``, which encodes the broadcasting rules:
    - if one argument is already at its base rank, map the op over the other;
    - descend through leading dimensions until the ranks match;
    - zip equal dimensions, or broadcast dimensions of length one.

These are the usual trailing-dimension broadcasting rules used by NumPy.
"""

from collections.abc import Callable
from typing import Any

from .dual import (
    Scalar,
    Dual,
    is_scalar,
    is_dual,
    get_r,
    get_k,
    square_0,
    sqrt_0,
    log_0,
    exp_0,
    sin_0,
    cos_0,
    add_00,
    sub_00,
    mul_00,
    div_00,
)

Tensor = Scalar | list["Tensor"]


def rank(t: Tensor) -> int:
    return 0 if is_scalar(t) else 1 + rank(t[0])


def shape(t: Tensor) -> tuple[int, ...]:
    return () if is_scalar(t) else (len(t), *shape(t[0]))


def tmap(f: Callable, t: Tensor) -> Any:
    return f(t) if is_scalar(t) else [f(x) for x in t]


def tmap2(f: Callable[[Tensor, Tensor], Any], t: Tensor, u: Tensor) -> Any:
    if is_scalar(t) and is_scalar(u):
        return f(t, u)
    else:
        return [f(x, y) for x, y in zip(t, u)]


def of_rank(n: int, t: Tensor) -> bool:
    return rank(t) == n


def of_ranks(r1: int, r2: int, t1: Tensor, t2: Tensor) -> bool:
    return rank(t1) == r1 and rank(t2) == r2


def rank_greater(t: Tensor, u: Tensor) -> bool:
    if is_scalar(t):
        return False
    elif is_scalar(u):
        return True
    else:
        return rank_greater(t[0], u[0])


def ext1(f: Callable, n: int):
    """Lift a unary op ``f`` (defined at rank ``n``) to any higher rank."""
    def op(t: Tensor):
        if of_rank(n, t):
            return f(t)
        else:
            return tmap(ext1(f, n), t)
    return op


def desc(g: Callable, n: int, t: Tensor, m: int, u: Tensor) -> Tensor:
    """Descend one level for a binary op, following the broadcasting rules."""
    if of_rank(n, t):
        return tmap(lambda x: g(t, x), u)
    elif of_rank(m, u):
        return tmap(lambda x: g(x, u), t)
    elif rank_greater(t, u):
        return tmap(lambda x: g(x, u), t)
    elif rank_greater(u, t):
        return tmap(lambda x: g(t, x), u)
    elif len(t) == len(u):
        return tmap2(g, t, u)
    elif len(t) == 1:
        return tmap(lambda x: g(t[0], x), u)
    elif len(u) == 1:
        return tmap(lambda x: g(x, u[0]), t)
    else:
        raise ValueError(f"Cannot broadcast shapes {shape(t)} and {shape(u)}")


def ext2(f: Callable, n: int, m: int) -> Callable[[Tensor, Tensor], Any]:
    """Lift a binary op ``f`` (defined at ranks ``n``, ``m``) to any higher ranks."""
    def op(t: Tensor, u: Tensor) -> Any:
        if of_ranks(n, m, t, u):
            return f(t, u)
        else:
            return desc(ext2(f, n, m), n, t, m, u)
    return op


# Extended (rank-polymorphic) ops.
zeros_like = ext1((lambda _: 0.0), 0)
tsqr = ext1(square_0, 0)
tsqrt = ext1(sqrt_0, 0)
tlog = ext1(log_0, 0)
texp = ext1(exp_0, 0)
tsin = ext1(sin_0, 0)
tcos = ext1(cos_0, 0)

tadd = ext2(add_00, 0, 0)
tsub = ext2(sub_00, 0, 0)
tmul = ext2(mul_00, 0, 0)
tdiv = ext2(div_00, 0, 0)


def sum_1(t: list) -> Dual:
    """Sum a rank-1 tensor, propagating the same gradient to each element."""
    rt: list[float] = [get_r(x) for x in t]
    result = sum(rt)

    has_dual = any(is_dual(x) for x in t)
    if not has_dual:
        return result

    def link(d: Dual, g: float, grad_tape: dict) -> dict:
        for x in t:
            if is_dual(x):
                k = get_k(x)
                grad_tape = k(x, g, grad_tape)
        return grad_tape

    return Dual(result, link)


tsum = ext1(sum_1, 1)


def dot(t: Tensor, u: Tensor) -> Tensor:
    """Dot product, requiring equal final dimensions."""
    t_shape, u_shape = shape(t), shape(u)
    if not t_shape or not u_shape or t_shape[-1] != u_shape[-1]:
        raise ValueError(
            f"dot requires equal final dimensions, got {t_shape} and {u_shape}"
        )
    return tsum(tmul(t, u))


def star2_1(w: Tensor, t: Tensor) -> Tensor:
    """Matrix-vector product: rank-2 ``w`` times rank-1 ``t``, a vector of dots."""
    return [dot(row, t) for row in w]


star = ext2(star2_1, 2, 1)
