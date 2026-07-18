"""System B (NumPy backend): autodiff with TENSOR-level graph nodes over ndarrays.

Same shape as ``system_b`` — one ``Dual`` wraps a whole tensor — but the tensor is
a ``FlatTensor`` around ``np.ndarray`` instead of a nested Python list, so every
primitive is a single vectorized NumPy call. ``make_primitive(forward_fn,
backward_fn)`` builds an op; broadcasting on the backward pass is undone by
``sum_to_shape``, which sums a gradient back down to its input's shape. This is
the engine that turns the graph-granularity idea of System B into real speed.

This module imports NumPy at the top. That is fine because it is only ever
imported on demand, via ``tiny_learner.engines.get_engine("system_b_numpy")`` —
the core package stays zero-dependency.

Faithful refactor of the author's notebook; algorithms unchanged.
"""

import numpy as np
from collections.abc import Callable
from typing import Any
from dataclasses import dataclass, field
from itertools import count

Scalar = float | int
Shape = tuple[int, ...]

_id_generator = count()


@dataclass(frozen=True)
class FlatTensor:
    """A tensor backed by a single ``np.ndarray``."""

    data: np.ndarray

    def __post_init__(self):
        if not isinstance(self.data, np.ndarray):
            object.__setattr__(self, "data", np.asarray(self.data))

    @property
    def shape(self) -> Shape:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def __repr__(self) -> str:
        return f"FlatTensor({self.data})"


def from_numpy(arr: np.ndarray) -> FlatTensor:
    return FlatTensor(np.asarray(arr))


def from_scalar(x: Scalar) -> FlatTensor:
    return FlatTensor(np.array(x))


@dataclass(frozen=True)
class Dual:
    r: FlatTensor
    k: Callable = field(repr=False)
    id: int = field(default_factory=lambda: next(_id_generator), init=False)


Tensor = FlatTensor | Dual | Scalar | np.ndarray


def is_dual(d: Any) -> bool:
    return isinstance(d, Dual)


def get_r(d: Tensor) -> FlatTensor:
    """Real part, coerced to a ``FlatTensor``."""
    if is_dual(d):
        return d.r
    if isinstance(d, FlatTensor):
        return d
    if isinstance(d, (int, float)):
        return from_scalar(d)
    return from_numpy(np.asarray(d))


def get_k(d: Tensor) -> Callable:
    return d.k if is_dual(d) else end_of_chain


def end_of_chain(d: Dual, z: FlatTensor, sigma: dict) -> None:
    """Accumulate gradient ``z`` at a leaf node."""
    current_grad = sigma.get(d.id, np.zeros_like(d.r.data, dtype=float))
    sigma[d.id] = current_grad + z.data


def zeros_like(d: Tensor) -> FlatTensor:
    r = get_r(d)
    return FlatTensor(np.zeros_like(r.data, dtype=float))


def ones_like(d: Tensor) -> FlatTensor:
    r = get_r(d)
    return FlatTensor(np.ones_like(r.data))


def apply_result_gradient(y: Tensor | list, sigma: dict) -> None:
    """Seed every differentiable result, ignoring constants."""
    if is_dual(y):
        get_k(y)(y, ones_like(y), sigma)
    elif isinstance(y, list):
        for item in y:
            apply_result_gradient(item, sigma)


def get_grad(y: Tensor | list, wrt: list[Dual]) -> list[np.ndarray]:
    """Compute the gradient of ``y`` with respect to each parameter in ``wrt``."""
    sigma: dict = {}
    apply_result_gradient(y, sigma)
    return [
        sigma.get(d.id, np.zeros_like(d.r.data, dtype=float)) for d in wrt
    ]


def nabla(f: Callable, theta: list[Tensor]) -> list[np.ndarray]:
    """Run ``f`` on dualized parameters and read the gradients back out."""
    wrt = [Dual(get_r(t), end_of_chain) for t in theta]
    result = f(wrt)
    return get_grad(result, wrt)


def sum_to_shape(grad: np.ndarray, target_shape: Shape) -> np.ndarray:
    """Sum a gradient down to ``target_shape``, undoing forward broadcasting."""
    if grad.shape == target_shape:
        return grad

    # Undo any extra leading dimensions that broadcasting added.
    ndims_added = grad.ndim - len(target_shape)
    if ndims_added > 0:
        axes_to_sum = tuple(range(ndims_added))
        grad = np.sum(grad, axis=axes_to_sum)

    # Undo dimensions that were broadcast from size 1 up to size n.
    for i, (grad_dim, target_dim) in enumerate(zip(grad.shape, target_shape)):
        if target_dim == 1 and grad_dim > 1:
            grad = np.sum(grad, axis=i, keepdims=True)

    return grad.reshape(target_shape)


def make_primitive(forward_fn: Callable, backward_fn: Callable) -> Callable:
    """Build a primitive from a vectorized forward fn and its backward fn."""

    def primitive(*args: Tensor) -> Tensor:
        real_parts = [get_r(arg) for arg in args]
        input_arrays = [r.data for r in real_parts]

        result_data = forward_fn(*input_arrays)
        result_tensor = FlatTensor(result_data)

        has_dual = any(is_dual(arg) for arg in args)
        if not has_dual:
            return result_tensor

        def link(d: Dual, upstream_grad: FlatTensor, sigma: dict) -> None:
            input_grads = backward_fn(*input_arrays, upstream_grad.data)
            for i, arg in enumerate(args):
                if is_dual(arg):
                    grad = input_grads[i]
                    if grad.shape != arg.r.shape:
                        grad = sum_to_shape(grad, arg.r.shape)
                    get_k(arg)(arg, FlatTensor(grad), sigma)

        return Dual(result_tensor, link)

    return primitive


# --- Core primitives ---
tadd = make_primitive(lambda a, b: a + b, lambda a, b, grad: (grad, grad))
tmul = make_primitive(lambda a, b: a * b, lambda a, b, grad: (grad * b, grad * a))
tsub = make_primitive(lambda a, b: a - b, lambda a, b, grad: (grad, -grad))
tdiv = make_primitive(
    lambda a, b: a / b, lambda a, b, grad: (grad / b, -grad * a / (b * b))
)
tsqr = make_primitive(lambda a: a * a, lambda a, grad: (2 * a * grad,))
tsqrt = make_primitive(lambda a: np.sqrt(a), lambda a, grad: (0.5 * grad / np.sqrt(a),))
tsum = make_primitive(
    lambda a: np.sum(a, axis=-1),
    lambda a, grad: (np.broadcast_to(np.expand_dims(grad, -1), a.shape),),
)
texp = make_primitive(lambda a: np.exp(a), lambda a, grad: (grad * np.exp(a),))
tlog = make_primitive(lambda a: np.log(a), lambda a, grad: (grad / a,))


# --- Higher-level operations ---

def dot(a: Tensor, b: Tensor) -> Tensor:
    """Dot product, requiring equal final dimensions."""
    a_shape, b_shape = get_r(a).shape, get_r(b).shape
    if not a_shape or not b_shape or a_shape[-1] != b_shape[-1]:
        raise ValueError(
            f"dot requires equal final dimensions, got {a_shape} and {b_shape}"
        )
    return tsum(tmul(a, b))


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """Matrix multiplication, with swapaxes on the backward pass."""
    return make_primitive(
        lambda x, y: np.matmul(x, y),
        lambda x, y, grad: (
            np.matmul(grad, np.swapaxes(y, -1, -2)),
            np.matmul(np.swapaxes(x, -1, -2), grad),
        ),
    )(a, b)


# --- Utilities ---

def tensor(data) -> FlatTensor:
    """Create a tensor from array-like input."""
    return from_numpy(np.asarray(data))


def variable(data) -> Dual:
    """Create a trainable variable (a leaf dual)."""
    return Dual(tensor(data), end_of_chain)
