"""Loss functions and objective builders.

Contract: ``l2_loss(target)(xs, ys)(theta)`` where the model is invoked as
``target(xs)(theta)``. ``sampling_obj`` wraps an expectant into a mini-batch
objective drawing a fresh random batch each call.
"""

from collections.abc import Callable
import random

from .tensor import Tensor, tsub, tsqr, tsum

P = Tensor
Theta = list[P]


def l2_loss(target: Callable[[Tensor], Callable]) -> Callable:
    def expectant(xs: Tensor, ys: Tensor) -> Callable:
        def objective(theta: Theta) -> float:
            pred_ys = target(xs)(theta)
            errors = tsub(ys, pred_ys)
            squared_errors = tsqr(errors)
            return tsum(squared_errors)
        return objective
    return expectant


def samples(n: int, batch_size: int) -> list[int]:
    return random.sample(range(n), min(batch_size, n))


def sampling_obj(
    expectant: Callable, xs: Tensor, ys: Tensor, batch_size: int = 4
) -> Callable:
    n = len(xs)

    def objective(theta: Theta):
        batch_indices = samples(n, batch_size)
        xs_batch = [xs[i] for i in batch_indices]
        ys_batch = [ys[i] for i in batch_indices]
        batch_objective = expectant(xs_batch, ys_batch)
        return batch_objective(theta)

    return objective
