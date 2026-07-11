"""Gradient-descent optimizers.

``gradient_descent(inflate, deflate, update)`` builds an optimizer from three
per-parameter functions: ``inflate`` wraps a parameter with any auxiliary state
(velocity, running average), ``deflate`` recovers the bare parameter for the
gradient evaluation, and ``update`` produces the next inflated state. Four
optimizer sets are provided: naked GD, momentum, RMSProp, and Adam.
"""

from collections.abc import Callable
from typing import Any
from dataclasses import dataclass
from collections import namedtuple

from .tensor import Tensor, zeros_like, tadd, tsub, tmul, tdiv, tsqr, tsqrt
from .dual import nabla

P = Tensor
Theta = list[P]


@dataclass(frozen=True)
class GDConfig:
    lr: float = 0.01
    revs: int = 200
    batch_size: int = 4


def revise(
    revision_func: Callable[[Any], Any], num_revisions: int, initial_inflated_theta: Any
) -> list[Any]:
    """Apply ``revision_func`` ``num_revisions`` times, returning the full history."""
    update_history = [initial_inflated_theta]
    for _ in range(num_revisions):
        current_theta = revision_func(update_history[-1])
        update_history.append(current_theta)
    return update_history


def gradient_descent(inflate, deflate, update):
    def optimizer(objective: Callable, initial_theta: Theta, hyper: GDConfig):
        initial_inflated_theta = [inflate(param) for param in initial_theta]

        def revision_step(inflated_theta: Any):
            theta = [deflate(p) for p in inflated_theta]
            gradients = nabla(objective, theta)
            next_theta = [
                update(p, g, hyper) for p, g in zip(inflated_theta, gradients)
            ]
            return next_theta

        training_history = revise(revision_step, hyper.revs, initial_inflated_theta)
        return [[deflate(p) for p in i_theta] for i_theta in training_history]

    return optimizer


# Naked gradient descent: no auxiliary state.
def naked_i(p: P) -> P:
    return p


def naked_d(p: P) -> P:
    return p


def naked_u(p: Tensor, g: Tensor, hyper: GDConfig):
    return tsub(p, tmul(g, hyper.lr))


naked_gd = gradient_descent(naked_i, naked_d, naked_u)


# Momentum (heavy-ball) gradient descent.
VelocityP = namedtuple("VelocityP", ["parameter", "velocity"])


@dataclass(frozen=True)
class MGDConfig(GDConfig):
    momentum: float = 0.9


def velocity_i(p: P) -> VelocityP:
    return VelocityP(p, zeros_like(p))


def velocity_d(vp: VelocityP) -> P:
    return vp.parameter


def velocity_u(vp: VelocityP, g: Tensor, h: MGDConfig) -> VelocityP:
    v = tsub(tmul(h.momentum, vp.velocity), tmul(h.lr, g))
    p = tadd(vp.parameter, v)
    return VelocityP(p, v)


mgd = gradient_descent(velocity_i, velocity_d, velocity_u)


# RMSProp: per-parameter learning rate from a running average of squared grads.
@dataclass(frozen=True)
class RMSPropConfig(GDConfig):
    decay: float = 0.9
    eps: float = 1e-8


RmsP = namedtuple("RmsP", ["parameter", "running_avg"])


def rms_i(p: P) -> RmsP:
    return RmsP(p, zeros_like(p))


def rms_d(rms_p: RmsP) -> P:
    return rms_p.parameter


def smooth(decay: float, average: Tensor, g: Tensor) -> Tensor:
    """Exponential moving average: decay * average + (1 - decay) * g."""
    return tadd(tmul(decay, average), tmul(1 - decay, g))


def rms_u(rms_p: RmsP, g: Tensor, h: RMSPropConfig) -> RmsP:
    r = smooth(h.decay, rms_p.running_avg, tsqr(g))
    new_lr = tdiv(h.lr, tadd(tsqrt(r), h.eps))
    p = tsub(rms_p.parameter, tmul(new_lr, g))
    return RmsP(p, r)


rms_gd = gradient_descent(rms_i, rms_d, rms_u)


# Adam: momentum on the gradient plus RMSProp-style scaling.
@dataclass(frozen=True)
class AdamConfig(GDConfig):
    momentum: float = 0.9   # beta_1
    decay: float = 0.999    # beta_2
    eps: float = 1e-8


AdamP = namedtuple("AdamP", ["parameter", "velocity", "running_avg"])


def adam_i(p: P) -> AdamP:
    return AdamP(p, zeros_like(p), zeros_like(p))


def adam_d(adam_p: AdamP) -> P:
    return adam_p.parameter


def adam_u(adam_p: AdamP, g: Tensor, h: AdamConfig) -> AdamP:
    v = smooth(h.momentum, adam_p.velocity, g)
    r = smooth(h.decay, adam_p.running_avg, tsqr(g))
    new_lr = tdiv(h.lr, tadd(tsqrt(r), h.eps))
    p = tsub(adam_p.parameter, tmul(new_lr, v))
    return AdamP(p, v, r)


adam_gd = gradient_descent(adam_i, adam_d, adam_u)
