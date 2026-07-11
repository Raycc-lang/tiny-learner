"""Two more fits: a quadratic (plain GD) and a plane (momentum GD).

The plane model uses the matrix-vector product `star`/`dot` and is trained with
the momentum optimizer to demonstrate a second optimizer on the same engine.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner import (
    l2_loss,
    naked_gd,
    mgd,
    GDConfig,
    MGDConfig,
    tadd,
    tmul,
    dot,
)


# Quadratic model y = a*x^2 + b*x + c, with theta = [a, b, c].
def quadratic(xs):
    def with_theta(theta):
        a, b, c = theta
        return tadd(tadd(tmul(a, tmul(xs, xs)), tmul(b, xs)), c)
    return with_theta


# Plane model y = w . x + b, with theta = [w (rank-1 weights), b (scalar bias)].
def plane(xs):
    def with_theta(theta):
        w, b = theta
        return tadd(dot(w, xs), b)
    return with_theta


def fit_quadratic() -> None:
    quad_xs = [-1.0, 0.0, 1.0, 2.0, 3.0]
    quad_ys = [2.55, 2.1, 4.35, 10.2, 18.25]

    objective = l2_loss(quadratic)(quad_xs, quad_ys)
    initial_theta = [0.0, 0.0, 0.0]

    print("== Quadratic (naked gradient descent) ==")
    print(f"Initial loss: {objective(initial_theta):.6f}")

    config = GDConfig(lr=0.001, revs=1000)
    final_theta = naked_gd(objective, initial_theta, config)[-1]
    a, b, c = final_theta
    print(f"Final theta: a={a:.4f}, b={b:.4f}, c={c:.4f}")
    print(f"Final loss:  {objective(final_theta):.6e}\n")


def fit_plane() -> None:
    plane_xs = [
        [1.0, 2.05],
        [1.0, 3.0],
        [2.0, 2.0],
        [2.0, 3.9],
        [3.0, 6.13],
        [4.0, 8.09],
    ]
    plane_ys = [13.99, 15.99, 18.0, 22.4, 30.2, 37.94]

    objective = l2_loss(plane)(plane_xs, plane_ys)
    initial_theta = [[0.0, 0.0], 0.0]

    print("== Plane (momentum gradient descent) ==")
    print(f"Initial loss: {objective(initial_theta):.6f}")

    config = MGDConfig(lr=0.001, revs=1000, momentum=0.9)
    final_theta = mgd(objective, initial_theta, config)[-1]
    w, b = final_theta
    print(f"Final theta: w={w}, b={b:.4f}")
    print(f"Final loss:  {objective(final_theta):.6e}")


def main() -> None:
    fit_quadratic()
    fit_plane()


if __name__ == "__main__":
    main()
