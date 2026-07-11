"""Fit a straight line y = w*x + b with plain gradient descent.

Dataset and expected result from the companion blog series:
theta converges to about [1.05, ~0.0] with the loss near zero.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner import l2_loss, naked_gd, tadd, tmul, GDConfig


# Models are user-land: the engine only needs `model(xs)(theta)`.
def line(xs):
    def with_theta(theta):
        w, b = theta
        return tadd(tmul(w, xs), b)
    return with_theta


def main() -> None:
    xs = [2.0, 1.0, 4.0, 3.0]
    ys = [1.8, 1.2, 4.2, 3.3]

    objective = l2_loss(line)(xs, ys)
    initial_theta = [0.0, 0.0]

    print(f"Initial loss: {objective(initial_theta):.6f}")

    config = GDConfig(lr=0.01, revs=1000)
    history = naked_gd(objective, initial_theta, config)
    final_theta = history[-1]

    print(f"Final theta: {final_theta}")
    print(f"Final loss:  {objective(final_theta):.6e}")


if __name__ == "__main__":
    main()
