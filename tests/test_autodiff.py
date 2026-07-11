"""Tests for the reverse-mode autodiff core (tiny_learner.dual)."""

import os
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner import (
    nabla,
    add_00,
    sub_00,
    mul_00,
    div_00,
    exp_0,
    log_0,
    sqrt_0,
    square_0,
    sin_0,
    cos_0,
    tsum,
    tsqr,
)


def central_diff(f, x, h=1e-6):
    """Central-difference numerical derivative of a scalar function."""
    return (f(x + h) - f(x - h)) / (2 * h)


def test_worked_example_value_and_grad():
    # Companion blog worked example: f(x) = sin(x^2 + 3x) at x = 2.0.
    def f(x):
        return sin_0(add_00(square_0(x), mul_00(3.0, x)))

    # Value: evaluate on a plain float (primitives pass through non-duals).
    value = f(2.0)
    assert math.isclose(value, -0.5440211108893698, abs_tol=1e-9)

    grad = nabla(f, 2.0)
    assert math.isclose(grad, -5.873500703535167, abs_tol=1e-9)


def test_multipath_accumulation():
    # grad of x*x + 3x at x=2 is 2x + 3 = 7, accumulated over multiple paths.
    def f(x):
        return add_00(mul_00(x, x), mul_00(3.0, x))

    assert nabla(f, 2.0) == 7.0


def test_unary_primitives_vs_numerical():
    cases = [
        (exp_0, math.exp, [-1.0, 0.5, 2.0]),
        (log_0, math.log, [0.5, 1.0, 2.0]),          # positive only
        (sqrt_0, math.sqrt, [0.25, 1.0, 4.0]),        # positive only
        (square_0, lambda x: x ** 2, [-2.0, 0.5, 3.0]),
        (sin_0, math.sin, [-1.0, 0.5, 2.0]),
        (cos_0, math.cos, [-1.0, 0.5, 2.0]),
    ]
    for prim, primal, points in cases:
        for x in points:
            analytic = nabla(lambda d: prim(d), x)
            numeric = central_diff(primal, x)
            assert math.isclose(analytic, numeric, abs_tol=1e-4), (
                f"{prim} at {x}: {analytic} vs {numeric}"
            )


def test_binary_primitives_vs_numerical():
    # For each binary primitive, check both partials against central differences.
    cases = [
        (add_00, lambda a, b: a + b, [(2.0, 3.0), (-1.0, 0.5)]),
        (sub_00, lambda a, b: a - b, [(2.0, 3.0), (-1.0, 0.5)]),
        (mul_00, lambda a, b: a * b, [(2.0, 3.0), (-1.0, 0.5)]),
        (div_00, lambda a, b: a / b, [(2.0, 3.0), (-1.0, 0.5)]),
    ]
    for prim, primal, points in cases:
        for a, b in points:
            ga, gb = nabla(lambda t: prim(t[0], t[1]), [a, b])
            num_a = central_diff(lambda x: primal(x, b), a)
            num_b = central_diff(lambda x: primal(a, x), b)
            assert math.isclose(ga, num_a, abs_tol=1e-4), f"{prim} d/da {a},{b}"
            assert math.isclose(gb, num_b, abs_tol=1e-4), f"{prim} d/db {a},{b}"


def test_gradient_through_nested_structure():
    # sum of squares of a vector: grad is 2x elementwise.
    theta = [1.0, 2.0, 3.0, -4.0]

    def f(t):
        return tsum(tsqr(t))

    grad = nabla(f, theta)
    expected = [2 * x for x in theta]
    for g, e in zip(grad, expected):
        assert math.isclose(g, e, abs_tol=1e-9)
