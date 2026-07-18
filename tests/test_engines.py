"""Tests for the swappable engines (tiny_learner.engines).

Parameterized over all three engines. The NumPy engine is skipped (via
``pytest.importorskip``) when NumPy is not installed, so the core stays
zero-dependency. Every assertion is anchored to a hand-checkable number, and
the same test code drives every engine -- that is the point of the interface.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner.engines import get_engine, make_naked_gd, GDConfig

ENGINE_NAMES = ["system_a", "system_b", "system_b_numpy"]


def load_engine(name):
    """Load an engine, skipping the NumPy one when NumPy is unavailable."""
    if name == "system_b_numpy":
        pytest.importorskip("numpy")
    return get_engine(name)


def scalar(engine, x):
    """Read a Python float out of an engine value (dual, tensor, or number)."""
    r = engine.get_r(x)
    if hasattr(r, "data"):        # NumPy engine: FlatTensor
        return float(r.data)
    return float(r)


def plain(engine, x):
    """Read nested Python values out of any engine tensor."""
    r = engine.get_r(x)
    if hasattr(r, "data"):
        return r.data.tolist()
    return r


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_gradient_anchor(name):
    # d/dtheta0 (theta0**2 + 3*theta0) at 2.0 = 2*2 + 3 = 7.0
    e = load_engine(name)

    def f(theta):
        t0 = theta[0]
        return e.tadd(e.tsqr(t0), e.tmul(3.0, t0))

    grad = e.nabla(f, [2.0])
    assert float(grad[0]) == pytest.approx(7.0)


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_broadcast_gradient(name):
    # f(theta) = tsum(tmul(w, xs)) with scalar w broadcast over vector xs.
    # d/dw sum_i (w * xs_i) = sum_i xs_i. A broadcast happens (scalar -> vector),
    # so the gradient must be summed back to a scalar.
    e = load_engine(name)
    xs = [1.0, 2.0, 3.0, 4.0]          # sum = 10.0

    def f(theta):
        w = theta[0]
        return e.tsum(e.tmul(w, xs))

    grad = e.nabla(f, [2.0])           # value of w is irrelevant to d/dw
    assert float(grad[0]) == pytest.approx(10.0)


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_vector_matrix_broadcast_parity(name):
    e = load_engine(name)
    matrix = [[1.0, 1.0], [2.0, 2.0]]

    def f(theta):
        result = e.tadd(theta[0], matrix)
        return e.tsum(e.tsum(result))

    result = e.tadd([1.0, 2.0], matrix)
    assert plain(e, result) == [[2.0, 3.0], [3.0, 4.0]]
    assert list(e.nabla(f, [[1.0, 2.0]])[0]) == pytest.approx([2.0, 2.0])


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_length_one_broadcast_gradient(name):
    e = load_engine(name)

    def f(theta):
        return e.tsum(e.tadd(theta[0], [2.0, 3.0]))

    assert list(e.nabla(f, [[1.0]])[0]) == pytest.approx([2.0])


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_unused_parameter_has_zero_gradient(name):
    e = load_engine(name)
    grad = e.nabla(lambda theta: e.tsqr(theta[0]), [2.0, 3.0])
    assert float(grad[0]) == pytest.approx(4.0)
    assert float(grad[1]) == pytest.approx(0.0)


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_constant_objective_has_zero_gradient(name):
    e = load_engine(name)
    grad = e.nabla(lambda theta: 1.0, [2.0])
    assert float(grad[0]) == pytest.approx(0.0)


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_list_results_accumulate_gradient(name):
    e = load_engine(name)

    def f(theta):
        return [e.tsqr(theta[0]), e.tmul(3.0, theta[0])]

    grad = e.nabla(f, [2.0])
    assert float(grad[0]) == pytest.approx(7.0)


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_list_containing_tensor_result(name):
    e = load_engine(name)
    grad = e.nabla(lambda theta: [e.tsqr(theta[0])], [[1.0, 2.0]])
    assert list(grad[0]) == pytest.approx([2.0, 4.0])


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_invalid_dot_dimensions_raise(name):
    e = load_engine(name)
    with pytest.raises(ValueError, match="dot requires equal final dimensions"):
        e.dot([1.0, 2.0, 3.0], [4.0, 5.0])


def test_numpy_integer_parameter_allows_fractional_gradient():
    e = load_engine("system_b_numpy")
    grad = e.nabla(lambda theta: e.tmul(theta[0], 0.5), [1])
    assert float(grad[0]) == pytest.approx(0.5)


@pytest.mark.parametrize("name", ENGINE_NAMES)
def test_swappable_optimizer_reduces_loss(name):
    # make_naked_gd(engine) must reduce a simple line-fit L2 loss.
    e = load_engine(name)
    xs = [2.0, 1.0, 4.0, 3.0]
    ys = [1.8, 1.2, 4.2, 3.3]

    def objective(theta):
        w, b = theta
        pred = e.tadd(e.tmul(w, xs), b)
        return e.tsum(e.tsqr(e.tsub(ys, pred)))

    init = [0.0, 0.0]
    init_loss = scalar(e, objective(init))

    history = make_naked_gd(e)(objective, init, GDConfig(lr=0.01, revs=500))
    final_loss = scalar(e, objective(history[-1]))

    assert final_loss < init_loss
    assert final_loss < 0.2
