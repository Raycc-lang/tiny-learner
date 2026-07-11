"""Tests for the neural-network kit (tiny_learner.network)."""

import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner import (
    network_shape_list,
    init_theta,
    k_relu,
    k_relu_linear_out,
    l2_loss,
    sampling_obj,
    adam_gd,
    AdamConfig,
    shape,
)


def test_network_shape_list():
    shapes = network_shape_list([6, 3], 4)
    assert shapes == [(6, 4), (6,), (3, 6), (3,)]


def test_init_theta_shapes():
    shapes = network_shape_list([6, 3], 4)
    random.seed(0)
    theta = init_theta(shapes)
    assert [shape(p) for p in theta] == shapes


def test_bias_zero_weights_nonzero():
    random.seed(0)
    theta = init_theta(network_shape_list([6, 3], 4))
    weights = [theta[0], theta[2]]   # rank-2 weight matrices
    biases = [theta[1], theta[3]]    # rank-1 bias vectors

    for b in biases:
        assert all(x == 0.0 for x in b)

    for w in weights:
        flat = [x for row in w for x in row]
        assert any(x != 0.0 for x in flat)


def _batch():
    return [
        [5.1, 3.5, 1.4, 0.2],
        [6.2, 2.9, 4.3, 1.3],
    ]


def test_forward_pass_shapes():
    random.seed(0)
    theta = init_theta(network_shape_list([6, 3], 4))
    batch = _batch()

    # The network is applied per sample; a batch of two 4-feature inputs
    # yields two 3-vectors -> shape (2, 3).
    out_relu = [k_relu(2)(x)(theta) for x in batch]
    out_linear = [k_relu_linear_out(2)(x)(theta) for x in batch]

    assert shape(out_relu) == (2, 3)
    assert shape(out_linear) == (2, 3)


def _model(xs):
    def with_theta(theta):
        return [k_relu_linear_out(2)(x)(theta) for x in xs]
    return with_theta


def test_tiny_training_decreases_loss():
    random.seed(0)
    # 6 synthetic samples, two per class, 4 features.
    xs = [
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [7.0, 3.2, 4.7, 1.4],
        [6.4, 3.2, 4.5, 1.5],
        [6.3, 3.3, 6.0, 2.5],
        [5.8, 2.7, 5.1, 1.9],
    ]
    ys = [
        [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
    ]

    theta = init_theta(network_shape_list([6, 3], 4))

    def full_loss(th):
        return sum(l2_loss(_model)(xs, ys)(th))

    init_loss = full_loss(theta)
    obj = sampling_obj(l2_loss(_model), xs, ys, batch_size=6)
    final = adam_gd(obj, theta, AdamConfig(lr=0.01, revs=300, momentum=0.85, decay=0.9))[-1]
    final_loss = full_loss(final)

    assert final_loss < init_loss
