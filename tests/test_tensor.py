"""Tests for rank-polymorphic tensor ops (tiny_learner.tensor)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner import (
    rank,
    shape,
    tadd,
    tsum,
    dot,
    star,
    star2_1,
)


def test_rank_and_shape():
    t = [[[8, 8, 8]], [[8, 8, 8]], [[8, 8, 8]]]
    assert rank(t) == 3
    assert shape(t) == (3, 1, 3)

    assert shape([[[[8]]]]) == (1, 1, 1, 1)

    assert rank(5.0) == 0
    assert shape(5.0) == ()


def test_broadcast_scalar_over_vector():
    # ext2 lifts add: a scalar broadcasts across every element.
    assert tadd(2.0, [1.0, 2.0, 3.0]) == [3.0, 4.0, 5.0]


def test_broadcast_vector_over_matrix():
    # NOTE: tiny-learner's ext2 zips row-wise when the outer lengths match,
    # rather than numpy-style column broadcasting. With equal outer length (2),
    # element i of the vector is added to row i of the matrix.
    result = tadd([1.0, 2.0], [[1.0, 1.0], [2.0, 2.0]])
    assert result == [[2.0, 2.0], [4.0, 4.0]]


def test_tsum_reduces_rank():
    # tsum reduces rank by one.
    t = [[1.0, 2.0], [3.0, 4.0]]
    assert rank(t) == 2
    reduced = tsum(t)
    assert rank(reduced) == 1
    assert reduced == [3.0, 7.0]


def test_dot():
    assert dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == 32.0


def test_star_matrix_vector():
    w = [[1.0, 2.0], [3.0, 4.0]]
    v = [1.0, 1.0]
    # matrix-vector product: each row dotted with the vector.
    assert star2_1(w, v) == [3.0, 7.0]
    assert star(w, v) == [3.0, 7.0]
