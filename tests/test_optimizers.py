"""Tests for optimizers (tiny_learner.optimizers)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner import (
    l2_loss,
    tadd,
    tmul,
    naked_gd,
    mgd,
    rms_gd,
    adam_gd,
    GDConfig,
    MGDConfig,
    RMSPropConfig,
    AdamConfig,
)
from tiny_learner.optimizers import revise

XS = [2.0, 1.0, 4.0, 3.0]
YS = [1.8, 1.2, 4.2, 3.3]


def line(xs):
    def with_theta(theta):
        w, b = theta
        return tadd(tmul(w, xs), b)
    return with_theta


def objective():
    return l2_loss(line)(XS, YS)


def test_naked_gd_line_fit():
    obj = objective()
    init = [0.0, 0.0]
    init_loss = obj(init)

    history = naked_gd(obj, init, GDConfig(lr=0.01, revs=1000))
    final = history[-1]
    final_loss = obj(final)

    assert abs(final[0] - 1.05) < 0.05
    assert final_loss < 0.2
    assert final_loss < init_loss


def test_momentum_gd_reduces_loss():
    obj = objective()
    init = [0.0, 0.0]
    init_loss = obj(init)
    final = mgd(obj, init, MGDConfig(lr=0.005, revs=500, momentum=0.9))[-1]
    final_loss = obj(final)
    assert final_loss < init_loss
    assert final_loss < 1.0


def test_rms_gd_reduces_loss():
    obj = objective()
    init = [0.0, 0.0]
    init_loss = obj(init)
    final = rms_gd(obj, init, RMSPropConfig(lr=0.05, revs=500, decay=0.9))[-1]
    final_loss = obj(final)
    assert final_loss < init_loss
    assert final_loss < 1.0


def test_adam_gd_reduces_loss():
    obj = objective()
    init = [0.0, 0.0]
    init_loss = obj(init)
    final = adam_gd(obj, init, AdamConfig(lr=0.05, revs=500, momentum=0.9))[-1]
    final_loss = obj(final)
    assert final_loss < init_loss
    assert final_loss < 1.0


def test_revise_history_length():
    # revise returns the initial state plus one entry per revision.
    revs = 7
    history = revise(lambda x: x + 1, revs, 0)
    assert len(history) == revs + 1
    assert history[0] == 0
    assert history[-1] == revs
