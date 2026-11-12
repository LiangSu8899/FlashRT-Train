"""Addressed draws: a decision's noise is a function of its address, whatever else is drawn (CPU)."""

import numpy as np

from flashrt_train.rl.draws import NOISE, STEP_NOISE, Draws


def test_a_draw_is_a_function_of_its_address():
    d = Draws(7)
    a = d.normal(NOISE, (0, 12), 5, (10, 32))
    d.normal(NOISE, (0, 99), 0, (10, 32))  # other draws in between do not move it
    d.index((0, 3), 5, 5)
    assert np.array_equal(a, Draws(7).normal(NOISE, (0, 12), 5, (10, 32)))
    assert a.dtype == np.float32 and a.shape == (10, 32)


def test_every_part_of_the_address_matters():
    d = Draws(7)
    base = d.normal(NOISE, (0, 12), 5, (10, 32))
    others = [d.normal(STEP_NOISE, (0, 12), 5, (10, 32)), d.normal(NOISE, (1, 12), 5, (10, 32)), d.normal(NOISE, (0, 13), 5, (10, 32)),
              d.normal(NOISE, (0, 12), 6, (10, 32)), Draws(8).normal(NOISE, (0, 12), 5, (10, 32))]
    for other in others:
        assert not np.array_equal(base, other)
        assert abs(float(np.corrcoef(base.ravel(), other.ravel())[0, 1])) < 0.2


def test_a_batch_is_its_rows():
    d = Draws(3)
    episodes, decisions = [(0, 4), (0, 9), (0, 2)], [7, 7, 1]
    block = d.normals(NOISE, episodes, decisions, (10, 32))
    assert block.shape == (3, 10, 32)
    for row, e, k in zip(block, episodes, decisions):
        assert np.array_equal(row, d.normal(NOISE, e, k, (10, 32)))
    assert np.array_equal(block[[2, 0]], d.normals(NOISE, [episodes[2], episodes[0]], [decisions[2], decisions[0]], (10, 32)))


def test_normals_are_standard_and_indices_cover_the_range():
    d = Draws(0)
    x = np.concatenate([d.normal(NOISE, (0, i), 0, (10, 32)).ravel() for i in range(200)])
    assert abs(float(x.mean())) < 0.02 and abs(float(x.std()) - 1.0) < 0.02
    seen = {d.index((0, r), t, 5) for r in range(40) for t in range(10)}
    assert seen == {0, 1, 2, 3, 4}
    assert d.index((0, 3), 4, 5) == Draws(0).index((0, 3), 4, 5)
