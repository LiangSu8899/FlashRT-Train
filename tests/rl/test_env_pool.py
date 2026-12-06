"""What the environment pool asks of its simulator processes (CPU, against a stand-in server)."""

import pathlib
import sys

import numpy as np
import pytest

from flashrt_train.rl.envs.libero import reset_check
from flashrt_train.rl.envs.libero.pool import EnvPool

STUB = str(pathlib.Path(__file__).with_name("stub_env_server.py"))
STATE = np.zeros(4)


@pytest.fixture
def make_pool(tmp_path):
    pools = []

    def make(**kwargs):
        pools.append(EnvPool(2, sys.executable, tmp_path, server=STUB, **kwargs))
        pools[-1].make("suite", "task")
        return pools[-1]

    yield make
    for pool in pools:
        pool.close()


def kept(replies):
    return [bool(head.get("keep_scene")) for head, _ in replies]


def test_a_scene_is_built_once_after_a_make_and_then_kept(make_pool):
    pool = make_pool(keep_scene=True)
    assert kept(pool.reset([0, 1], [STATE, STATE], [5, 6])) == [False, False]  # the first reset builds the scene
    replies = pool.reset([0], [STATE], [7])
    assert kept(replies) == [True] and replies[0][0]["scene_seed"] == 7 and replies[0][0]["arrays"] == ["init_state"]
    pool.make("suite", "task", ids=[0])  # a made environment has no scene yet
    assert kept(pool.reset([0, 1], [STATE, STATE])) == [False, True]
    assert kept(pool.reset([0, 1], [STATE, STATE])) == [True, True]


def test_every_reset_rebuilds_by_default(make_pool):
    pool = make_pool()
    for _ in range(3):
        replies = pool.reset([0, 1], [STATE, STATE], [5, 6])
        assert kept(replies) == [False, False] and all("keep_scene" not in head for head, _ in replies)


def test_the_simulator_state_comes_only_when_asked(make_pool):
    pool = make_pool(keep_scene=True)
    chunk = [np.zeros((10, 7), np.float32)] * 2
    assert all("sim_state" not in head for head, _ in pool.reset([0, 1], [STATE, STATE]) + pool.step([0, 1], chunk))
    asked = pool.reset([0, 1], [STATE, STATE], sim_state=True) + pool.step([0, 1], chunk, sim_state=True)
    assert all(head["sim_state"] is True for head, _ in asked)


def test_a_simulator_error_is_raised_with_its_reason_and_environment(tmp_path):
    for task, reason in (("broken", "environment 3: ValueError: no such task"), ("gone", "environment 3: its simulator ended without a reply")):
        pool = EnvPool(2, sys.executable, tmp_path, server=STUB, first=2)
        try:
            with pytest.raises(RuntimeError, match=reason):
                pool.make("suite", task, ids=[1])
        finally:
            pool.close()


def test_the_server_reports_what_stopped_it(tmp_path):
    """The real server, here without a task it can make (or without its simulator): the reason arrives, not a closed pipe."""
    pool = EnvPool(1, sys.executable, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="environment 0: [A-Za-z]+Error"):
            pool.make("no_such_suite", "no_such_task")
    finally:
        pool.close()


def toy_tasks(names):
    starts = np.arange(40, dtype=np.float64).reshape(10, 4)  # ten initial states of four numbers
    return {t: (name, starts + t) for t, name in enumerate(names)}


def test_the_reset_check_passes_a_scene_that_is_its_state_and_fails_the_others(tmp_path):
    names = ["plain", "seeded: the rebuild places by the seed", "sticky: an episode leaves a mark"]
    kept, control, seconds = reset_check.keep_scene_check("suite", toy_tasks(names), sys.executable, tmp_path, starts=3, chunks=12,
                                                          other_seeds=True, server=STUB)
    plain, seeded, sticky = kept
    assert control and set(seconds) == {"rebuilds", "keeps"}
    assert plain.passed and plain.comparisons == 3 * 13 and plain.first is None and plain.other_seed == ""
    # placed by the seed: another scene from the first kept reset on, in the model and in what is seen, the state the same
    assert not seeded.passed and seeded.first == "start 1, the reset: the views, its model" and seeded.state == seeded.comparisons
    assert seeded.other_seed == "start 1, the reset"
    # a mark left behind: the model and the state the same, the views not, from where the first episode left it
    assert not sticky.passed and sticky.model == sticky.state == sticky.comparisons and 0 < sticky.seen < sticky.comparisons
    assert sticky.first.endswith(": the views")


def test_a_caller_is_refused_the_tasks_that_fail(tmp_path, monkeypatch):
    server = lambda *a, **k: EnvPool(*a, **{**k, "server": STUB})  # noqa: E731
    monkeypatch.setattr(reset_check, "EnvPool", server)
    said = []
    reset_check.require("suite", toy_tasks(["plain", "plain too"]), sys.executable, tmp_path, chunks=6, say=lambda *a, **k: said.append(a[0]))
    assert len(said) == 1 and "tasks [0, 1] of suite" in said[0] and "the same episodes" in said[0]
    with pytest.raises(SystemExit, match="--keep-scene: task 1 of suite is not the same episode when the scene is kept"):
        reset_check.require("suite", toy_tasks(["plain", "seeded"]), sys.executable, tmp_path, chunks=6, say=lambda *a, **k: None)


def test_a_rebuild_that_is_not_a_function_of_its_reset_is_told_apart(tmp_path):
    names = ["plain", "counted: placed by how often it rebuilt", "envseed: placed by the environment's seed", "seeded: placed by the scene seed"]
    kept, control, _ = reset_check.keep_scene_check("suite", toy_tasks(names), sys.executable, tmp_path, starts=3, chunks=6, repeat=True,
                                                    server=STUB)
    plain, counted, envseed, seeded = kept
    assert control and plain.repeats and plain.passed
    # the same reset, another history: another scene from the first compared reset on; the environment's seed does not matter
    assert not counted.repeats and not counted.history.passed and counted.environment.passed
    assert counted.history.first == "start 1, the reset: the views, its model" and not counted.passed
    # the environment's seed places it: the same after any history, another scene in another environment; a kept scene is the same one
    assert not envseed.repeats and envseed.history.passed and not envseed.environment.passed and envseed.passed
    # placed by the scene seed: a function of the reset (it repeats), though not a scene to keep
    assert seeded.repeats and not seeded.passed
    assert reset_check.keep_scene_check("suite", toy_tasks(["plain"]), sys.executable, tmp_path, starts=1, chunks=2, server=STUB)[0][0].history is None
