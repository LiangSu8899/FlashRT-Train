"""The language model's rollout loop: a step's batch does not depend on which of its trajectories ends first, nor on
which starts first (the tasks that ran long before do)."""
import json
import types

import numpy as np

from flashrt_train.lm.rl import rollout, train, update


def _collector(tasks, start_order="longest", lanes=1):
    """A Collector without simulators or decoder, over one episode of each of the tasks."""
    collector = object.__new__(rollout.Collector)
    collector.a = types.SimpleNamespace(start_order=start_order)
    collector.tasks, collector.lengths = tasks, {}
    collector.samplers = [types.SimpleNamespace(outside={"sim_wait": 0.0, "idle": 0.0}, active=[]) for _ in range(lanes)]
    return collector


def _collected(ended):
    """What Collector.collect returns for four trajectories that end in the order ``ended``."""
    collector = _collector([""] * 8)
    given = [rollout.Trajectory(7, {}, group=(1, 0)) for _ in range(4)]
    for place, t in enumerate(given):
        t.seed_key = (1, place)

    def run(lane):
        assert [t.seed_key[1] for t in reversed(collector.waiting)] == [0, 1, 2, 3]  # started in their order
        collector.finished.extend(given[k] for k in ended)

    collector._run = run
    return given, collector.collect(given)


def test_a_batch_is_in_its_trajectories_order_whichever_ends_first():
    rows = [30, 50, 50, 20]  # two of the same rows
    orders = []
    for ended in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]):
        given, batch = _collected(ended)
        assert [t.seed_key[1] for t in batch] == [0, 1, 2, 3]
        assert all(a is b for a, b in zip(given, batch))
        samples = [types.SimpleNamespace(ids=np.zeros(rows[t.seed_key[1]])) for t in batch]
        orders.append([batch[i].seed_key[1] for i in update.batch_order(samples, range(4))])
    assert orders == [[3, 0, 1, 2]] * 3  # by rows; the equal ones by their places


def test_a_saved_batch_is_in_its_trajectories_order(tmp_path):
    (tmp_path / "trajectories").mkdir()
    places = [2, 0, 1]  # as they ended
    with open(tmp_path / "episodes.jsonl", "w") as f:
        for place in places:
            uid = f"{place:08x}" * 4
            f.write(json.dumps({"index": 7, "uid": uid, "end_reason": "env", "step": 1, "place": place}) + "\n")
            np.savez(tmp_path / "trajectories" / f"00007_{uid[:8]}.npz", ids=np.arange(4), prompt=2, mask=np.ones(2, np.uint8), log_probs=np.zeros(2, np.float32),
                     head_ids=np.zeros((2, 1), np.int64), head_log_probs=np.zeros((2, 1), np.float32), success=np.bool_(place == 0),
                     frames=np.zeros((1, 2, 2, 3), np.uint8))
    samples, records = train.saved_samples(str(tmp_path), encode=None, tag=1)
    assert [r["place"] for r in records] == [0, 1, 2]
    assert [s.name for s in samples] == [f"7/{p:08x}" for p in range(3)]
    assert [s.reward for s in samples] == [1.0, 0.0, 0.0]


def _batches(collector, lengths, batches=1):
    """The places of each batch's trajectories (two of each episode) as they start; a trajectory of episode k
    generates ``lengths[k]`` tokens, and they end last started first."""
    starts = []

    def run(lane):
        order = list(reversed(collector.waiting))
        starts.append([t.seed_key[1] for t in order])
        for t in reversed(order):
            t.task, t.end_reason, t.mask = collector.tasks[t.index], "env", [0, 0] + [1] * lengths[t.index]
            collector.finished.append(t)

    collector._run = run
    for step in range(1, batches + 1):
        given = [rollout.Trajectory(k, {}, group=(step, k)) for k in range(len(lengths)) for _ in range(2)]
        for place, t in enumerate(given):
            t.seed_key = (step, place)
        assert [t.seed_key[1] for t in collector.collect(given)] == list(range(len(given)))  # the batch: as given
    return starts


def test_the_tasks_that_ran_long_start_first():
    tasks, lengths = ["short", "long", "middle", "long"], [10, 900, 200, 700]
    given, longest = [0, 1, 2, 3, 4, 5, 6, 7], [2, 3, 6, 7, 4, 5, 0, 1]  # (the two episodes of a task in their order)
    assert _batches(_collector(tasks), lengths, 3) == [given, longest, longest]  # nothing known of the first batch
    assert _batches(_collector(tasks, "given"), lengths, 2) == [given, given]
    # two lanes: the first would take its sessions' worth of the long ones
    collector = _collector(tasks, lanes=2)
    collector.lengths = {"long": 800.0, "short": 10.0}
    trajectories = [rollout.Trajectory(k, {}) for k in range(4)]
    assert collector.start_order(trajectories) == trajectories


def test_a_task_not_run_yet_starts_between_the_long_and_the_short():
    collector = _collector(["short", "new", "long"])
    collector.lengths = {"short": 10.0, "long": 800.0}
    assert [t.index for t in collector.start_order([rollout.Trajectory(k, {}) for k in range(3)])] == [2, 1, 0]


def test_a_tasks_length_is_of_the_last_batch_that_ran_it():
    collector = _collector(["a", "b"])
    _batches(collector, [100, 7])
    assert collector.lengths == {"a": 100.0, "b": 7.0}
    _batches(collector, [30])  # (episode 0 alone)
    assert collector.lengths == {"a": 30.0, "b": 7.0}
