"""The language model's rollout loop: a step's batch does not depend on which of its trajectories ends first."""
import json
import types

import numpy as np

from flashrt_train.lm.rl import rollout, train, update


def _collected(ended):
    """What Collector.collect returns for four trajectories that end in the order ``ended``."""
    collector = object.__new__(rollout.Collector)
    collector.samplers = [types.SimpleNamespace(outside={"sim_wait": 0.0, "idle": 0.0}, active=[])]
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
