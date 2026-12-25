"""The language model's rollout loop with the tower on a thread beside it: an answer is asked for once the rows of the
frames it answers to are there, the other answers' steps go on meanwhile, and a trajectory's rows are the ones the
loop without the thread gives. Without simulators, decoder or tower."""
import threading
import time
import types
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from flashrt_train.lm.rl import rollout


class _Server:
    """Answers every request at its third tick, having asked for all its images at the first."""

    def __init__(self):
        self.requests, self.ticks, self.stats, self.sessions, self.decoding, self.filling, self.waiting = [], 0, {}, [], [], [], []

    def submit(self, ids, budget, stops, temperature, image, seed, tag):
        self.requests.append(types.SimpleNamespace(tag=tag, image=image, age=0, rows=None))
        return self.requests[-1]

    def idle(self):
        return not self.requests

    def abort(self, request):
        self.requests.remove(request)

    def tick(self):
        self.ticks += 1
        for r in self.requests:
            r.age += 1
            if r.rows is None:
                r.rows = [r.image(k) for k in range(len(r.tag.frames))]
        done = [r for r in self.requests if r.age == 3]
        self.requests = [r for r in self.requests if r.age < 3]
        return done


def _run(encode, looker, turns=3, count=4, server=None):
    """``count`` trajectories of ``turns`` turns, two new frames a turn; returns each one's rows by turn."""
    c = object.__new__(rollout.Collector)
    c.a = types.SimpleNamespace(start_order="given", sessions=2, stats_seconds=1e9, response_budget=100, temperature=1.0, seed=0)
    c.tasks, c.lengths, c.max_len, c.lock = [""], {}, 1000, threading.Lock()
    c.chat, c.sims = types.SimpleNamespace(stops=()), None
    lane = rollout.Lane(0, types.SimpleNamespace(), server or _Server(), encode, None, looker)
    c.lanes = c.samplers = [lane]
    seen = {}

    def ask(t, action):
        t.sim = Future()
        t.sim.set_result(None)

    def observed(lane, t, result):
        t.frames += [(t.seed_key[1], len(t.frames)), (t.seed_key[1], len(t.frames) + 1)]
        c._look(lane, t)

    def answered(lane, t, request):
        t.request = None
        seen.setdefault(t.seed_key[1], []).append(request.rows)
        if len(seen[t.seed_key[1]]) < turns:
            ask(t, None)
        else:
            lane.active.remove(t)
            c.finished.append(t)

    c._ask, c._observed, c._answered = ask, observed, answered
    given = [rollout.Trajectory(0, {}, group=0) for _ in range(count)]
    for place, t in enumerate(given):
        t.seed_key = (1, place)
    try:
        c.collect(given)
    finally:
        assert lane.active == [] and all(t.looking is None or t.looking.done() for t in given)  # (nothing of it still running)
    return seen


def _rows(frames):
    return [("rows", *f) for f in frames]


def test_the_thread_gives_the_rows_the_loop_gives():
    inline = _run(_rows, None)
    with ThreadPoolExecutor(1) as looker:
        behind = _run(_rows, looker)
    for place in range(4):
        assert behind[place] == inline[place]
        assert [len(rows) for rows in behind[place]] == [2, 4, 6]
        assert behind[place][-1] == [("rows", place, k) for k in range(6)]


def test_the_other_answers_go_on_while_the_tower_works():
    server, ticks = _Server(), []

    def encode(frames):
        if frames[0] == (1, 0):  # the second trajectory's first frames: held until the first one's answer has moved on
            for _ in range(2000):
                if server.ticks >= 3:
                    break
                time.sleep(0.001)
            ticks.append(server.ticks)
        return _rows(frames)

    with ThreadPoolExecutor(1) as looker:
        _run(encode, looker, server=server)
    assert len(ticks) == 1 and ticks[0] >= 3


def test_a_failure_of_the_tower_ends_the_batch():
    def encode(frames):
        raise RuntimeError("the tower")

    with ThreadPoolExecutor(1) as looker:
        with pytest.raises(RuntimeError, match="the tower"):
            _run(encode, looker)
