"""Episodes from a pool of environments, with the policy on the engine's schedule.

The collector does not know the simulator. It needs

  * a pool: `reset(ids, initial_states, scene_seeds)`, and a step in two halves, `send_step(ids, action_chunks)` and
    `receive(ids)`; reset and receive return one `(header, observation)` per environment, a step's header carrying
    `steps` (environment steps taken) and `success`;
  * a policy adapter over a `Trainer`: `observation(observations, prompts)` (the engine's inputs for a batch, on the
    device), `prefix(inputs)` (the kept prefix), `env_actions(raw)` (the environment's actions from the model's), `horizon`, `trainer`.

The prefix, the chunk and its trace come from the trainer's policy schedule, or, given a `sampler`
(`flashrt_sampler.FlashRTSampler`), from FlashRT's batched pipeline in the trainer's arithmetic: the same bits from
the same observation, prompt and draws. FlashRT's prefix is handed to the trainer, which keeps it as its own: the
records the update reads and the critic's features are what the trainer's own prefix would have left.

Every environment step is one prefix and one sampled chunk. In a stochastic rollout one denoising step, drawn for the
round among the steps that have noise (or among `scored_steps` of them), is the flow-SDE transition and the others are
deterministic; that transition,
the prefix feature and the prefix record go to the buffer. With `bootstrap`, an episode the step limit cut also leaves
the prefix feature of the observation after its last chunk (`buffer.after`), for the critic to value.

Nothing is drawn from a stream (`draws.Draws`): an episode's noise is addressed by the episode's key and the
decision's index, and the stochastic step by the round's key and the decision's index. An episode therefore does not
depend on which other episodes share its batch, on their number, or on when they end.
"""

from __future__ import annotations

import time

import numpy as np

from flashrt_train import device

from .draws import NOISE, STEP_NOISE, Draws
from .flow import flow_schedule, one_stochastic_step, stochastic_steps
from .phases import Phases


class Collector:
    def __init__(self, policy, pool, prompts, *, action_dim: int, steps: int, noise_level: float, execute: int, max_steps: int,
                 draws: Draws, reward: float = 1.0, phases: Phases | None = None, sde_step: str = "euler-maruyama",
                 bootstrap: bool = False, scored_steps=None, sampler=None):
        self.policy, self.pool, self.prompts = policy, pool, prompts
        self.sampler = sampler  # None: the trainer's policy schedule samples the chunks
        self.trainer = policy.trainer
        self.action_dim, self.steps, self.execute, self.max_steps, self.reward = action_dim, steps, execute, max_steps, reward
        self.draws = draws
        self.bootstrap = bootstrap  # an episode the step limit cut leaves the feature of its last observation
        self.ode = flow_schedule(steps)
        self.sde = flow_schedule(steps, noise_level, sde_step) if noise_level else None
        self.stochastic = stochastic_steps(self.sde, scored_steps) if noise_level else []  # what a round's step is drawn among
        self.feature_dim = self.trainer.policy_feature_dim()
        self.clock = {"policy": 0.0, "sim": 0.0, "reset": 0.0}  # seconds: the policy, the simulators, and the resets among the simulators'
        self.phases = phases or Phases()
        self.calls = 0  # batched decisions served
        self._held = None  # device arrays of a decision, sized for the widest batch served so far

    def _arrays(self, n: int):
        """A decision's device arrays, kept and reused: the noise, the actions, the stochastic step's noise and the
        sampler's trace (one block per step), the features, a batch of records. A narrower batch uses their first
        elements."""
        if self._held is None or self._held["n"] < n:
            t, chunk = self.trainer, (n, self.policy.horizon, self.action_dim)
            steps = (self.steps * n, self.policy.horizon, self.action_dim)
            self._held = {"n": n, "noise": device.Array(t, chunk), "actions": device.Array(t, chunk), "eps": device.Array(t, steps),
                          "x": device.Array(t, steps), "v": device.Array(t, steps), "feat": device.Array(t, (n, self.feature_dim)),
                          "records": None}
        return self._held

    def _normals(self, stream, keys, decision):
        return self.draws.normals(stream, keys, [decision] * len(keys), (self.policy.horizon, self.action_dim))

    def _prefix(self, obs, active, feat):
        policy, phases = self.policy, self.phases
        held = policy.observation([obs[i] for i in active], [self.prompts[i] for i in active])
        phases.lap("observation to device")
        policy.prefix(held)
        phases.lap("prefix")
        self.trainer.policy_prefix_features(feat)
        phases.lap("prefix feature")
        return held

    def features(self, obs, active):
        """The prefix features of the active environments' observations (a device array [n, feature_dim], valid until
        the next decision); no chunk is sampled."""
        t0 = time.time()
        self.phases.start()
        feat = self._arrays(len(active))["feat"][: len(active)]
        self._prefix(obs, active, feat)
        self.trainer.synchronize()
        self.clock["policy"] += time.time() - t0
        return feat

    def act(self, obs, active, keys, decision, schedule, eps_step=None, trace=False, feat=None):
        """Prefix and one sampled chunk for the active environments at their `decision`-th decision: (raw actions,
        (trace x, trace v), prefix feature), device arrays valid until the next decision (the trace
        [steps, n, horizon, action_dim]). `keys` maps an environment to its episode's key; `feat`: where the features
        go (a device array [n, feature_dim]) instead of the collector's own."""
        t0 = time.time()
        policy, trainer, phases = self.policy, self.trainer, self.phases
        self.calls += 1
        phases.start()
        n = len(active)
        held = self._arrays(n)
        chunk, steps = (n, policy.horizon, self.action_dim), (len(schedule[0]), n, policy.horizon, self.action_dim)
        feat = held["feat"][:n] if feat is None else feat
        if self.sampler is None:
            self._prefix(obs, active, feat)  # the observation's arrays are the policy's until its next observation
        t, a, b, s = schedule
        noise_host = self._normals(NOISE, [keys[i] for i in active], decision)
        noise = held["noise"].first(n, chunk).set(noise_host)
        eps = eps_host = None
        if s is not None:  # noise only where the schedule has a nonzero sigma
            eps = held["eps"].first(steps[0], steps).zero_()
            eps_host = np.zeros(steps, np.float32)
            eps_host[eps_step] = self._normals(STEP_NOISE, [keys[i] for i in active], decision)
            eps[eps_step].set(eps_host[eps_step])
        actions = held["actions"].first(n, chunk)
        tx = held["x"].first(steps[0], steps) if trace else None
        tv = held["v"].first(steps[0], steps) if trace else None
        phases.lap("noise")
        if self.sampler is None:
            trainer.policy_sample_schedule(noise, actions, times=t, a=a, b=b, sigma=s, step_noise=eps, trace_x=tx, trace_v=tv)
        else:  # FlashRT's prefix and chunk from the same observation, prompt and draws; its prefix becomes the trainer's
            trainer.synchronize()
            prompts = [self.prompts[i] for i in active]
            got, x, v = self.sampler.sample([obs[i] for i in active], prompts, noise_host, schedule, eps_host)
            phases.lap("FlashRT")
            self.sampler.hand_over(trainer, policy.tokens(prompts)[1])
            trainer.policy_prefix_features(feat)
            phases.lap("prefix hand-over")
            actions.set(got)
            if trace:
                tx.set(x)
                tv.set(v)
        trainer.synchronize()
        phases.lap("sampler")
        self.clock["policy"] += time.time() - t0
        return actions, (tx, tv), feat

    def episodes(self, env_ids, init_states, episode_keys, round_key=None, buffer=None, records=None, scene_seeds=None, groups: int = 1):
        """One episode in each of the environments `env_ids`, from the given initial states and under the given
        episode keys (aligned with `env_ids`). With a buffer, the stochastic policy and its transitions (and their
        prefix records, when a store is given), the stochastic step addressed by `round_key`; without, the
        deterministic policy. Returns (success, buffer rows, environment steps), per environment.

        With `groups` > 1 the environments are dealt into that many contiguous groups that take turns: a group's
        simulators run its chunk while the policy serves the next group, so the device and the simulators work at the
        same time. The groups advance decision by decision in turn, which leaves the buffer's rows in the order one
        group would have written them, and an episode is the same episode either way: its draws are addressed, and
        the engine's result for it does not depend on the batch.

        `round_key` may be a list, one key per environment: several rounds collected at the same time, each by
        environments of its own. A batch shares its stochastic step, which goes by the round, so every round has its
        own groups, and the rounds' groups take turns together. A round's episodes and rows are those it has alone;
        only where its rows stand among the buffer's changes (they come interleaved with the other rounds')."""
        ids = list(env_ids)
        keys = dict(zip(ids, episode_keys))
        t0 = time.time()
        replies = self.pool.reset(ids, init_states, scene_seeds)
        took = time.time() - t0
        self.clock["sim"] += took
        self.clock["reset"] += took
        obs = {i: r[1] for i, r in zip(ids, replies)}
        steps, success = {i: 0 for i in ids}, {i: False for i in ids}
        rows_of = {i: [] for i in ids}
        rounds = round_key if isinstance(round_key, list) else [round_key] * len(ids)
        turns = []
        for key in dict.fromkeys(rounds):  # every round's environments in its own groups
            members = [i for i, r in zip(ids, rounds) if r == key]
            size = -(-len(members) // max(groups, 1))
            turns += [{"active": members[lo:lo + size], "decision": 0, "sent": None, "round": key} for lo in range(0, len(members), size)]
        while any(g["active"] or g["sent"] for g in turns):
            for g in turns:
                if g["sent"] is not None:  # the chunk this group was sent on its last turn
                    sent, row0 = g["sent"]
                    t0 = time.time()
                    replies = self.pool.receive(sent)
                    self.clock["sim"] += time.time() - t0
                    still, cut = [], []
                    for j, (i, (head, arrays)) in enumerate(zip(sent, replies)):
                        obs[i], steps[i], success[i] = arrays, steps[i] + head["steps"], head["success"]
                        if buffer is not None:
                            rows_of[i].append(row0 + j)
                            buffer.reward[row0 + j] = self.reward if head["success"] else 0.0
                        if not success[i] and steps[i] < self.max_steps:
                            still.append(i)
                        elif not success[i] and buffer is not None and self.bootstrap:
                            cut.append((i, row0 + j))
                    if cut:  # the step limit cut these episodes: what the critic will value past their last decision
                        feat = self.features(obs, [i for i, _ in cut]).numpy()
                        for (_, row), f in zip(cut, feat):
                            buffer.after[row] = f.copy()
                    g["active"], g["sent"], g["decision"] = still, None, g["decision"] + 1
                active, decision = g["active"], g["decision"]
                if not active:
                    continue
                row0 = None
                if buffer is not None:
                    n = len(active)
                    k = self.stochastic[self.draws.index(g["round"], decision, len(self.stochastic))]
                    raw, (tx, tv), _ = self.act(obs, active, keys, decision, one_stochastic_step(self.ode, self.sde, k), eps_step=k, trace=True,
                                                feat=buffer.feat[buffer.next_rows(n)])
                    t0 = time.time()
                    self.phases.start()
                    if records is not None:
                        if records.in_place:  # straight into the store's rows
                            self.trainer.policy_export(records.rows(buffer.n, n))
                            self.phases.lap("record export")
                        else:
                            held = self._arrays(n)
                            if held["records"] is None or held["records"].shape[0] < held["n"]:
                                held["records"] = device.Array(self.trainer, (held["n"], records.bytes), np.uint8)
                            rec = held["records"][:n]
                            self.trainer.policy_export(rec)
                            self.phases.lap("record export")
                            records.put(buffer.n, rec)
                            self.phases.lap("record store")
                    x_next = tx[k + 1] if k + 1 < self.steps else raw
                    row0 = buffer.append(tx[k], tv[k], x_next, k)
                    self.phases.lap("transition store")
                    self.clock["policy"] += time.time() - t0
                else:
                    raw, _, _ = self.act(obs, active, keys, decision, self.ode)
                t0 = time.time()
                self.phases.start()
                chunks = self.policy.env_actions(raw)[:, : self.execute]
                self.phases.lap("actions to host")
                self.pool.send_step(active, [chunks[j][: self.max_steps - steps[i]] for j, i in enumerate(active)])
                self.clock["policy"] += time.time() - t0
                g["sent"] = (list(active), row0)
        return success, rows_of, steps
