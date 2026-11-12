"""Episodes from a pool of environments, with the policy on the engine's schedule.

The collector does not know the simulator. It needs

  * a pool: `reset(ids, initial_states)` and `step(ids, action_chunks)`, each returning one `(header, observation)`
    per environment, the step's header carrying `steps` (environment steps taken) and `success`;
  * a policy adapter over a `Trainer`: `prefix(observations, prompts)` (the engine's kept prefix for a batch),
    `env_actions(raw)` (the environment's actions from the model's), `horizon`, `device`, `trainer`.

Every environment step is one prefix and one sampled chunk. In a stochastic rollout one denoising step, drawn for the
batch, is the flow-SDE transition and the others are deterministic; that transition, the prefix record and the
critic's value go to the buffer.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .flow import flow_schedule, one_stochastic_step


class Collector:
    def __init__(self, policy, pool, prompts, *, action_dim: int, steps: int, noise_level: float, execute: int, max_steps: int,
                 generator, rng: np.random.Generator, reward: float = 1.0):
        self.policy, self.pool, self.prompts = policy, pool, prompts
        self.trainer, self.dev = policy.trainer, policy.device
        self.action_dim, self.steps, self.execute, self.max_steps, self.reward = action_dim, steps, execute, max_steps, reward
        self.gen, self.rng = generator, rng
        self.ode = flow_schedule(steps)
        self.sde = flow_schedule(steps, noise_level) if noise_level else None
        self.feature_dim = self.trainer.policy_feature_dim()
        self.clock = {"policy": 0.0, "sim": 0.0}

    def act(self, obs, active, schedule, eps_step=None, trace=False):
        """Prefix and one sampled chunk for the active environments: (raw actions, (trace x, trace v), prefix feature)."""
        t0 = time.time()
        policy, trainer, dev = self.policy, self.trainer, self.dev
        held = policy.prefix([obs[i] for i in active], [self.prompts[i] for i in active])  # alive until the sampler has run
        feat = torch.empty(len(active), self.feature_dim, device=dev)
        trainer.policy_prefix_features(feat)
        t, a, b, s = schedule
        n = len(active)
        noise = torch.randn(n, policy.horizon, self.action_dim, device=dev, generator=self.gen)
        eps = None
        if s is not None:  # noise only where the schedule has a nonzero sigma
            eps = torch.zeros(len(t), n, policy.horizon, self.action_dim, device=dev)
            eps[eps_step] = torch.randn(n, policy.horizon, self.action_dim, device=dev, generator=self.gen)
        actions = torch.empty_like(noise)
        tx = torch.empty(len(t), n, policy.horizon, self.action_dim, device=dev) if trace else None
        tv = torch.empty_like(tx) if trace else None
        trainer.policy_sample_schedule(noise, actions, times=t, a=a, b=b, sigma=s, step_noise=eps, trace_x=tx, trace_v=tv)
        trainer.synchronize()
        del held
        self.clock["policy"] += time.time() - t0
        return actions, (tx, tv), feat

    def episodes(self, init_states, buffer=None, records=None, value_head=None):
        """One episode per environment from the given initial states. With a buffer, the stochastic policy and its
        transitions; without, the deterministic policy. Returns (success, buffer rows, environment steps), per environment."""
        ids = list(range(len(init_states)))
        t0 = time.time()
        replies = self.pool.reset(ids, init_states)
        self.clock["sim"] += time.time() - t0
        obs = {i: r[1] for i, r in zip(ids, replies)}
        steps, success, active = {i: 0 for i in ids}, {i: False for i in ids}, list(ids)
        rows_of = {i: [] for i in ids}
        while active:
            if buffer is not None:
                k = int(self.rng.integers(0, self.steps))
                raw, (tx, tv), feat = self.act(obs, active, one_stochastic_step(self.ode, self.sde, k), eps_step=k, trace=True)
                t0 = time.time()
                with torch.no_grad():
                    value = value_head(feat)
                n = len(active)
                rec = torch.empty(n, records.bytes, dtype=torch.uint8, device=self.dev)
                self.trainer.policy_export(rec)
                records.put(slice(buffer.n, buffer.n + n), rec)
                x_next = tx[k + 1] if k + 1 < self.steps else raw
                row0 = buffer.append(tx[k], tv[k], x_next, k, feat, value)
                self.clock["policy"] += time.time() - t0
            else:
                raw, _, _ = self.act(obs, active, self.ode)
            chunks = self.policy.env_actions(raw)[:, : self.execute]
            t0 = time.time()
            replies = self.pool.step(active, [chunks[j][: self.max_steps - steps[i]] for j, i in enumerate(active)])
            self.clock["sim"] += time.time() - t0
            still = []
            for j, (i, (head, arrays)) in enumerate(zip(active, replies)):
                obs[i], steps[i], success[i] = arrays, steps[i] + head["steps"], head["success"]
                if buffer is not None:
                    rows_of[i].append(row0 + j)
                    buffer.reward[row0 + j] = self.reward if head["success"] else 0.0
                if not success[i] and steps[i] < self.max_steps:
                    still.append(i)
            active = still
        return success, rows_of, steps
