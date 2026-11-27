"""On-policy improvement of a flow policy with the rollout and the update on one arithmetic.

The engine side is `flashrt_train.native.Trainer`'s policy schedule and the update's own arithmetic beside it (the
transition's log-probability, the surrogate's gradient, the critic head); this package is the host side. It reaches
the engine through `flashrt_train.native` alone, holds what the engine reads in `flashrt_train.device.Array`s and
computes the rest in numpy: the loop's process imports no tensor framework.

    flow       the sampler's schedule, the flow-SDE transition, its log-probability
    draws      a rollout's random draws, addressed by episode and decision
    collect    episodes from a pool of environments; the scored transition of every decision
    records    the kept prefix of every transition, between the rollout and the update
    buffer     an iteration's transitions
    returns    GAE, advantage normalization
    value      the critic head on the prefix features: how it starts, its loss as a formula
    ppo        the likelihood-ratio update
    recap      advantage-conditioned improvement from collected experience: the labels and the supervised sample
    readings   what an iteration checks about itself: replay, the first step's gradient, what moved
    checkpoint the run's state between two iterations, resumed on the same bits
    phases     wall time by phase
    envs       environments it has been run against (each brings its own dependencies)
"""
