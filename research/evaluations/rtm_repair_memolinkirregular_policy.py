"""R8164. Replicate with unannounced changes beyond the filter's support."""

import numpy as np
import rtm_repair_memolinkstream_policy as trial

old, source = trial.old, trial.source
io, PINS = trial.io, trial.PINS
REG = "e184cf0f8b677153a84200cfedc7e3830d1312e1"
SEED = 816401


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinkirregular-{label}.json"
    )


DEST = file(8164, "policy")


def schedule(seed=SEED):
    rng = np.random.default_rng(seed + 4)
    direction = rng.integers(2, size=32)
    bounds = np.arange(64, 256, 64) + rng.integers(-24, 25, size=(32, 3))
    phase = (np.arange(256)[None, :, None] >= bounds[:, None, :]).sum(-1)
    q = np.array([1, 4, 7, 1])[phase]
    return direction, bounds, np.where(direction[:, None] == 0, q, 8 - q).ravel()


def world(switch, seed=SEED):
    flag, error, bits = old.base.reports(seed)[2:]
    rng = np.random.default_rng(seed + 1)
    high = rng.integers(2, size=8192)
    count = rng.binomial(8, (1 + 6 * high) / 8)
    cutoff = schedule(seed)[2] if switch else np.full(8192, 2)
    flipped = (rng.integers(8, size=8192) < cutoff).astype(np.int64)
    new = rng.integers(8, size=8192) < 1 + 6 * (high ^ flipped)
    code = np.where(
        new, rng.choice([1, 2, 4, 6, 7], size=8192), rng.choice([5, 5, 3, 0], size=8192)
    )
    return (flag, error, bits.reshape(-1, 2), code), count, high, flipped


def capture(d, switch, call, policy):
    env, count, _, _ = world(switch)
    public, archive, outcomes = old.measure(d, env, call)
    prob = old.base.prepare(public)
    public["currentFlags"] = public.pop("current")
    out = trial.audit_choices(prob, count, outcomes, policy)
    return dict(**public, archive=archive, prob=prob, count=count, **out)


def report():
    from rtm_repair_memolinkstream_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8143])
    cases = [capture(d, s, accepts, infer) for s in (True, False)]
    return {
        "run": 8164,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8143]],
        "policies": trial.POLICIES,
        "layout": "Unknown irregular shifts and stable control with common randomness. No retuning from R8161. Each of 32 independent streams contains 256 consecutive cases. Pre-observation risk and loss use no current intervention responses to set the prior. Five decisions per case, three observations each.",
    }, {k: np.stack([c[k] for c in cases]) for k in cases[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
