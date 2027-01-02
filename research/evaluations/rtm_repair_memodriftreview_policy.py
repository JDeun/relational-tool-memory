"""R8113. Choose one archived observation before looking up the original reading."""

import numpy as np
import rtm_repair_memodriftpair_data as source

io, PINS = source.io, source.PINS
REG = "b450210fa2edd6189b878c8bfe09cb55fffe3115"
SEED = 811301


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodriftreview-{label}.json"


DEST = file(8113, "policy")


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    initial = rng.integers(4, size=1024)
    cause = rng.integers(4, size=1024)
    state = initial.copy()
    trajectory = []
    for _ in range(4):
        cause = np.where(rng.random(1024) < 1 / 8, rng.integers(4, size=1024), cause)
        change = np.where(rng.random(1024) < 1 / 4, rng.integers(4, size=1024), cause)
        state = state ^ change
        trajectory.append(state)
    weak = rng.integers(4, size=1024)
    error = np.where(np.arange(4) == weak[:, None], 7 / 16, 1 / 16)
    noise = (rng.random(error.shape) < error).astype(int)
    return initial, np.stack(trajectory, 1), error, noise


def capture(d, env, call, select):
    initial, trajectory, error, noise = env
    archive = np.empty((1024, 4), int)
    obs = np.empty_like(archive)
    old = np.empty_like(archive)
    for r, t in np.ndindex(1024, 4):
        i = 256 + (r // 32) * 16
        pref = str(d["preferred"][i])
        base = int(d["keys"][i, 4 + 2 * (t % 2)])
        old[r, t] = base
        actual = int((trajectory[r, t] >> (1 - t % 2)) & 1)
        archive[r, t] = call(
            str(d["transport"][i]), "south", pref, 2 + (base ^ actual), pref, 7
        )
        obs[r, t] = base ^ archive[r, t] ^ noise[r, t]
    # Only these three arrays are exposed to the selecting policy.
    policy = select(initial.copy(), obs.copy(), error.copy())
    return dict(
        initial=initial, obs=obs, error=error, **policy, old=old, archive=archive
    )


def report():
    from rtm_repair_memodriftreview_filter import choose
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8104])
    h = capture(d, generate(), accepts, choose)
    return {
        "run": 8113,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8104]],
        "layout": "32 independent histories per service provider. The selector receives only initial status, four recorded bits and channel error rates. Archive is kept for the subsequent single-receipt lookups.",
    }, h


if __name__ == "__main__":
    io.save(DEST, *report())
