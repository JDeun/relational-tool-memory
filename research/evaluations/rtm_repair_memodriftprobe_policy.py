"""R8110. Acquire one actual preview per time and expose a possibly faulty record."""

import numpy as np
import rtm_repair_memodriftpair_data as source
from rtm_repair_memodriftprobe_filter import simulate

io, PINS = source.io, source.PINS
REG = "e35ea63a5534475b5df3b448de04d6de60f2760e"
SEED = 811001


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodriftprobe-{label}.json"


DEST = file(8110, "policy")


def generate(seed=SEED, *, refresh=1 / 8, uniform=1 / 4, error=1 / 8):
    rng = np.random.default_rng(seed)
    initial = rng.integers(4, size=128)
    cause = rng.integers(4, size=128)
    state = initial.copy()
    truth, regime = [], []
    for _ in range(24):
        cause = np.where(rng.random(128) < refresh, rng.integers(4, size=128), cause)
        change = np.where(rng.random(128) < uniform, rng.integers(4, size=128), cause)
        state = state ^ change
        truth.append(state)
        regime.append(cause)
    noise = (rng.random((128, 24, 2)) < error).astype(int)
    return initial, np.array(truth).T, np.array(regime).T, noise


def acquire(d, environment, call):
    initial, truth, _, noise = environment
    old = d["keys"][256::16, 4::2].astype(int)
    # A preview uses the selected service only, not either target request.
    receipts = np.full((2, 128, 24), -1, int)
    visited = np.zeros((2, 24), bool)

    def query(j, t, indices):
        if (
            visited[j, t]
            or indices.shape != (128,)
            or not np.isin(indices, (0, 1)).all()
        ):
            raise ValueError("One batch of 128 probes per step and policy")
        visited[j, t] = True
        observations = np.empty(128, int)
        for row, card in enumerate(indices):
            g = row // 4
            i = 256 + 16 * g
            pref = str(d["preferred"][i])
            changed = int((truth[row, t] >> (1 - card)) & 1)
            mode = 2 + int(old[g, card] ^ changed)
            answer = call(str(d["transport"][i]), "south", pref, mode, pref, 7)
            receipts[j, row, t] = int(answer)
            observations[row] = int(answer) ^ old[g, card] ^ noise[row, t, card]
        return observations

    h = simulate(initial.copy(), query)
    if not visited.all() or not np.isin(receipts, (0, 1)).all():
        raise ValueError("Incomplete acquisition")
    return {**h, "initial": initial, "receipts": receipts}


def report():
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8104])
    h = acquire(d, generate(), accepts)
    return {
        "run": 8110,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8104]],
        "layout": "Four trajectories per provider. Alternating vs one-step expected joint accuracy acquisition. Each of the 6144 selected service probes is executed locally. True trajectory, corruption and cause remain outside the filter.",
    }, h


if __name__ == "__main__":
    io.save(DEST, *report())
