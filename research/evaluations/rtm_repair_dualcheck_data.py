"""R6851. Paired library histories with held-out current responses."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_pairwrite_data as prior
from rtm_prefix_locks import PINS
from rtm_repair_focus_tools import FAMILIES, call

REG = "a3872d65b42e2809e188ec3347398730882978cf"
MODELS, READERS = prior.MODELS, prior.READERS
METHODS = ("adaptive", "full", "last4", "product", "priority")
SCENARIOS = ("stable", "onset", "changed", "returned")
SEEDS = (685101, 685102)
STAGES = ("past", "probe", "target", "experiment")
LAW = np.asarray(
    [
        [[0.68, 0.22, 0.06, 0.04], [0.44, 0.06, 0.06, 0.44]],
        [[0.55, 0.25, 0.15, 0.05], [0.38, 0.12, 0.12, 0.38]],
    ]
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-dualcheck-{label}.json"


DEST = file(6851, "data")


def library():
    requests = []
    outputs = []
    for a, b, t in np.ndindex(6, 2, 4):
        (x0, v0), (x1, v1) = (call(a, b, k, STAGES[t]) for k in range(2))
        if x0 != x1 or v0 == v1:
            raise ValueError("Uninformative library setting")
        requests.append(x0)
        outputs.extend([v0, v1])
    if any(len(set(requests[i : i + 4])) != 4 for i in range(0, len(requests), 4)):
        raise ValueError("Repeated input")
    return np.array(requests).reshape(6, 2, 4), np.array(outputs).reshape(6, 2, 4, 2)


def bits(code):
    return (code[..., None] >> np.array([1, 0], np.uint8)) & 1


def simulate(j):
    rng = np.random.default_rng(SEEDS[j])
    shape = (24, 64)
    kind = rng.integers(2, size=shape)
    swap = rng.integers(2, size=shape)
    signs = rng.integers(4, size=shape)
    flip = rng.integers(1, 3, size=shape)
    u = rng.random((*shape, 25))
    cdf = LAW[j, kind].cumsum(-1)
    raw = (u[..., None] >= cdf[..., None, :3]).sum(-1)
    reverse = ((raw & 1) << 1) | (raw >> 1)
    shifts = np.where(swap[..., None], reverse, raw) ^ signs[..., None]
    masks = np.zeros((4, 25), np.uint8)
    masks[1, 24] = 1
    masks[2, 18:] = 1
    masks[3, 14:20] = 1
    changes = shifts[None] ^ (masks[:, None, None, :] * flip[None, ..., None])
    start = rng.integers(4, size=(*shape, 25), dtype=np.uint8)
    end = start[None] ^ changes.astype(np.uint8)
    return start, end


def generate(pairs):
    if pairs.shape != (6, 2, 2, 2) or not np.array_equal(
        np.sort(pairs.ravel()), np.arange(48)
    ):
        raise ValueError("Invalid ticket pairing")
    ticket_pair = np.empty(48, int)
    ticket_pair[pairs.reshape(24, 2)] = np.arange(24)[:, None]
    inputs, table = library()
    draws = [simulate(j) for j in range(2)]
    before = np.stack([s for s, _ in draws])
    after = np.stack([e for _, e in draws])
    # Decode the flag from the library's serialized response at each stage.
    lookup = (table == table[..., 1:2]).astype(np.uint8)

    def decode(state, t):
        signals = bits(state)
        family = np.arange(24)[:, None, None, None] // 4
        return lookup[family, np.arange(2), t, signals]

    a = decode(before, 0)
    b = decode(after[..., :24], 3)
    delta = a[:, None, ..., :24, :] ^ b
    history = 2 * delta[..., 0] + delta[..., 1]
    np.testing.assert_array_equal(history, before[:, None, ..., :24] ^ after[..., :24])
    return {
        "inputs": inputs,
        "table": table,
        "past": before,
        "observed": after[..., :24],
        "history": history,
        "ticketPair": ticket_pair,
    }, after[..., -1]


def report():
    pairs = io.load(prior.file(6848, "score"), PINS[6848])["pairs"]
    public, _ = generate(pairs)
    return {
        "run": 6851,
        "registration": REG,
        "sources": [PINS[n] for n in (6844, 6848)],
        "libraries": FAMILIES,
        "stages": STAGES,
        "seeds": SEEDS,
        "scenarios": SCENARIOS,
        "layout": "Actual serialized response table by library, axis, input stage and flag. Past by panel, pair, path and time including current baseline. Observed adds change schedule and excludes the current response. History is two-bit XOR encoded with left as the high bit. No future flags.",
    }, public


if __name__ == "__main__":
    io.save(DEST, *report())
