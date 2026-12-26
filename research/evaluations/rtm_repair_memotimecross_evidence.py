"""CPU reconstruction of the conditional selector, including its learned query."""

import numpy as np
from rtm_repair_memopair_replay import replay


def check(x, idx, raw, prior):
    rebuilt = replay(raw["sim"], raw["observed"])
    eq = np.testing.assert_array_equal
    eq(raw["partialmask"], rebuilt["mask"])
    eq(raw["partialchoice"], rebuilt["choice"])
    np.testing.assert_allclose(
        raw["partialpeaks"], rebuilt["peaks"], rtol=0, atol=1e-12
    )
    active = x["allow"]
    ids = idx[active]
    evidence = rebuilt["mask"][ids].sum(1)
    probe = rebuilt["choice"][ids]
    q, main, other = [(probe >> s) & 1 for s in (2, 1, 0)]
    axes = np.stack([q, main, other, 1 - (main ^ other)], axis=-1)
    support = (2 * axes - 1)[:, :, None] * np.array([-1, 1])
    h = x["testQuery"][active].astype(float)
    query = (h / np.linalg.norm(h, axis=-1, keepdims=True)) @ prior[
        "slot_query.weight"
    ].T
    for k, bit in enumerate((0, 1, 0, 0, 1, 0, 1)):
        omit = (evidence > 1) & (k < 5)
        peaks = rebuilt["peaks"][ids, 2 * omit.astype(int)].astype(np.float32)
        z = (32 * prior["slot_sharp"]) * peaks + (
            6 * prior["slot_trust"] * (2 * bit - 1)
        ) * support.reshape(-1, 8)
        if k not in (3, 4):
            ordered = np.sort(z, axis=1)
            weight = np.maximum(0, 1 - (ordered[:, -1] - ordered[:, -2]))
            z = z + weight[:, None] * query
        np.testing.assert_allclose(z, x["scores"][active, k], rtol=1e-6, atol=2e-5)
        eq(z.argmax(1), x["scores"][active, k].argmax(1))
