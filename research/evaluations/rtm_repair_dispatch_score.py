"""R6902. Grade library outputs under complete observation and correction laws."""

from math import comb

import numpy as np
import rtm_repair_dispatch_data as src

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "52be87bb654f722cd0d600e68cb67e76b9bf8b7099d0e2b613d29c8a71effab9"
COMMIT = "094ec7c5e73ccf89d4899b7097c49bb940c44875"
DEST = src.file(6902, "score")
MODES = ("trusted", "own", "wrong", "restored")
CASES = ("same", "independent", "opposite")


def counts(n, c):
    p = (1 + c * 0.6 * 0.25) / 2
    return np.array([comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)])


def transition(flip, old, relation, weak):
    # Current sign pairs index the rows. Distribution across corrected pairs
    # is marginalized over the history, including the randomized boundary.
    purchase = np.outer(counts(16, old), counts(20, relation))
    response = src.SIGNS.copy()
    result = []
    for mode in MODES:
        if mode in ("wrong", "restored"):
            response[:, weak] *= -1
        channel = np.eye(4)
        for j, (u, v) in enumerate(response):
            x = j ^ (1 << (1 - weak)) if mode == "wrong" else j
            p = (
                0.0
                if mode == "own"
                else (purchase * flip)[:, (np.arange(21) - 10) * u * v < 0].sum()
            )
            channel[j] = 0
            channel[j, x] = 1 - p
            channel[j, x ^ (1 << (1 - weak))] = p
        result.append(channel)
    a = np.stack(result)
    np.testing.assert_array_equal(a[0], a[-1])
    np.testing.assert_allclose(a.sum(-1), 1, atol=1e-13)
    return a


def outcomes(data, choice, side):
    # Compare serialized stage-2 return IDs for the requested tool, not target IDs
    # supplied to a reader. Use stage-1 outputs to recover current observations.
    if choice.shape != (2, 9, 48, 4) or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Missing decisions")
    table = np.unique(data["outputs"], return_inverse=True)[1].reshape(12, 3, 2)
    if not (table[..., 0] != table[..., 1]).all():
        raise ValueError("Non-identifying responses")
    target = data["pair"][48:][np.arange(48), side]
    bits = (src.SIGNS + 1) // 2
    family = data["pair"][48:]
    receipt = table[family[:, None, :], 1, bits[None]]
    decoded = receipt == table[family[:, None, :], 1, 1]
    np.testing.assert_array_equal(decoded, np.broadcast_to(bits, (48, 4, 2)))
    actual = table[target[:, None], 2, bits[:, side].T]
    hit = []
    for strong in (0, 1):
        action = choice.copy()
        action[:, 6] = src.SIGNS[:, strong]
        action[:, 8] = src.SIGNS[:, side].T
        guessed = table[target[:, None], 2, (action > 0).astype(int)]
        hit.append(
            np.where(
                action[..., None, :] == 0,
                0.5,
                actual[:, :, None] == guessed[..., None, :],
            )
        )
    return np.stack(hit)


def integrate(data, choice, side):
    hit = outcomes(data, choice, side)
    result = np.zeros((2, 9, 3, 4, 48))
    for old in (-1, 1):
        for case, c in enumerate((old, 0, -old)):
            true_mass = (1 + c * src.SIGNS.prod(-1)) / 4
            for strong in (0, 1):
                q = np.array([0.8, 0.625])[:: 1 - 2 * strong]
                noise = np.where(
                    src.SIGNS[:, None] == src.SIGNS[None, :], q, 1 - q
                ).prod(-1)
                response = transition(data["flip"], old, c, 1 - strong)
                mass = true_mass[:, None] * noise
                joint = np.einsum("ij,hjk->hik", mass, response)
                result[:, :, case] += (
                    np.einsum("mrtik,hik->mrht", hit[strong], joint) / 4
                )
    np.testing.assert_array_equal(result[:, :, :, 0], result[:, :, :, 3])
    return result


def screen(rate, pairs):
    if (
        rate.shape != (2, 9, 3, 4, 48)
        or not np.isfinite(rate).all()
        or pairs.shape != (48, 2)
    ):
        raise ValueError("Unexpected trial shape")
    full = rate[:, :, :, 0].mean(2)

    def margin(r):
        return r[:, 0] - r[:, 1:7].max(-1)

    mean = full.mean(-1)
    gap = margin(mean)
    masks = np.stack([(pairs != k).all(-1) for k in range(6, 12)])
    if not (masks.sum(-1) == 32).all():
        raise ValueError("Endpoint deletion incomplete")
    delete = np.stack([margin(full[:, :, m].mean(-1)) for m in masks])
    return {
        "mean": mean,
        "gap": gap,
        "leave": delete,
        "masks": masks,
        "unique": (gap >= 0.01 - 1e-12) & (delete.min(0) > 1e-12),
        "overOff": mean[:, 0] - mean[:, 5],
        "relationGain": (rate[:, :, :, 0] - rate[:, :, :, 1]).mean(-1),
        "repairGain": (rate[:, :, :, 3] - rate[:, :, :, 2]).mean(-1),
    }


def report():
    if PINS[6901] != LOCK:
        raise ValueError("Wrong policy lock")
    a = io.load(src.DEST, PINS[6898])
    generated = src.inputs()
    for k, v in generated.items():
        np.testing.assert_array_equal(a[k], v)
    edge, side, lang, version = np.unravel_index(
        np.random.default_rng(src.SEEDS[1]).permutation(48), (6, 2, 2, 2)
    )
    pair = a["pair"][48:]
    np.testing.assert_array_equal(
        pair, np.stack([edge + 6, (edge + 1) % 6 + 6], axis=1)
    )
    decision = io.load(src.file(6901, "policy"), LOCK)["choice"]
    rate = integrate(a, decision, side)
    desired = src.SIGNS[:, side].T
    read = (1 + decision * desired) / 2
    read[:, 6] = np.where(src.SIGNS[:, 0] == src.SIGNS[:, 1], 1.0, 0.5)
    read[:, 8] = 1.0
    return {
        "run": 6902,
        "registration": REG,
        "sources": [PINS[6898], PINS[6901]],
        "freeze": LOCK,
        "commit": COMMIT,
        "readers": src.READERS,
        "cases": CASES,
        "modes": MODES,
        "quality": [0.8, 0.625],
        "layout": "Expected unseen return hit by backbone, reader, current relation, evidence mode and ticket. Common/opposite read accuracy is relative to stored signs, before noisy target grading. Both possible strong assignments equally likely. Endpoint deletion removes a tool from either side.",
    }, {
        "side": side,
        "lang": lang,
        "version": version,
        "rate": rate,
        "agree": read[..., [0, 3]].mean(-1),
        "conflict": read[..., [1, 2]].mean(-1),
        **screen(rate, pair),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
