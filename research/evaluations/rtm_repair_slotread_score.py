"""R6914. Score an unseen tool setting with a single displayed order per decision."""

import numpy as np
import rtm_repair_dispatch_verify as audit
import rtm_repair_slotread_data as src
import rtm_repair_slotread_policy as policy

io, PINS = src.io, src.PINS
DEST = src.file(6914, "score")
LOCK = "e8105c283a8d25a2dd858f03946372e3fc595542e53768e8fe32295af24216f8"
COMMIT = "b5718448679f140b167269418745f9c05171aad7"


def expected(data, choice, side, *, size=48):
    if (
        choice.shape != (2, 10, 2, 2, size, 4)
        or choice[:, 9].any()
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError("Unexpected decisions")
    action = choice.copy()
    action[:, 9] = src.SIGNS[:, side].T
    # Compare the two possible unseen returns for the requested operation.
    target = data["pair"][np.arange(size), side]
    table = np.unique(data["outputs"], return_inverse=True)[1].reshape(8, 3, 2)
    if (table[..., 0] == table[..., 1]).any():
        raise ValueError("Indistinguishable settings")
    predicted = table[target[:, None], 2, (action > 0).astype(int)]
    mass = audit.transitions(data["flip"])
    rate = np.zeros((2, 10, 2, 3, 4, size))
    for s, t in np.ndindex(2, 4):
        truth = table[target, 2, (src.SIGNS[t, side] > 0).astype(int)]
        right = predicted[:, :, :, s] == truth[:, None]
        hit = np.where(action[:, :, :, s] == 0, 0.5, right)
        rate += np.einsum("mrots,chs->mrocht", hit, mass[s, :, :, t]) / 2
    np.testing.assert_array_equal(rate[:, :, :, :, 0], rate[:, :, :, :, 3])
    read = (1 + action * src.SIGNS[:, side].T) / 2
    return rate, read[..., [1, 2]].mean((2, 3, 4, 5))


def screen(data, rate, passed):
    if rate.shape != (2, 10, 2, 3, 4, 48) or not np.isfinite(rate).all():
        raise ValueError("Invalid rates")
    trust = rate[:, :, :, :, 0].mean((2, 3))
    masks = np.stack([(data["pair"] != k).all(1) for k in range(8)])
    if not (masks.sum(1) == 36).all():
        raise ValueError("Bad tool counts")

    def diff(values):
        avg = values.mean(-1)
        return avg[:, 0] - avg[:, 1:8].max(1)

    mean = trust.mean(-1)
    gap = diff(trust)
    leave = np.stack([diff(trust[:, :, k]) for k in masks])
    return {
        "mean": mean,
        "gap": gap,
        "leave": leave,
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12) & passed,
        "relationGain": (rate[:, :, :, :, 0] - rate[:, :, :, :, 1]).mean((2, 4)),
        "repairGain": (rate[:, :, :, :, 3] - rate[:, :, :, :, 2]).mean((2, 4)),
    }


def report():
    if PINS[6913] != LOCK:
        raise ValueError("Policy differs")
    data = io.load(src.DEST, PINS[6910])
    pp = io.load(policy.DEST, LOCK)
    pair, side, lang, version = src.keys()
    np.testing.assert_array_equal(pair, data["pair"])
    for k, v in src.report()[1].items():
        np.testing.assert_array_equal(v, data[k])
    rate, read = expected(data, pp["choice"], side)
    # Reference here is the requested stored sign before damaging one record,
    # not the latent ground truth, which is unobserved in a physical replay.
    changes = []
    for n, m in enumerate(src.MODELS, 6911):
        raw = io.load(src.file(n, m), PINS[n])
        want = raw["physicalState"][0, np.arange(48), side]
        live = policy.vote(raw["physicalScore"])
        hit = (1 + live * want) / 2
        changes.append(
            [*hit.sum(1), np.sum((hit[0] == 1) & (hit[1] == 0) & (hit[2] == 1))]
        )
    return {
        "run": 6914,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6910, 6911, 6912, 6913)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "cases": ["same", "independent", "opposite"],
        "modes": ["trusted", "own", "wrong", "restored"],
        "layout": "Rate by model, method, order, relationship, mode and ticket. Conflict read is against the requested stored sign. Physical counts are reference hits before, during, and after damage, plus correct-to-wrong-to-correct against the requested pre-damage stored sign.",
    }, {
        "rate": rate,
        "side": side,
        "lang": lang,
        "version": version,
        "conflict": read,
        "physical": np.array(changes),
        **screen(data, rate, pp["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
