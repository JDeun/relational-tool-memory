"""R8076. Independently verify paired schedules across three seeds."""

import numpy as np
import rtm_repair_memoquotaact_verify as decisions
import rtm_repair_memoquotause_verify as usage
from rtm_repair_memoquotabatch_verify import _schedule


def _counterfactuals(d, action):
    rows = usage._rows(d)
    slot = action[..., 0]
    correct = np.ones((*slot.shape[:-1], 4, 2), bool)
    changed = np.zeros((*slot.shape[:-1], 2), int)
    for (group, old, rel, mode), row in rows.items():
        pref = int(usage.GROUPS[group][1] == "slate")
        ambiguous = int(mode >= 2)
        expected = 8 * pref + 6 + (old ^ rel) if ambiguous else 8 * (pref ^ mode) + 8
        correct[..., group, ambiguous] &= slot[..., row] == expected
        opposite = rows[group, 1 - old, rel, mode]
        flipped = action[..., row, 7]
        np.testing.assert_array_equal(
            flipped, slot[..., opposite], err_msg="flipped history"
        )
        changed[..., ambiguous] += flipped != slot[..., row]
        if mode == 3:
            np.testing.assert_array_equal(
                action[..., row, :],
                action[..., rows[group, old, rel, 2], :],
                err_msg="indistinguishable policies",
            )
    complete = correct.all(-1, keepdims=True)
    return np.concatenate((correct, complete), axis=-1).sum(-2), changed


def verify(d, y, z):
    seeds = d["seeds"]
    if seeds.shape != (3,) or seeds.dtype.kind not in "iu" or len(set(seeds)) != 3:
        raise ValueError("Expected three distinct seeds")
    _schedule({"steps": d["randomSteps"], "task": d["task"]}, d)
    _, targets, pref, mass = decisions._replay(d)
    lookup, _ = decisions._lookup(d, targets, pref, mass)
    decisions._check(y["direct"], lookup, "direct")
    full = int(mass[64:] @ (lookup[:, 0] == targets[64:]).all(-1))

    action = usage._actions(y["pred"], (3, 2, 2, 64, 10, 2))
    groups, flips = _counterfactuals(d, action)
    restored = (action[..., 0] == action[..., 8]).all(-1)
    correct = (y["pred"] == targets[64:, None, :]).all(-1)
    counts = np.einsum("r,ijmra->ijma", mass[64:], correct)
    gates = decisions._gates(counts.reshape(-1, 10), full, restored.ravel())
    passed = gates["pass"].reshape(restored.shape) & (groups[..., 2] >= 3)
    increase = counts[:, 1, :, 0] - counts[:, 0, :, 0]
    improve = passed[:, 1] & (100 * increase >= 5 * 256)
    median = np.sort(increase, axis=0)[1]
    result = {
        "accuracy": counts / 256,
        "groups": groups,
        "flips": flips,
        "restored": restored,
        "pass": passed,
        "both": gates["both"].reshape(restored.shape),
        "internal": gates["internal"].reshape(restored.shape),
        "gain": increase / 256,
        "improve": improve,
        "stable": (improve.sum(0) >= 2) & (100 * median >= 5 * 256),
    }
    for key, expected in result.items():
        decisions._check(z[key], expected, key)
    return result


def report(*, save=False):
    import rtm_repair_memoquotaseed_data as p

    d = p.io.load(p.DEST, p.PINS[8071])
    np.testing.assert_array_equal(d["seeds"], p.SEEDS)
    y = p.io.load(p.file(8074, "policy"), p.PINS[8074])
    z = p.io.load(p.file(8075, "score"), p.PINS[8075])
    result = verify(d, y, z)
    meta = {
        "run": 8076,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8071, 8074, 8075)],
        "layout": "Replay the regional grid and both training orders. Count exact actions in units of 1/256, rebuild conditional groups and check flipped histories, aliases, restorations and per-model seed criteria.",
    }
    if save:
        p.io.save(p.file(8076, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
