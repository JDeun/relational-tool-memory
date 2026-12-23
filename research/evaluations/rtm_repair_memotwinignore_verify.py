"""R8343. Replay allowed rule scores, live decisions and seven-state success."""

import numpy as np
import rtm_repair_memotwinignore_policy as p
from rtm_repair_memotwinignore_metrics import check

h, io, PINS = p.h, p.io, p.PINS
DEST = p.file(8343, "verify")
eq = np.testing.assert_array_equal


def replay(x, gate):
    """Enumerate compatible rule indices for each response and history."""
    q, main, partner = np.indices((2, 2, 2)).reshape(3, 8)
    axes = np.array([q, main, partner, main == partner], dtype=bool)
    rules = np.stack((~axes, axes), axis=1).reshape(8, 8)
    scores, logits = x["testScores"], x["testLogits"]
    eq(scores.shape, (128, 8, 8))
    eq(logits.shape, (128, 8, 14, 2))
    if not np.isfinite(scores).all() or not np.isfinite(logits).all():
        raise ValueError("Nonfinite raw predictions")
    prediction = logits[..., 1] > logits[..., 0]
    shape = (128, 2, 2, 8)
    gap = np.empty(shape, dtype=np.float64)
    rule = np.empty(shape, dtype=np.int64)
    actions = np.empty((*shape, 4), dtype=bool)
    row = np.arange(8)
    for i in range(128):
        for bit in (0, 1):
            candidates = np.flatnonzero(rules[:, gate["treechoice"][i]] == bit)
            free = candidates[scores[i][:, candidates].argmax(axis=1)]
            plain = prediction[i, :, 6 + bit]
            for mode, start in enumerate((0, 8)):
                valid = gate["treesupport"][i, candidates] == (mode == 0)
                allowed = candidates[valid]
                if len(allowed) != 2:
                    raise ValueError("Expected two remaining rules per history")
                locked = allowed[scores[i][:, allowed].argmax(axis=1)]
                diff = scores[i, row, free] - scores[i, row, locked]
                use = diff > 0.2
                chosen = locked.copy()
                chosen[use] = free[use]
                masked = prediction[i, :, start + bit]
                selected = masked.copy()
                selected[use] = plain[use]
                direct = rules[chosen, gate["states"][i]]
                gap[i, mode, bit] = diff
                rule[i, mode, bit] = chosen
                actions[i, mode, bit] = np.column_stack(
                    (selected, masked, plain, direct)
                )
    return {"gap": gap, "release": gap > 0.2, "rule": rule, "actions": actions}


def verify(x, gate, a, z, score):
    """Verify both predicted replies, then grade only the observed one."""
    rebuilt = replay(x, gate)
    for key, ref in rebuilt.items():
        eq(a[key].shape, ref.shape)
        eq(a[key].dtype.kind, ref.dtype.kind)
        if key == "gap":
            np.testing.assert_allclose(a[key], ref, rtol=0, atol=1e-12)
        else:
            eq(a[key], ref)
    success = np.empty((128, 2, 4), dtype=bool)
    released = np.zeros(2, dtype=np.int64)
    for i, bit in enumerate(z["reply"]):
        keep = gate["states"][i] != gate["treechoice"][i]
        eq(keep.sum(), 7)
        eq(keep, z["keep"][i])
        eq(z["target"][i, ~keep], bit)
        for mode in (0, 1):
            actions = rebuilt["actions"][i, mode, bit, keep]
            errors = np.count_nonzero(actions != z["target"][i, keep, None], axis=0)
            success[i, mode] = errors == 0
            released[mode] += np.count_nonzero(rebuilt["release"][i, mode, bit, keep])
    eq(success, score["success"])
    eq(released, score["released"])
    return {
        "success": success,
        "released": released,
        **check(success, z["group"], score),
    }


def report():
    gate = io.load(h.DEST, PINS[8335])
    z = io.load(h.p.file(8336, "score"), PINS[8336])
    a = io.load(p.DEST, PINS[8341])
    score = io.load(p.file(8342, "score"), PINS[8342])
    rows = []
    for j in range(2):
        x = io.load(h.p.file(8333 + j, h.p.MODELS[j]), PINS[8333 + j])
        policy = {k: v[j] for k, v in a.items()}
        actual = {k: v[j] for k, v in score.items()}
        rows.append(verify(x, gate, policy, z, actual))
    return {
        "run": 8343,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8333, 8334, 8335, 8336, 8341, 8342)],
        "layout": "Reconstruct both reply branches from raw logits and rule scores. Exclude the queried state in both scenarios and replay family contrasts.",
    }, h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
