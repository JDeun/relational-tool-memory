"""Descriptive slices for the two preregistered single-check experiments."""

import json

import numpy as np
import rtm_repair_memoauditroute_policy as a


def compare(actions, reply, target, keep):
    """Split by whether the nearest control actually disagreed with the check."""
    nearest = actions[:, :, 0, :, 7]
    before = ((nearest == target) | ~keep).all(-1)
    rows = np.arange(2)[:, None], np.arange(128)
    chosen = actions[*rows, reply]
    after = ((chosen[..., 0] == target) | ~keep).all(-1)
    conflict = nearest[~keep].reshape(2, 128) != reply
    if (before & conflict).any():
        raise ValueError("Different registered rules cannot differ in just one state")

    # Counts are sentences, not separate rows.
    def tab(group):
        return np.stack(
            [
                group.sum(1),
                (group & ~before).sum(1),
                (group & after & ~before).sum(1),
                (group & ~after & before).sum(1),
            ],
            1,
        )

    return np.stack([tab(conflict), tab(~conflict)], axis=1)


def phases(state, hits, gate):
    def totals(case):
        return np.column_stack(
            (np.full(2, 7 * case.sum()), hits[..., 0][:, case].sum(1))
        )

    changed = np.zeros((32, 32), bool)
    changed[:, 1:] = state[:, 1:] != state[:, :-1]
    stable = np.zeros_like(changed)
    stable[:, 1:] = ~changed[:, 1:]
    split = np.stack(
        [totals(np.repeat(blocks, 8)) for blocks in (changed, stable)], axis=1
    )
    by_state = np.stack([totals(np.repeat(state == k, 8)) for k in range(3)], axis=1)
    usage = np.stack(
        [np.bincount(gate[..., 0][state == k], minlength=3) for k in range(3)]
    )
    return split, by_state, usage


def report():
    read = a.io.load
    p = a.p
    b = read(p.file(8194, "policy"), a.PINS[8194])
    z = read(p.file(8195, "score"), a.PINS[8195])
    h = read(a.DEST, a.PINS[8197])
    s = read(a.file(8198, "score"), a.PINS[8198])
    split = compare(b["actions"], z["reply"], z["target"], z["keep"])
    np.testing.assert_equal(split.sum(1)[:, 2], z["rescued"])
    np.testing.assert_equal(split.sum(1)[:, 3], z["lost"])
    out = [phases(s["state"][i], s["hits"][i], h["gate"][i]) for i in range(2)]
    drift, quality, usage = map(np.stack, zip(*out, strict=True))
    np.testing.assert_equal(quality.sum(2)[:, :, 1:], s["counts"][:, :, :, 0])
    return {"conflict": split, "change": drift, "quality": quality, "usage": usage}


if __name__ == "__main__":
    print(json.dumps({k: v.tolist() for k, v in report().items()}))
