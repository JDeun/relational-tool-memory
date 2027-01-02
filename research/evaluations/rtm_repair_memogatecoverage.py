"""Post hoc decomposition of R7979 and R7985. No fitting or hypothesis test.

Each signed key is testKey at the first candidate display, flattened in old,
recent and joint channel order. Each channel has 10 episodic differences and
9 expression-match contrasts. Both chronological orders are counted. The
opposite display negates the key and contributes to the paired reader vote.

Seen means exact numeric membership among all 512 R7945 panel keys, before
conditioning on changed votes. It does not imply overlap of tools, prompts,
the 13 gate regressors, or the original adapter fitting examples.
"""

import numpy as np
import rtm_repair_memogatehold_data as hold
import rtm_repair_memogatelearn_score as dev


def keys(d):
    x = d["testKey"]
    if x.shape != (64, 2, 2, 2, 2, 3, 19) or not np.isfinite(x).all():
        raise ValueError("Expected finite paired keys")
    first = x[..., 0, :, :]
    np.testing.assert_array_equal(first, -x[..., 1, :, :])
    return first.reshape(512, 57)


def partitions(rows, support):
    zero = (rows == 0).all(-1)
    seen = np.array([tuple(row) in support for row in rows])
    return {
        "all": np.ones(len(rows), bool),
        "zero": zero,
        "nonzero": ~zero,
        "seen": seen,
        "unseen": ~seen,
        "nonzero_seen": ~zero & seen,
        "nonzero_unseen": ~zero & ~seen,
    }


def contributions(x, actions, y):
    """Return unconditional mass and score differences per resulting key row."""
    votes, audit = dev._decisions(x, actions)
    # Audit likelihood and observed versions share a latent rate pair.
    # Average uniformly over rates, tools and temporal order. After a check,
    # use the resulting key and reapply the gate on the corrected record.
    joint = np.einsum("ar,rtchb->atchb", audit, dev._observations())
    joint /= audit.shape[1] * 64 * 2
    mass = np.broadcast_to(joint.sum((0, 1))[:, None, None], (2, 64, 2, 2, 2)).reshape(
        2, 512
    )
    signed = (joint[:, 0] - joint[:, 1]) / 2
    scores = np.einsum(
        "achb,matohbv->mctohbv", signed, votes[..., :2], optimize=True
    ).reshape(2, 2, 512, 2)
    scores += mass[None, ..., None] / 2
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(scores.sum(2), y["summary"][..., :2], atol=1e-12, rtol=0)
    delta = scores[..., 0] - scores[..., 1]
    expected = np.column_stack((y["vsFull"], y["guard"]))
    np.testing.assert_allclose(delta.sum(2), expected, atol=1e-12, rtol=0)
    return mass, delta


def report():
    def load(module, run, label):
        return hold.io.load(module.file(run, label), hold.PINS[run])

    train = keys(load(dev.src.baseline, 7945, "data"))
    support = set(map(tuple, train))
    counts, effects = {}, {}
    for panel, rows in (
        (7945, train),
        (7966, keys(load(dev.src, 7966, "data"))),
        (7981, keys(load(hold, 7981, "data"))),
    ):
        masks = partitions(rows, support)
        counts[panel] = {
            key: (int(mask.sum()), len(set(map(tuple, rows[mask]))))
            for key, mask in masks.items()
        }
        if panel == 7945:
            continue
        if panel == 7966:
            x = load(dev.src, 7969, "policy")
            actions = load(dev.p, 7978, "policy")["actions"]
            run, source = 7979, dev.p
        else:
            x = load(hold, 7984, "policy")
            actions = x["actions"]
            run, source = 7985, hold
        mass, delta = contributions(x, actions, load(source, run, "score"))
        effects[run] = {
            key: np.column_stack((mass[:, mask].sum(1), delta[..., mask].sum(2).T))
            for key, mask in masks.items()
        }
    return counts, effects


if __name__ == "__main__":
    counts, effects = report()
    print("Post hoc. Exact signed old/recent/joint 3 x 19 keys. Seen in R7945.")
    print("Panel subset rows unique")
    for panel, table in counts.items():
        for key, pair in table.items():
            print(panel, key, *pair)
    print("Score checks subset mass_pct Qwen_delta_pp Gemma_delta_pp")
    for run, table in effects.items():
        for check in (0, 1):
            for key, values in table.items():
                print(run, check, key, *(f"{v:.6f}" for v in 100 * values[check]))
