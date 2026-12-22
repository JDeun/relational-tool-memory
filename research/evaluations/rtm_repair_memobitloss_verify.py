"""R8214. Recompute likelihoods and evaluate all observed branches separately."""

import numpy as np
import rtm_repair_memoagreecheck_data as data
import rtm_repair_memobitloss_policy as p
import rtm_repair_memogapcheck_policy as history
from rtm_repair_memoauditroute_replay import replay as filter_audit
from rtm_repair_memobitloss_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8214, "verify")


def contrast(a):
    rows = a[..., 0, :] / 57344
    whole = a[..., 1, :] / 8192
    return np.stack(
        (
            rows[..., 2] - rows[..., 1],
            whole[..., 1] - whole[..., 2],
            rows[..., 0] - rows[..., 1:].max(-1),
            whole[..., 0] - whole[..., 1:].max(-1),
        ),
        axis=-1,
    )


def verify(d, models, choices, y, h, z, record, score, s):
    eq = np.testing.assert_array_equal
    order = h["order"][s]
    audit, _ = filter_audit(h["audit"][s])
    r = np.repeat(audit, 8)
    np.testing.assert_allclose(r, y["prob"][s], rtol=0, atol=1e-12)
    totals = []
    for j, x in enumerate(models):
        direct = replay(
            x["emb"], d["bits"], d["train"], choices[j], float(h["beta"][j]), order, r
        )
        eq(direct, y["decisions"][s, j])
        mask = z["keep"][j, order]
        report = record["reported"][s, j]
        actual = np.where(report[:, None, None], direct[:, 1], direct[:, 0])
        count = ((actual == z["target"][order, :, None]) & mask[..., None]).sum(1)
        hits = np.column_stack((record["hits"][s, j, :, 0, 0], count))
        counts = np.stack([hits, hits == 7], axis=1)
        totals.append(counts)
    both = np.stack(totals)
    groups = z["group"][order]
    grid = np.zeros((32, 16, 2, 2, 3), np.int64)
    np.add.at(grid, (np.arange(8192) // 256, groups), both.transpose(1, 0, 2, 3))
    rng = np.random.default_rng(821204 + s)
    streams = rng.integers(32, size=(4096, 32))
    families = rng.integers(8, size=(4096, 2, 8))
    families[:, 1] += 8
    draw = np.stack(
        [grid[u].sum(0)[v].sum((0, 1)) for u, v in zip(streams, families, strict=True)]
    )
    interval = np.percentile(contrast(draw), [2.5, 97.5], axis=0).transpose(1, 2, 0)
    total = both.sum(1)
    delta = contrast(total)
    internal = np.all((delta[:, 2:] >= 0.01) & (interval[:, 2:, 0] > 0), axis=1)
    out = {
        "rows": total[:, 0],
        "full": total[:, 1],
        "delta": delta,
        "interval": interval,
        "internal": internal,
    }
    for k, v in out.items():
        if v.dtype.kind == "f":
            np.testing.assert_allclose(v, score[k], rtol=0, atol=1e-12)
        else:
            eq(v, score[k])
    return out


def agreement(h, decisions, keep, s):
    """Compare actual binary decisions for both possible reports without any labels."""
    order = h["order"][s]
    gate = h["gate"][s, ..., 0]
    check = keep[:, order]
    if not (check.sum(-1) == 7).all():
        raise ValueError("Need seven non-query states")
    diffs = np.empty((2, 2, 3), np.int64)
    for bit in range(2):
        pick = np.where(gate == 0, 0, 1 + (bit ^ (gate == 2)))
        rows = h["actions"][np.arange(2)[:, None], order, pick]
        slot, near = rows[..., 0], rows[..., 3]
        direct = decisions[:, :, bit, :, 0]
        for i, mask in enumerate((slot != near, near != direct, slot != direct)):
            diffs[:, bit, i] = (check & mask).sum((1, 2))
    return diffs


def report():
    d = io.load(data.DEST, PINS[8203])
    models = [
        io.load(data.file(8204 + i, name), PINS[8204 + i])
        for i, name in enumerate(data.MODELS)
    ]
    choices = io.load(data.file(8206, "policy"), PINS[8206])["choice"]
    y = io.load(p.DEST, PINS[8212])
    h = io.load(history.DEST, PINS[8209])
    z = io.load(data.file(8207, "score"), PINS[8207])
    record = io.load(history.file(8210, "score"), PINS[8210])
    scores = io.load(p.file(8213, "score"), PINS[8213])
    results = [
        verify(
            d, models, choices, y, h, z, record, {k: v[s] for k, v in scores.items()}, s
        )
        for s in (0, 1)
    ]
    differences = np.stack(
        [agreement(h, y["decisions"][s], z["keep"], s) for s in (0, 1)]
    )
    return {
        "run": 8214,
        "registration": p.REG,
        "sources": [
            PINS[i] for i in (8203, 8204, 8205, 8206, 8207, 8209, 8210, 8212, 8213)
        ],
        "layout": "Independent posterior estimates, whole decisions, binary predictions and joint resampling of streams and wording. Disagreements: environment, model, report, then slot vs nearest, nearest vs MAP, slot vs MAP.",
    }, dict(
        disagreements=differences,
        **{k: np.stack([v[k] for v in results]) for k in results[0]},
    )


if __name__ == "__main__":
    io.save(DEST, *report())
