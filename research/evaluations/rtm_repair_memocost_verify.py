"""R7484. Compare batch-two decisions and measured accesses against the frozen panel."""

import numpy as np
import rtm_repair_memocost_data as src

io, PINS = src.io, src.PINS
DEST = src.file(7484, "verify")


def verify(z, model, r):
    i, l, m, k, s, w = src.design().T
    logits = r["logits"].astype(float)
    if (
        logits.shape != (32, 5, 2, 2)
        or r["scores"].shape != (32, 6, 7)
        or r["seconds"].shape != (32, 6)
        or r["readSeconds"].shape != (32, 5, 7)
        or r["tokens"].shape != (32, 5, 2)
        or not all(np.isfinite(x).all() for x in r.values())
    ):
        raise ValueError("Invalid timing trace")
    gap = (logits[..., 0, 0] - logits[..., 0, 1]) - (
        logits[..., 1, 0] - logits[..., 1, 1]
    )
    question = gap[:, 1] < -1e-12
    function = gap[:, 2] < -1e-12
    active = question == function
    old_name = z["requested"][model, i, l, k] < -1e-12
    old_function = z["function"][model, i, l, m] < -1e-12
    old_gate = z["gates"][model, i, l, m, k, 0]
    if not np.array_equal(old_gate, old_name == old_function):
        raise ValueError("Stale gate")
    flags = np.stack(
        [question != old_name, function != old_function, active != old_gate], axis=-1
    )
    reads = np.broadcast_to(active[:, None, None], (32, 6, 7)).astype(int).copy()
    reads[:, :, 1] = 0
    reads[:, :, 2] = 1
    if not np.array_equal(r["reads"], reads):
        raise ValueError("Unexpected memory access")
    votes = np.where(abs(r["scores"]) <= 1e-12, 0, np.sign(r["scores"])).astype(int)
    if not np.array_equal(votes, r["votes"]) or not np.all(votes == votes[:, :1]):
        raise ValueError("Reader instability")
    neutral = np.where(abs(gap[:, 0]) <= 1e-12, 0, np.sign(gap[:, 0]))
    if (
        not (votes[:, 0, 1] == neutral).all()
        or not (votes[~active, 0, 0] == neutral[~active]).all()
    ):
        raise ValueError("Blocked memory moved the decision")
    expected = z["votes"][model, i, l, m, k, s, w, :7]
    mismatch = votes[:, 0] != expected
    if r["seconds"].min() <= 0 or r["readSeconds"].min() <= 0 or r["tokens"].min() <= 0:
        raise ValueError("Nonpositive cost")
    prefix = r["seconds"][:, [0, 1, 2, 5]].sum(1)
    med = np.median(r["readSeconds"], axis=1)
    tokens = r["tokens"].sum(-1)
    # Report totals with a common prefix and with gate-free off/always.
    combined = med + prefix[:, None]
    minimal = combined.copy()
    minimal[:, 1:3] = med[:, 1:3] + r["seconds"][:, :1]
    return {
        "sourceChange": flags.sum(0),
        "active": active,
        "votedChange": mismatch.sum(0),
        "mismatch": mismatch,
        "reads": reads[:, 0].sum(0),
        "baseMeanMs": 1000 * r["seconds"].mean(0),
        "tokenGroups": tokens.sum(0),
        "readMeanMs": 1000 * med.mean(0),
        "totalMeanMs": 1000 * combined.mean(0),
        "minimalMeanMs": 1000 * minimal.mean(0),
        "totalTokens": np.array(
            [
                tokens[:, :3].sum(),
                tokens[:, 0].sum(),
                tokens[:, [0, 3]].sum(),
                tokens[:, [0, 3, 4]].sum(),
            ]
        ),
        "allEqual": np.asarray(not flags.any() and not mismatch.any()),
    }


def report():
    z = io.load(src.prior.file(7478, "policy"), PINS[7478])
    out = []
    for j, m in enumerate(src.MODELS):
        out.append(verify(z, j, io.load(src.file(7482 + j, m), PINS[7482 + j])))
    return {
        "run": 7484,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7478, 7482, 7483)],
        "layout": "Per-request component means in milliseconds. Common input and assignment plus median of five readouts. Token totals for common, gate-free, two role displays and four role displays. Batch-two choice differences versus R7478.",
    }, {k: np.stack([x[k] for x in out]) for k in out[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
