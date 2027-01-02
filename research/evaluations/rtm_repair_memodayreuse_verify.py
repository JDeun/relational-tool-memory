"""R8559. Audit response changes, costs, and paired uncertainty independently."""

import numpy as np
import rtm_repair_memodayreuse_data as data
from rtm_repair_memodayreuse_audit import audit
from rtm_repair_memodayreuse_recount import recount


def resample(raw, truth, permutation):
    # Explicit per-family/order tallies, using 8 cases and 4 crossings.
    grid = raw["grid"][:, [2, 0], 0]
    predictions = np.concatenate(
        (grid, np.broadcast_to(raw["off"][:, None, None], (256, 1, 32))), axis=1
    )
    hit = (predictions == truth[:, None, :])[permutation.argsort()]
    pairs = np.arange(256).reshape(-1, 4)
    first = pairs[:, :2].reshape(-1)
    both = hit[first] & hit[first + 2]
    means = np.stack(
        (hit.reshape(32, 8, 3, 32).mean(1), both.reshape(32, 4, 3, 32).mean(1))
    )
    difference = means[:, :, 0:1] - means[:, :, 1:]
    rng = np.random.default_rng(855804)
    draws = rng.integers(32, size=(4096, 2, 32))
    # Within each replicate gather all rows from sampled families, then orders.
    samples = []
    for block in np.split(draws, 64):
        slice_ = difference[:, block[:, 0], :, :].mean(axis=2)
        selected = np.take_along_axis(slice_, block[None, :, None, 1, :], axis=-1)
        samples.append(selected.mean(axis=-1))
    return np.percentile(
        np.concatenate(samples, axis=1), [2.5, 97.5], axis=1
    ).transpose(1, 2, 0)


def behavior(tables):
    """Supplementary, exhaustive 56 unequal pairs per policy, independent of prevalence."""
    row, col = np.where(~np.eye(8, dtype=bool))
    chosen = tables[:, row, col]
    personal = (chosen == row).sum(axis=1)
    supplier = (chosen == col).sum(axis=1)
    return np.stack((personal, supplier, 56 - personal - supplier), axis=1)


def report():
    public, extra = data.read(8553), data.read(8554)
    score = data.read(8558)
    ordering = np.random.default_rng(855301).permutation(256)
    records = []
    for j, n in enumerate((8555, 8556)):
        raw = data.read(n)
        metrics = audit(raw, public, extra)
        truth = metrics.pop("target")
        np.testing.assert_array_equal(truth, score["target"])
        metrics.update(recount(raw, ordering // 8))
        metrics["accuracyInterval"] = resample(raw, truth, ordering)
        for key, value in metrics.items():
            np.testing.assert_allclose(
                score[key][j], value, rtol=1e-12, atol=1e-10, err_msg=key
            )
        metrics["selectionCounts"] = behavior(raw["tables"])
        records.append(metrics)
    return {
        "run": 8559,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8553, 8554, 8555, 8556, 8558)],
        "models": data.MODELS,
        "layout": "Independent receipt and response replay, timing sums, and bootstrap. Supplementary per-policy counts over all 56 unequal day pairs for selecting personal, supplier or neither. No secondary acceptance gate.",
    }, {k: np.stack([x[k] for x in records]) for k in records[0]}


if __name__ == "__main__":
    data.io.save(data.file(8559, "verify"), *report())
