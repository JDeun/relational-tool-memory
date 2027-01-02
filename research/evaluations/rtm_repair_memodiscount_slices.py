"""Secondary diagnostics only. No thresholds are chosen on these slices."""

import json

import numpy as np
import rtm_repair_memoauditwhich_policy as audit
import rtm_repair_memodiscount_data as p
import rtm_repair_memostaleone_policy as stale


def split_at_gap(logits, adaptive, zero, target, keep):
    # Remove the queried state before computing any saved or lost successes.
    top = np.sort(logits, axis=-1)[..., -2:]
    gap = top[..., 1] - top[..., 0]
    np.testing.assert_array_equal(gap, np.broadcast_to(gap[..., :1], gap.shape))
    enabled = gap[..., 0] < 1
    np.testing.assert_array_equal(adaptive[~enabled], zero[~enabled])
    win = ((adaptive == target[None]) | ~keep).all(2)
    baseline = ((zero == target[None]) | ~keep).all(2)
    return np.stack(
        [
            enabled.sum(1),
            (enabled & win & ~baseline).sum(1),
            (enabled & ~win & baseline).sum(1),
        ],
        axis=1,
    )


def report():
    h = p.io.load(p.file(8257, "policy"), p.PINS[8257])
    z = p.io.load(p.file(8258, "score"), p.PINS[8258])
    s = p.io.load(stale.DEST, p.PINS[8260])
    w = p.io.load(audit.DEST, p.PINS[8266])
    ix = np.arange(2)[:, None], np.arange(128), z["reply"]
    a = h["actions"][ix]
    b = s["actions"][ix]
    scores = h["scores"][ix]
    inputs = z["target"], z["keep"]
    normal = split_at_gap(scores[..., 4, :], a[..., 0], a[..., 4], *inputs)
    changed = split_at_gap(scores[..., 10, :], b[..., 0], b[..., 3], *inputs)
    # Subgroups were marked by a cross-language review before grading.
    loose = (
        ((z["group"] == 0) & (z["kind"] == 3))
        | ((z["group"] == 5) & (z["kind"] >= 4))
        | ((z["group"] == 11) & np.isin(z["kind"], [2, 4]))
    )
    if loose.sum() != 7:
        raise ValueError("Expected seven cautions")
    arms = np.concatenate((a[..., [0, 1, 4, 10]], b[..., [0, 1, 3, 7]]), -1)
    ok = ((arms == z["target"][None, :, :, None]) | ~z["keep"][..., None]).all(2)
    counts = np.stack(
        [ok[:, rows].sum(1) for rows in (z["group"] < 8, z["group"] >= 8, ~loose)]
    )
    old = np.stack(
        [((w["past"][0, ..., 0] == z["target"][None]) | ~z["keep"]).all(2)] * 2
    )
    current = np.transpose(ok[..., [0, 4]], (2, 0, 1))
    gain = old.astype(int) - current
    pivot = np.stack(
        [
            ((gain == sign) & (w["audit"][None] == take)).sum(2)
            for take in (True, False)
            for sign in (1, -1)
        ],
        axis=-1,
    )
    return {
        "gateColumns": "Sentences with active text term, gains, losses versus noQuery.",
        "gateClean": normal.tolist(),
        "gateStale": changed.tolist(),
        "slices": "English, Korean and excluding 7 cautions. Adaptive/prior/zero/nearest, then stale adaptive/skip/zero/nearest.",
        "counts": counts.tolist(),
        "routing": "Clean/stale, model, then past helps/hurts on routed-to-past and on routed-to-current.",
        "pivot": pivot.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(report()))
