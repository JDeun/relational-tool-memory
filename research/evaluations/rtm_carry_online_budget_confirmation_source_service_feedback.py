"""R5737. Audit prior-only weighting separately from forecast generation."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_mask as mask
import rtm_carry_online_budget_confirmation_source_service_online as online

score = mask.score
LOCK = "742675689eb3f8cd5e7333cf841a8bdb6c842cfadad279aeb550c7af3309065b"
DEST = score.path(5737, "online")
KEYS = ("run", "registration", "original", "masked", "seeds", "arms")


def audit(v, masked, raw):
    # Recompute causal selection with a different implementation, row by row.
    before = v["probs"][..., 2]
    no_time = masked[..., 2]
    target = (v["y"] == 2)[:, None, None, None]
    delta = (no_time - target) ** 2 - (before - target) ** 2
    end = v["start"] + v["duration"]

    adaptive = online.POLICIES.index("adaptive")
    chosen = np.full((len(v["ids"]), 16), -1, dtype=np.int64)
    for i, t in enumerate(v["start"]):
        prior = sorted(
            np.flatnonzero(end < t), key=lambda j: (int(end[j]), int(v["ids"][j]))
        )[-16:]
        indices = raw["history"][i]
        np.testing.assert_array_equal(indices[indices >= 0], prior[::-1])
        chosen[i, : len(prior)] = v["ids"][prior]
        expected = np.full_like(delta[0], 0.5)
        if len(prior) >= 4:
            expected = np.clip(0.5 + 10 * delta[prior].mean(0), 0, 1)
        np.testing.assert_allclose(
            raw["weights"][i, ..., adaptive], expected, rtol=0, atol=1e-12
        )
    return chosen


def report():
    score.source.prev.verify(mask.DEST, LOCK)
    data = mask.base()
    with np.load(mask.DEST.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(f["ids"], data["ids"])
        np.testing.assert_array_equal(f["x"], mask.project(data["x"]))
        blank = f["probs"]
    doc, raw = online.summarize(data, blank)
    raw["auditPriorIDs"] = audit(data, blank, raw)
    doc.update(
        run=5737,
        original=mask.LOCK,
        masked=LOCK,
        registration=mask.REG,
        arms=score.ARMS,
        seeds=score.live.SEEDS,
        auditPriorIDs="Available run IDs in completion order, -1 pads on the right",
        compute="Two stored predictions per row, status chosen once from the mixture",
    )
    doc["sourcePredictions"] = json.loads(mask.DEST.read_text())["predictions"]
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
