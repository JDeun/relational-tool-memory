"""R8243. Use the R8234 diagnostic once. Contrast internal answers and direct rule reads."""

import numpy as np
import rtm_repair_memoplaceone_data as p
from rtm_repair_memodispute_score import outcomes
from rtm_repair_memomentor_metrics import interference, metrics
from rtm_repair_memomentor_routing import routing

io, PINS = p.io, p.PINS
LOCK = "57cde65b7b4c4c50f0bd26abb25817d83c20d403f7bc0c470a559513a063727c"
COMMIT = "e1038d36f7c229cdc4f389cf13324f5a2d58b078"
DEST = p.file(8243, "score")


def shared_gap(a, candidate, target, keep, group):
    # Seven out of seven, grouped by wording not by state.
    def hit(x):
        return ((x == target[None]) | ~keep).all(-1).astype(np.int64)

    diff = hit(a[..., 0]) - hit(candidate)
    totals = diff[:, group.argsort()].reshape(2, 16, 8).sum(2)
    draw = np.random.default_rng(823904).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    interval = np.quantile(totals[:, draw].sum((2, 3)) / 128, [0.025, 0.975], axis=1).T
    return {
        "directLead": diff.mean(1),
        "directCI": interval,
        "beyondRead": (diff.sum(1) >= 2) & (interval[:, 0] > 0),
    }


def compare(h, reply, target, keep, group):
    a = outcomes(h["actions"], reply)
    decision = metrics(a, target, keep, group, h["restored"], h["general"], seed=823904)
    routes = routing(
        h["scores"][..., :3, :], reply, target, keep, a, group, h["states"], seed=823904
    )
    direct = h["direct"][np.arange(2)[:, None], np.arange(128), reply] > 0
    summary = {"route_" + k: v for k, v in routes.items()}
    # The shared 'improved' flag compares history and confirmation ablations.
    # R8239 registers the placement change as a distinct paired comparison.
    summary["placementImproved"] = (decision["delta"][:, 3] >= 8 / 128) & (
        decision["interval"][:, 3, 0] > 0
    )
    summary["evidence"] = decision["improved"] & decision["repair"]
    summary["directCounts"] = (
        ((direct == target[None, :, :, None]) | ~keep[..., None]).all(2)
    ).sum(1)
    summary.update(shared_gap(a, direct[..., 0], target, keep, group))
    summary["qualified"] = decision["internal"] & summary["beyondRead"]
    active = interference(h["top"], h["kl"])
    return dict(**decision, **active, **summary)


def report():
    if PINS.get(8242) != LOCK:
        raise ValueError("Missing frozen placement predictions")
    h = io.load(p.file(8242, "policy"), LOCK)
    original = io.load(p.previous.file(8233, "policy"), PINS[8233])
    z = io.load(p.previous.file(8234, "score"), PINS[8234])
    for k in ("choice", "states"):
        np.testing.assert_array_equal(original[k], h[k])
    return {
        "run": 8243,
        "registration": p.REG,
        "sources": [PINS[8233], PINS[8234], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "One-token versus prior four-token edits. Direct read of the highest-scoring rule is a separate control.",
    }, compare(h, z["reply"], z["target"], z["keep"], z["group"])


if __name__ == "__main__":
    io.save(DEST, *report())
