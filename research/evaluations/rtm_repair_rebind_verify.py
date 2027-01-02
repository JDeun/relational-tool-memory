"""R6712. Verify the sealed paths by an independent posterior and payoff calculation."""

import numpy as np
import rtm_repair_rebind_audit as audit
import rtm_repair_rebind_score as score

src = score.src
io = src.io
PINS = src.PINS
DEST = src.file(6712, "verify")


def report():
    w = io.load(src.DEST, PINS[6709])
    u = io.load(score.pred.DEST, PINS[6710])
    z = io.load(score.DEST, PINS[6711])
    channel = src.old.load(6412, "reweight-channel")["part"].sum(-1)
    result = audit.check(w, channel, u)
    cases = src.old.load(6441, "source-mass")["cases"]
    point = src.old.load(6402, "focus-score")["point"]
    family = src.old.load(6587, "replica-data")["family"][w["ticket"]]
    topic = src.old.load(6596, "replica-score")["topic"][w["ticket"]]
    q = src.old.load(6591, "replica-trust")["q"][:, w["ticket"]]
    # The second population can disagree with the nominal channel on direction.
    # Rebuild the two best-action values from the payoff table, without a sign assumption.
    potential = np.zeros((2, 3, 2, 32, 720, 2))
    err = np.empty((3, 5, 2, 32))
    for s, g in np.ndindex(5, 2):
        freq = cases[g, w["clean"][s, g]]
        pr = freq / freq.sum(-1, keepdims=True)
        val = np.zeros((32, 720, 2))
        for i, j in np.ndindex(2, 2):
            mass = pr[..., 0, i] * pr[..., 1, j]
            high = np.where(topic[g] == 0, i, 1 - j)
            val += mass[..., None] * point[family[g], :, high]
            if s in (1, 4):
                weight = q[:, g, ..., None]
                blend = (
                    weight * point[family[g], :, i]
                    + (1 - weight) * point[family[g], :, 1 - j]
                )
                potential[int(s == 4), 1:, g] += mass[..., None] * blend
        if s in (1, 4):
            potential[int(s == 4), 0, g] = val
        choice = u["action"][:, :, s, g]
        p = np.where(
            choice == 1, val[..., 0], np.where(choice == -1, val[..., 1], val.mean(-1))
        )
        for path in range(32):
            lo, hi = w["onset"][g, path], w["end"][g, path]
            for h, (k, sl) in enumerate(
                zip(
                    ("full", "middle", "after"),
                    (slice(None), slice(lo, hi), slice(hi, hi + 48)),
                    strict=True,
                )
            ):
                err[h, s, g, path] = np.max(
                    abs(p[:, :, path, sl].mean(-1) - z[k][:, :, s, g, path])
                )
    np.testing.assert_allclose(err, 0, rtol=0, atol=1e-12)
    value = potential.max(-1).mean(0) - potential.mean(0).max(-1)
    observed = np.stack(
        [
            value[:, g, p, start : w["end"][g, p]].mean(-1)
            for (g, p), start in np.ndenumerate(w["onset"])
        ],
        -1,
    ).reshape(3, 2, 32)
    gaperr = abs(observed - np.concatenate([z["priorityGap"][None], z["mixedGap"]]))
    np.testing.assert_allclose(gaperr, 0, rtol=0, atol=1e-12)
    dist = src.old.load(6441, "source-mass")
    conflict = dist["delta"] * channel < 0
    result.update(
        payError=err,
        gapError=gaperr,
        conflict=conflict.sum(1),
        conflictMass=(dist["mass"] * conflict).sum(1),
    )
    return {
        "run": 6712,
        "registration": src.REG,
        "freeze": PINS[6710],
        "sources": [
            PINS[k] for k in (6402, 6412, 6441, 6587, 6591, 6596, 6709, 6710, 6711)
        ],
        "layout": "Posterior maximum discrepancies over time and states. Payment counts. Maximum payoff errors over readers and rules for full, middle, post-recovery segments, by mechanism, population, path. Independent action maxima minus shared maxima for known priority and both mixed priority models. Opposite signs between reference channels and population-specific reward coefficients.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
