"""R8211. Independently check context calibration and recompute gate transitions."""

import numpy as np
import rtm_repair_memogapcheck_policy as p
from rtm_repair_memoauditroute_check import check
from rtm_repair_memoauditroute_replay import replay
from rtm_repair_memoauditroute_verify import original
from rtm_repair_memogapcheck_replay import replay as fit

io, PINS = p.io, p.PINS
DEST = p.file(8211, "verify")


def validate(d, x, group, fixed, choice, h, i):
    eq = np.testing.assert_equal
    est = fit(x["emb"], d["bits"], d["train"], group, choice)
    for key, v in est.items():
        np.testing.assert_allclose(h[key][i], v, rtol=0, atol=1e-10)
    table = h["actions"][i]
    eq(original(d, x["emb"]), table[:, 0, :, 2:])
    eq(table[:, 0, :, 0], fixed[:, 0, :, 7])
    eq(table[:, 0, :, 1], fixed[:, 0, :, 8])
    eq(table[:, 1:, ..., 0], fixed[..., 0])
    eq(table[:, 1:, ..., 1:], fixed[..., 8:])


def rebuild(s, h, z, score):
    rng = np.random.default_rng(820901 + s)
    regime = np.empty((32, 32), int)
    regime[:, 0] = rng.integers(0, 3, 32)
    for j, row in enumerate(rng.uniform(size=(32, 31))):
        for i, u in enumerate(row, 1):
            offset = 2 if u < (0.05, 0.10)[s] else int(u < (0.10, 0.20)[s])
            regime[j, i] = (regime[j, i - 1] + offset) % 3
    q = np.array((0.9, 0.5, 0.1) if s == 0 else (0.95, 0.55, 0.2))[regime]
    audit = rng.uniform(size=(32, 32)) < q
    bad = rng.uniform(size=8192) >= np.repeat(q.ravel(), 8)
    ix = np.stack([rng.permutation(np.arange(128)) for _ in range(64)]).ravel()
    estimates, decision = replay(audit)
    prob = estimates.repeat(8)
    evidence = np.log(prob) - np.log1p(-prob)
    strategy = np.repeat(decision.reshape(-1, 5), 8, axis=0)
    decision = np.empty((2, 8192, 5), int)
    for m in (0, 1):
        cutoff = h["gap"][m, ix] * h["beta"][m] + 1e-12
        pick = np.where(evidence > cutoff, 1, np.where(evidence < -cutoff, 2, 0))
        decision[m] = np.column_stack((pick, strategy[:, [0, 2, 1, 4]]))
    for k, v in {"audit": audit, "order": ix, "gate": decision}.items():
        np.testing.assert_equal(h[k][s], v)
    report = np.abs(z["reply"][:, ix] - bad)
    # Pre-count the seven held-out rows in every branch. Select only a total after routing.
    outcomes = h["actions"] == z["target"][None, :, None, :, None]
    counts = (outcomes & z["keep"][:, :, None, :, None]).sum(axis=3)
    hits = np.empty((2, 8192, 5, 26), int)
    for j in range(2):
        for k in range(5):
            selection = decision[j, :, k]
            use = np.choose(
                selection, [np.zeros(8192, int), 1 + report[j], 2 - report[j]]
            )
            hits[j, :, k] = counts[j, ix, use]
    for k, v in {
        "reported": report,
        "state": regime,
        "error": bad,
        "hits": hits,
    }.items():
        np.testing.assert_equal(score[k][s], v)
    return check(hits, z["group"][ix], 820904 + s, {k: v[s] for k, v in score.items()})


def report():
    h = io.load(p.DEST, PINS[8209])
    scores = io.load(p.file(8210, "score"), PINS[8210])
    d = io.load(p.p.DEST, PINS[8203])
    source = io.load(p.p.old.old.DEST, PINS[8167])
    prior = io.load(p.p.file(8206, "policy"), PINS[8206])
    z = io.load(p.p.file(8207, "score"), PINS[8207])
    for i, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8204 + i, name), PINS[8204 + i])
        validate(
            d, x, source["group"][:128], prior["actions"][i], prior["choice"][i], h, i
        )
    results = [rebuild(s, h, z, scores) for s in (0, 1)]
    return {
        "run": 8211,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8167, 8203, 8204, 8205, 8206, 8207, 8209, 8210)],
        "layout": "Separate fit, report channel and target-free choices, direct alternatives and clustered uncertainty.",
    }, {k: np.stack([v[k] for v in results]) for k in results[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
