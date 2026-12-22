"""R8199. Independent receiver, no-report controls and crossed score reconstruction."""

import numpy as np
import rtm_repair_memoauditroute_policy as p
from rtm_repair_memoauditroute_check import check
from rtm_repair_memoauditroute_replay import replay
from rtm_repair_memodispute_replay import replay as reconstruct
from rtm_repair_memofollow_verify import direct_scores, signed

io, PINS = p.io, p.PINS
DEST = p.file(8199, "verify")


def original(d, emb):
    r = reconstruct(emb, d["bits"], d["train"])
    b = signed(d["bits"])[128:]
    margins = direct_scores(d, emb, np.zeros((256, 4)))[:, :, 1:]
    rows = []
    for i in range(128):
        rule = np.stack([v * sgn for v in b[i].T for sgn in (1, -1)])
        pred = [b[i] @ r["coeff"][i, 0], b[i] @ r["nearest"][i]]
        for col in margins[i].T:
            strength = rule @ col / 8
            w = np.exp(8 * strength)
            pred.extend(
                (
                    rule[np.flatnonzero(strength >= strength.max() - 1e-12)[0]],
                    np.average(rule, axis=0, weights=w),
                )
            )
        rows.append(np.stack(pred, axis=1) > 1e-12)
    return np.stack(rows)


def rebuild(s, h, z, score):
    rng = np.random.default_rng(819701 + s)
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
    np.testing.assert_allclose(estimates, h["expected"][s], atol=1e-12, rtol=0)
    for k, v in {"audit": audit, "order": ix, "gate": decision}.items():
        np.testing.assert_equal(h[k][s], v)
    report = np.abs(z["reply"][:, ix] - bad)
    # Pre-count the seven held-out rows in every branch. Select only a total after routing.
    outcomes = h["actions"] == z["target"][None, :, None, :, None]
    counts = (outcomes & z["keep"][:, :, None, :, None]).sum(axis=3)
    hits = np.empty((2, 8192, 5, 26), int)
    for j in range(2):
        for k in range(5):
            selection = np.repeat(decision[:, :, k], 8)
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
    return check(hits, z["group"][ix], 819704 + s, {k: v[s] for k, v in score.items()})


def report():
    h = io.load(p.DEST, PINS[8197])
    score = io.load(p.file(8198, "score"), PINS[8198])
    z = io.load(p.p.file(8195, "score"), PINS[8195])
    d = io.load(p.p.DEST, PINS[8191])
    fixed = io.load(p.p.file(8194, "policy"), PINS[8194])["actions"]
    table = h["actions"]
    eq = np.testing.assert_equal
    for i, name in enumerate(p.p.MODELS):
        emb = io.load(p.p.file(8192 + i, name), PINS[8192 + i])["emb"]
        eq(original(d, emb), table[i, :, 0, :, 2:])
    eq(table[:, :, 0, :, 0], fixed[:, :, 0, :, 6])
    eq(table[:, :, 0, :, 1], fixed[:, :, 0, :, 8])
    eq(table[:, :, 1:, ..., 0], fixed[..., 0])
    eq(table[:, :, 1:, ..., 1:], fixed[..., 8:])
    results = [rebuild(s, h, z, score) for s in (0, 1)]
    return {
        "run": 8199,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8191, 8192, 8193, 8194, 8195, 8197, 8198)],
        "layout": "Rebuilt all receiver branches, causal gate sequence, transition errors, held-out totals and crossed intervals.",
    }, {k: np.stack([v[k] for v in results]) for k in results[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
