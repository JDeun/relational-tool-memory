"""R7236. Refit via augmented least squares and replay each path independently."""

import numpy as np
import rtm_repair_writevalue_score as score
from rtm_repair_gainpair_verify import DIRECT, pool
from rtm_repair_latepair_check import _prefix
from rtm_repair_querybank_check import reconstruct
from rtm_repair_stopaudit_verify import compare
from rtm_repair_useagain_check import rebuild as confidence
from rtm_repair_widefusion_check import extra
from rtm_repair_writevalue_check import rebuild, refit
from rtm_repair_writevalue_counts import recount

p, src, g, dev, io, PINS = score.p, score.src, score.g, score.dev, score.io, score.PINS
DEST = p.file(7236, "verify")


def features(data, raw):
    base = _prefix(raw)
    _, u, d, _ = extra(data, base)
    _, agree, _ = reconstruct(
        base["hidden"],
        data["order"],
        data["historyIndex"][:, 3],
        base["labels"][7:11],
        u,
    )
    return d, (agree[..., 0] - agree[..., 1]) / 2


def validate(policy, index, signals, C, state, beta):
    if not np.allclose(beta, policy["beta"], atol=1e-12, rtol=0) or not np.allclose(
        C, policy["confidence"], atol=1e-12, rtol=0
    ):
        raise ValueError("Changed benefit fit or confidence")
    slot = index[:, 0] * 2 + index[:, 1]
    s = state[..., slot]
    c = C[..., slot]
    j = np.arange(128)
    for m, (d, a) in enumerate(signals):
        mode = rebuild(d[s, j], a[s, j], c, beta[m])
        fixed = (c >= 0.5 - 1e-12).astype(int) + (c >= 0.75 - 1e-12)
        expected = np.concatenate((mode, fixed[None]))
        clean = rebuild(d[0], a[0], np.ones(128), beta[m])
        if not np.array_equal(policy["mode"][:, m], expected) or not np.array_equal(
            policy["clean"][:, m], clean
        ):
            raise ValueError("Changed ticket decision")


def check(index, bank, grid, state, mass, policy, passed):
    static, routed, share = recount(index, bank, grid, state, policy["mode"], mass)
    a, b = pool(static), pool(routed)
    y = b[:, 0, :, 0]
    gaps = np.stack(
        [
            y - a[..., 46],
            y - a[..., 45],
            y - a[..., 47],
            *(y - b[:, i, :, 0] for i in (3, 1, 2)),
            y - a[..., 13],
            y - np.max(a[..., DIRECT], axis=2),
            y - np.max(b[:, 0, :, 1:], axis=2),
        ],
        2,
    )
    votes = bank[:, 0]
    action = policy["clean"][0]
    selected = np.where(
        action == 0, votes[:, 13], np.where(action == 1, votes[:, 45], votes[:, 46])
    )
    loss = ((votes[:, 46] - selected) * (1 - 2 * index[:, 2])).sum(-1) / 256
    threshold = np.full(9, 0.01)
    threshold[6] = 0.03
    ok = (gaps[0] + 1e-12 >= threshold) & np.all(gaps[1:] > 1e-12, 0)
    gate = passed & (loss <= 0.005 + 1e-12) & np.all(ok[:, :7], 1)
    return {
        "static": static,
        "routed": routed,
        "share": share,
        "cleanLoss": loss,
        "delta": gaps,
        "accepted": ok,
        "gate": gate,
        "both": np.array([gate.all(), gate.all() and ok.all()]),
    }


def report():
    index, bank, grid, state, mass, policy, passed = score.inputs()
    data = io.load(src.DEST, PINS[7225])
    f = io.load(g.DEST, PINS[7231])
    estimate = io.load(dev.cal.DEST, PINS[7159])["estimate"][1]
    C = confidence(f["q"], estimate, f["calls"][..., 1, :], state)
    beta = np.stack([refit(*sample) for sample in dev.training()])
    signals = [
        features(data, io.load(src.file(n, name), PINS[n]))
        for n, name in enumerate(src.MODELS, 7226)
    ]
    validate(policy, index, signals, C, state, beta)
    expected = check(index, bank, grid, state, mass, policy, passed)
    compare(io.load(score.DEST, PINS[7235]), expected)
    return {
        "run": 7236,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in (*dev.DEVELOPMENT, 7225, 7226, 7227, 7231, 7233, 7234, 7235)
        ],
        "layout": "Checked development coefficients by augmented least squares, marker distances, confidence and actions, and all scores by individual path indexing.",
    }, {
        "matched": np.array([beta.size, policy["mode"].size, expected["routed"].size]),
        "passed": passed,
        "both": expected["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
