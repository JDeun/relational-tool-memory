"""R1692. Upper bounds for choosing between two fixed corrections and no write."""

import json

import numpy as np
import rtm_trust_cause_neutral_score as neutral
import torch

old, seal, study = neutral.old, neutral.seal, neutral.study
LOCK = "56b7374e206b3b54cd4a8cb3755d78784222c08caca2f9c821c6f38b84fe7a69"
REF = "075c1e1b2a860c1bbe2b1f1be7d71a2d4bb28b0d431c5fc4dd0736d6a2ab51bf"
KINDS = study.transfer.KINDS


def forecasts():
    assert seal.sha(neutral.fit.PATH) == LOCK and seal.sha(old.net.PATH) == old.LOCK
    with (
        np.load(neutral.fit.PATH, allow_pickle=False) as f,
        np.load(old.net.PATH, allow_pickle=False) as g,
    ):
        assert str(f["source"]) == str(g["source"])
        assert tuple(f["names"]) == tuple(g["names"]) == neutral.fit.ARMS
        rows = f["joint"]
        baseline = g["joint"]
        np.testing.assert_array_equal(rows[-1], baseline[-1])
        v = dict(zip(neutral.fit.ARMS, rows, strict=True))
        odds = dict(zip(f["versions"].tolist(), f["odds"], strict=True))
        values = (
            v
            | odds
            | dict(
                zip(["timeInput_" + k for k in neutral.fit.ARMS], baseline, strict=True)
            )
        )
        return (
            str(f["source"]),
            {k: x[..., 1].sum(-1).reshape(8, 32, 64) for k, x in values.items()},
            old.factor(rows[-1])[1].reshape(8, 32, 64),
        )


def options(p, k):
    return np.stack([p["no_relation"], p["timeInput_" + k], p[k]])


def ceilings(y, ours, other):
    assert ours.shape == other.shape == (3, *y.shape)
    np.testing.assert_array_equal(ours[0], other[0])
    loss = (ours - y) ** 2
    cost = (other - y) ** 2
    best = loss.argmin(0)
    gap = cost - loss
    top = gap.argmax(0)

    def select(v, i):
        return np.take_along_axis(v, i[None], 0)[0]

    a = loss[0] - loss.min(0)
    b = gap.max(0)
    np.testing.assert_array_equal(b, select(cost, top) - select(loss, top))
    assert (a >= 0).all() and (b >= 0).all()
    return {
        "vsOff": float(a.mean()),
        "sameChoice": float(b.mean()),
        "sameChoiceExcluded": bool(b.mean() < 0.0005 - 1e-12),
        "bestToolChoices": np.bincount(best.ravel(), minlength=3).tolist(),
        "bestGapChoices": np.bincount(top.ravel(), minlength=3).tolist(),
        "fixedDirect": float(
            cost.mean(axis=tuple(range(1, cost.ndim))).min() - loss.min(0).mean()
        ),
    }


def panels():
    key, p, _ = forecasts()
    path = seal.root / "rtm-autoresearch-1691-neutral.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["archive"] == key and ref["source"] == LOCK
    for name, source, sl, args, baseline, _, _, _, _ in study.reference(old.LOCK):
        assert key == source
        items, y, _, _, _ = args
        valid = np.array([e["matched"] for e in items], bool)
        controls = baseline | {k: v[sl] for k, v in p.items()}
        expected = ref["panels"][name]["brier"]
        assert len(controls) == 129 and set(controls) == set(expected)
        for k, v in controls.items():
            assert abs(((v - y) ** 2)[valid].mean() - expected[k]) < 1e-12
        yield name, key, sl, args, valid, controls


def report():
    result = {}
    for name, key, _, args, valid, p in panels():
        y = args[1][valid]
        a = options(p, "internal")[:, valid]
        result[name] = {
            k: ceilings(y, a, options(p, k)[:, valid]) for k in KINDS if k != "internal"
        }
    return {
        "run": 1692,
        "archive": key,
        "newTargets": 0,
        "panels": result,
        "primary": "direct",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report())
