"""R1709. Test reply ranking using only the magnitude of the observed revision."""

import json

import numpy as np
import rtm_trust_cause_reply_full as study
import torch

trial, seal = study.trial, study.seal
REF = "58aa25e239f8926060af50950250d0d5b0f90b76a16852ec6f09a6d1aa8a47cd"


def compare(x, y):
    assert x.shape == y.shape and x.ndim == 1
    return {
        "higher": int((x > 0).sum()),
        "lower": int((x < 0).sum()),
        "ties": int((x == 0).sum()),
        "agree": int(((x == y) & (x != 0)).sum()),
        "bothTie": int(((x == 0) & (y == 0)).sum()),
        "oneTie": int(((x == 0) ^ (y == 0)).sum()),
        "opposite": int((x * y < 0).sum()),
    }


def conditional_weights(z, w):
    mass = z[:, :, 1:3].sum(-1)
    a = mass.sum(-1)
    mask = (a > 0).all(0) & (w.sum(0) > 0)
    c = np.divide(mass[..., 0], a, out=np.full_like(a, 0.5), where=a > 0)
    raw = w * a[:2]
    weights = np.divide(raw, raw.sum(0), out=np.zeros_like(raw), where=mask)
    np.testing.assert_allclose(
        (weights * c[:2]).sum(0)[mask], c[2, mask], rtol=0, atol=1e-10
    )
    diff = np.abs(c[:2] - c[2])
    expected = weights[::-1] * abs(c[0] - c[1])
    np.testing.assert_allclose(diff[:, mask], expected[:, mask], rtol=0, atol=1e-10)
    return weights, mask


def report():
    _, d, discount = study.paired.read(study.LOCK)
    path = seal.root / "rtm-autoresearch-1706-paired.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    items, _, key = seal.load()
    assert key == ref["archive"] and ref["source"] == study.LOCK
    with np.load(trial.pairs.PATH, allow_pickle=False) as f:
        w = f["weight"].reshape(2, -1)
        z = f["joint"].reshape(3, -1, 4, 2)
    cond, mask = conditional_weights(z, w)
    sign = trial.fit.old.last.direction
    live = (abs(d) > 1e-12).all(0)
    assert mask[live.ravel()].all()
    cond = cond.reshape(d.shape)
    w = w.reshape(d.shape)
    ranks = {
        "effect": sign(abs(d[1]) - abs(d[0])),
        "weight": sign(w[0] - w[1]),
        "active": sign(cond[0] - cond[1]),
    }
    ranks.update(
        {k: sign(discount[1, i] - discount[0, i]) for i, k in enumerate(trial.ARMS)}
    )
    assert not ((ranks["effect"] * ranks["active"] < 0) & live).any()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        valid = np.array([e["matched"] for e in items[sl]], bool)
        selected = live[sl] & valid[..., None]
        target = ranks["internal"][sl][selected]
        previous = ref["panels"][name]["paired"]
        result = {k: compare(v[sl][selected], target) for k, v in ranks.items()}
        for k in trial.ARMS:
            assert previous[k]["n"] == len(target)
            for field in ("higher", "lower", "ties"):
                assert result[k][field] == previous[k][field]
        panels[name] = {
            "n": len(target),
            "ranks": result,
            "identity": compare(
                ranks["effect"][sl][selected], ranks["active"][sl][selected]
            ),
        }
    return {
        "run": 1709,
        "source": study.LOCK,
        "archive": key,
        "newTargets": 0,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report())
