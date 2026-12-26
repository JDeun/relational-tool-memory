"""R2001. Separate the time of repair, changes to bits and trust in the repaired source."""

import json

import numpy as np
import rtm_carry_delivery_withdrawal_status as old
import torch

run = old.run
trial = old.trial
sha = old.sha
KEYS = ("keep", "before", "after", "oneBest", "oneNear", "replayAll")


def options(base, p, choices, i):
    rank, slot = choices[i, :, :1]
    joint = old.old.study.study.forecast(base, p, i, rank, slot)[0]
    ts = base["steps"][i]
    original = base["original"][i]
    idx = run.indices(ts, base["offsets"][i], original)
    clean = base["predictions"][0, idx[0]]
    received = original ^ run.IDS
    loc = slot[0, received]
    flag = run.MASKS[run.IDS, loc]
    when = ts[rank[0, received]]
    t = np.arange(64)
    active = t >= when[:, None]
    np.testing.assert_array_equal(
        joint[active], p[loc[:, None], flag[:, None], idx][active]
    )

    def replay(path):
        pred = p[loc[:, None], flag[:, None], idx[path]]
        return np.where(active, pred, joint)

    variants = [joint]
    for j in range(8):
        update = (run.MASKS[:, j] == 1) & (loc != j)
        path = np.where(update, run.IDS ^ (1 << j), run.IDS)
        a = replay(path)
        np.testing.assert_array_equal(a[:, t < ts[j]], joint[:, t < ts[j]])
        np.testing.assert_array_equal(a[~update], joint[~update])
        variants.append(a)
    variants = np.stack(variants)
    nearest = np.abs(variants - clean).argmin(0)
    near = np.take_along_axis(variants, nearest[None], axis=0)[0]
    remaining = flag * (1 << loc.astype(int))
    restored = replay(remaining)
    np.testing.assert_array_equal(restored[0], joint[0])
    return variants, near, restored, clean, active


def report():
    ref = old.old.PATH.with_name("rtm-autoresearch-1999-withdrawal-status.json")
    assert (
        sha(ref) == "ccc5535130d4d57c7513836934c274320068d2cd7dad0dc54c31e729e1c9f7eb"
    )
    prev = json.loads(ref.read_text())
    assert (
        sha(old.old.PATH)
        == "e2b0e9233b47d2225a000945d76896b912c87af3309d1c169515381195ce8cd0"
    )
    doc, base, p, den, choices = old.old.prepare()
    old.old.verify(doc)
    del den
    _, _, _, y, _, _ = trial.prior.prev.source.direct.load()
    q = trial.scenarios()
    w = np.stack([q[-1], q[[4, 5]].mean(0)])
    results = []
    for i, t in enumerate(y.reshape(-1, 64)):
        pred, near, all_bits, clean, active = options(base, p, choices, i)
        loss = (pred - t) ** 2
        keep = loss[0]
        clean_gain = keep - (clean - t) ** 2
        best = keep - loss.min(0)
        near_gain = keep - (near - t) ** 2
        assert np.all(near_gain <= best + 1e-15)
        terms = np.stack(
            [
                keep,
                clean_gain * ~active,
                clean_gain * active,
                best,
                near_gain,
                keep - (all_bits - t) ** 2,
            ]
        )
        results.append(np.einsum("ci,ait->cat", w, terms, optimize=True))
    values = np.stack(results, axis=2).reshape(2, len(KEYS), 3, 128, 64)
    rows = {}
    for k, a in zip(("mixture", "equal"), values, strict=True):
        before = prev["cases"][k]
        for v, name in ((a[0], "joint"), (a[1] + a[2], "cleanInput")):
            np.testing.assert_allclose(
                v.mean((1, 2)), before[name]["panels"], rtol=0, atol=1e-12
            )
        rows[k] = {
            label: {"mean": float(v.mean()), "panels": v.mean((1, 2)).tolist()}
            for label, v in zip(KEYS, a, strict=True)
        }
        rows[k]["vsWithdrawal"] = (
            a[3].mean((1, 2)) - before["wrongOnly"]["panels"]
        ).tolist()
    mix = rows["mixture"]
    return {
        "run": 2001,
        "reference": sha(ref),
        "newTargets": 0,
        "development": True,
        "privileged": True,
        "cases": rows,
        "predictionMet": min(mix["after"]["panels"]) < 0.0005
        and min(mix["vsWithdrawal"]) > 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
