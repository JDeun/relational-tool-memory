"""R1697. Compare the observed reply update with all frozen R1694 forecasts."""

import json
import sys

import numpy as np
import rtm_trust_cause_reply_fit as fit
import rtm_trust_cause_route as route
import torch

last, seal, study = fit.last, fit.seal, fit.last.study
ROUTES = "9230b485a041f09b6a4ac73e15943d9a8c4ca8be975cea170550bc38d60b852c"
REF = "84ec95d049113e52ab83c2a8d28d41849e5f639bba47188e60a0f321717140eb"


def directions(z, delta):
    c = last.factor(z[-1])[1]
    sign = last.direction(delta)
    live = sign != 0
    rows = {}
    for k, v in zip(fit.ARMS, z, strict=True):
        move = last.direction(last.factor(v)[1] - c)
        rows[k] = {
            "same": int(((move == sign) & live).sum()),
            "reverse": int(((move == -sign) & live).sum()),
            "abstain": int(((move == 0) & live).sum()),
            "moveWithZeroDelta": int(((move != 0) & ~live).sum()),
        }
    return {"nonzero": int(live.sum()), "total": len(sign), "counts": rows}


def report(lock):
    key, pred = study.prior.read(fit, lock)
    path = seal.root / "rtm-autoresearch-1694-route.json"
    assert seal.sha(path) == REF and seal.sha(route.PATH) == ROUTES
    ref = json.loads(path.read_bytes())
    assert ref["archive"] == key and ref["source"] == ROUTES
    assert seal.sha(last.PATH) == fit.data.HELD and seal.sha(last.net.PATH) == last.LOCK
    assert seal.sha(fit.data.PATH) == fit.TRAIN
    with (
        np.load(fit.PATH, allow_pickle=False) as f,
        np.load(last.PATH, allow_pickle=False) as g,
        np.load(last.net.PATH, allow_pickle=False) as h,
        np.load(route.PATH, allow_pickle=False) as r,
    ):
        assert (
            str(f["trainingReplies"]) == fit.TRAIN
            and str(f["heldReplies"]) == fit.data.HELD
        )
        assert str(g["source"]) == str(h["source"]) == str(r["source"]) == key
        for k in ("visible", "phase", "teacher", "state"):
            np.testing.assert_array_equal(f[k], h[k])
        z = f["joint"]
        np.testing.assert_array_equal(z[-1], h["joint"][-1])
        np.testing.assert_allclose(z[5], z[-1], atol=1e-10, rtol=0)
        for v in z:
            np.testing.assert_allclose(
                study.transfer.cause_only(z[-1], v), v, atol=1e-10, rtol=0
            )
        delta = g["delta"]
        routed = dict(zip(r["names"].tolist(), r["tool"], strict=True))
    panels = {}
    for name, source, sl, args, valid, p in route.limit.panels():
        assert source == key
        items, y, phase, _, counts = args
        original = {
            ("neutral_internal" if k == "internal" else k): v for k, v in p.items()
        }
        original.update(
            {
                ("internal" if k == "internal_latest" else k): v[sl]
                for k, v in routed.items()
            }
        )
        expected = ref["panels"][name]["brier"]
        assert len(original) == 153 and set(original) == set(expected)
        for k, v in original.items():
            assert abs(((v - y) ** 2)[valid].mean() - expected[k]) < 1e-12
        controls = {
            ("previous_" + k if k in fit.ARMS else k): v for k, v in original.items()
        }
        new = dict(zip(fit.ARMS, pred[:, sl], strict=True))
        out = study.prior.evaluate(items, y, phase, controls, counts, new, expected=161)
        ph = phase[valid].reshape(4, 2, 8, 64)
        diff = (p["timeInput_internal"] - y) ** 2 - (new["internal"] - y) ** 2
        out["vsTiming"] = study.study.by_phase(
            diff[valid].reshape(ph.shape), ph, counts
        )
        state = {
            k: v.sum(-1).reshape(8, 32, 64, 4)[sl][valid].reshape(*ph.shape, 4)
            for k, v in zip(fit.ARMS, z, strict=True)
        }
        out["conditional"] = study.conditional_metrics(state, ph, counts)
        panels[name] = out
    return {
        "run": 1697,
        "archive": key,
        "source": lock,
        "newTargets": 0,
        "primary": "internal",
        "directions": directions(z, delta),
        "panels": panels,
        "pass": all(x["pass"] for x in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
