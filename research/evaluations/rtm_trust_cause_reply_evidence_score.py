"""R1700. Score subsequent observation gates after sealing all predictions."""

import json
import sys

import numpy as np
import rtm_trust_cause_reply_evidence as trial
import torch

fractions = trial.fractions
prior = fractions.prior
fit, seal, study = prior.fit, prior.seal, prior.study
REF = "60edc7626755f2ac1c482164298859dafa5a87aab1b68dd3ab649da5453219ad"


def panels():
    path = seal.root / "rtm-autoresearch-1697-reply.json"
    assert seal.sha(path) == REF and seal.sha(prior.route.PATH) == prior.ROUTES
    ref = json.loads(path.read_bytes())
    key, pred = study.prior.read(fit, fractions.LOCK)
    assert key == ref["archive"] and ref["source"] == fractions.LOCK
    with np.load(prior.route.PATH, allow_pickle=False) as f:
        routed = dict(zip(f["names"].tolist(), f["tool"], strict=True))
    for name, source, sl, args, valid, p in prior.route.limit.panels():
        assert key == source
        expected = ref["panels"][name]["brier"]
        old = {("neutral_internal" if k == "internal" else k): v for k, v in p.items()}
        old.update(
            {
                ("internal" if k == "internal_latest" else k): v[sl]
                for k, v in routed.items()
            }
        )
        controls = {
            ("previous_" + k if k in fit.ARMS else k): v for k, v in old.items()
        }
        controls.update(dict(zip(fit.ARMS, pred[:, sl], strict=True)))
        assert len(controls) == 161 and set(controls) == set(expected)
        for k, v in controls.items():
            assert abs(((v - args[1]) ** 2)[valid].mean() - expected[k]) < 1e-12
        yield name, key, sl, args, valid, controls


def read(lock):
    assert seal.sha(trial.PATH) == lock
    assert seal.sha(trial.last.PATH) == fit.data.HELD
    q = fractions.prepare()
    with np.load(fractions.PATH, allow_pickle=False) as f:
        for k, v in q.items():
            np.testing.assert_array_equal(f[k], v)
    with (
        np.load(trial.PATH, allow_pickle=False) as g,
        np.load(trial.last.PATH, allow_pickle=False) as h,
    ):
        assert str(g["source"]) == str(q["source"]) == str(h["source"])
        ev = np.stack(
            [
                trial.cumulative(a, b, t)
                for a, b, t in zip(g["full"], g["masked"], h["latest"], strict=True)
            ]
        )
        np.testing.assert_array_equal(ev, g["score"])
        doc = trial.predict({"score": ev, "source": g["source"]})
        for k, v in doc.items():
            np.testing.assert_array_equal(g[k], v)
    forecasts = dict(zip(q["names"].tolist(), q["tool"], strict=True))
    forecasts.update(dict(zip(doc["names"].tolist(), doc["tool"], strict=True)))
    assert len(forecasts) == 12
    return str(q["source"]), forecasts, trial.last.direction(ev.reshape(8, 32, 64))


def report(lock):
    archive, values, sign = read(lock)
    results = {}
    for name, key, sl, args, valid, p in panels():
        assert archive == key
        items, y, phase, _, counts = args
        controls = {
            ("always_" + k if k in ("internal", "no_relation") else k): v
            for k, v in p.items()
        }
        new = {k: v[sl] for k, v in values.items()}
        new["internal"] = new.pop("internal_against")
        new["no_relation"] = p["no_relation"]
        out = study.prior.evaluate(items, y, phase, controls, counts, new, expected=174)
        ph = phase[valid].reshape(4, 2, 8, 64)
        diff = (p["internal"] - y) ** 2 - (new["internal"] - y) ** 2
        out["vsAlways"] = study.study.by_phase(
            diff[valid].reshape(ph.shape), ph, counts
        )
        which = sign[sl][valid].reshape(ph.shape)
        masks = {"all": np.ones_like(ph, bool)} | {
            k: ph == i for i, k in enumerate(seal.score.NAMES)
        }
        out["choices"] = {
            k: np.bincount(which[m] + 1, minlength=3).tolist() for k, m in masks.items()
        }
        for k in ("internal", "direct", "quarter"):
            base = p[k] if k in fit.ARMS else new[k]
            against = new[k + "_against" if k != "internal" else k]
            support = new[k + "_support"]
            np.testing.assert_array_equal(
                against, np.where(sign[sl] < 0, base, p["no_relation"])
            )
            np.testing.assert_array_equal(
                support, np.where(sign[sl] > 0, base, p["no_relation"])
            )
        results[name] = out
    return {
        "run": 1700,
        "archive": archive,
        "source": lock,
        "newTargets": 0,
        "primary": "internal_against",
        "panels": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
