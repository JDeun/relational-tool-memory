"""R1579. Measure the duration of recovery and compare effects at identical positions."""

import numpy as np
import rtm_carry_duration as study
import torch

trial, b = study.trial, study.b
direct = trial.direct
LOCK = "1613558971745b8e62998a598971a0056c5e6e4b8f0bf9507489f8943626d069"


def draws():
    rng = np.random.default_rng(157901)
    counts = rng.multinomial(32, np.full(32, 1 / 32), size=(20000, 12))
    assert (counts.sum(-1) == 32).all()
    return counts.reshape(20000, 384).astype(float)


def estimate(delta, weights, mask):
    selected = mask.sum(-1).ravel()
    observations = (delta * mask).sum(-1).ravel()
    totals = weights @ selected
    assert (totals > 0).all()
    samples = (weights @ observations) / totals
    return {
        "n": int(selected.sum()),
        "mean": float(observations.sum() / selected.sum()),
        "bounds": np.quantile(samples, [0.025, 0.975]).tolist(),
        "panelSums": observations.reshape(3, -1).sum(-1).tolist(),
    }


def report():
    doc = b.fresh.read(study.PATH)
    assert study.raw.prior.digest(doc) == LOCK and doc == study.prepare()
    old = trial.archived()
    evidence = trial.evidence()
    _, x, t, y, phase, novel = direct.load()
    off = x[..., 1].sum(-1)
    weights = draws()
    rows = {}
    allp = {
        m: {k: np.asarray(v["p"]) for k, v in d.items()}
        for m, d in doc["models"].items()
    }
    everywhere = np.ones_like(y, dtype=bool)
    for m, previous in old["models"].items():
        panels = [previous["panels"][k] for k in direct.phases.IDS]
        keys = set(panels[0]["margins"]) - {"best908"}
        extra = {
            k: np.array([v["brier"] + v["margins"][k] for v in panels])
            for k in sorted(keys)
        }
        assert len(extra) == 124
        extra["adaptive"] = np.array([v["brier"] for v in panels])
        for a in (m, "linear", "bilinear"):
            for k, val in allp[a].items():
                if (a, k) != (m, "once"):
                    extra["duration_" + a + "_" + k] = ((val - y) ** 2).mean((1, 2))
        assert len(extra) == 142
        p = allp[m]["once"]
        row = direct.compare(p, off, y, t, phase, novel, extra)
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        ratio, s, f = evidence[m]
        mask = study.decisions(ratio > study.raw.TOL)["once"]
        delta = (s - y) ** 2 - (f - y) ** 2
        short = (s - y) ** 2 - (p - y) ** 2
        np.testing.assert_allclose(short, delta * mask, atol=1e-12, rtol=0)
        ref = old["events"][m]["resume"]
        np.testing.assert_allclose(
            short.mean((1, 2)), ref["panelContribution"], rtol=0, atol=1e-12
        )
        assert abs(short.mean() - ref["contribution"]) < 1e-12
        paired = {
            "vsShort": estimate(short, weights, everywhere),
            "atEntry": estimate(delta, weights, mask),
        }
        for k in ("twice", "neverAgain", "delay"):
            paired[k] = estimate(
                (allp[m][k] - y) ** 2 - (p - y) ** 2, weights, everywhere
            )
        for name in ("linear", "bilinear"):
            _, base, full = evidence[name]
            effect = (base - y) ** 2 - (full - y) ** 2
            paired["entryEffectVs_" + name] = estimate(delta - effect, weights, mask)
            paired["entryLossVs_" + name] = estimate(
                (full - y) ** 2 - (f - y) ** 2, weights, mask
            )
        rows[m] = row | {"controls": len(extra), "paired": paired}
    return {
        "run": 1579,
        "forecasts": LOCK,
        "parent": trial.LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
