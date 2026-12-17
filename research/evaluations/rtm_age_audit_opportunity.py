"""R1560. Opportunity to act earlier with the same audit information."""

import json
import sys

import numpy as np
import rtm_age_audit_privileged as earlier
import torch

ev, cap = earlier.ev, earlier.cap
seal = ev.seal


def intervals(phase, first, t):
    assert (first <= t).all() and (first >= 0).all()
    active = np.isin(phase, [1, 2])
    idx = np.arange(phase.shape[1])[None, :]
    before = idx < first[:, None]
    pre = idx < t[:, None]
    masks = {
        "beforeFirst": active & before,
        "waiting": active & pre & ~before,
        "confirmed": active & ~pre,
    }
    np.testing.assert_array_equal(sum(np.int64(m) for m in masks.values()), active)
    return {
        k: {"sites": int(m.sum()), "histories": int(m.any(1).sum())}
        for k, m in masks.items()
    }


def run():
    p, y, ph, novel, t, _, _, _, _, bits, block = ev.assemble(earlier.LOCK)
    doc = ev.grader.read(ev.study.PATH, earlier.LOCK)
    old = json.loads((seal.root / "rtm-autoresearch-1559-privileged.json").read_bytes())
    assert old["forecasts"] == earlier.LOCK
    q = ev.prior.score.orient(np.asarray(doc["belief"]["internal"]), bits)
    raw = np.asarray(block["states"])
    z = np.where(bits[:, None, None, None, None] == 0, raw, raw[:, :, ::-1])
    pre = np.arange(64)[None, :] < t[:, None]
    np.testing.assert_array_equal(z[:, :, 0][pre], z[:, :, 1][pre])
    np.testing.assert_allclose(
        z[..., 1].sum(-1)[pre], p["noCheck"][pre], atol=1e-9, rtol=0
    )
    first = np.array(
        [min(args[3]) for args, step in ev.study.train.channel.examples(False)]
    )
    upper = {k: cap.upward(v, y) for k, v in p.items()}
    panels, bounds, counts = {}, {}, {}
    draws = ev.prior.score.old.draws()
    for mode, when in (("confirmed", t), ("first", first), ("start", np.zeros_like(t))):
        fixed, lows = earlier.costs(z, q, y, ph, when)
        np.testing.assert_array_equal(fixed["8"][..., 0][pre], fixed["8"][..., 1][pre])
        panels[mode] = {}
        for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
            pred = {k: v[sl] for k, v in p.items()} | {"privileged_8": fixed["8"][sl]}
            panel = ev.prior.score.evaluate(
                pred, y[sl], ph[sl], novel[sl], draws, primary="privileged_8"
            )
            panel["diagnosticPass"] = panel.pop("pass")
            panels[mode][name] = panel
            if mode == "confirmed":
                counts[name] = intervals(ph[sl], first[sl], t[sl])
                assert (
                    counts[name]["confirmed"]["sites"]
                    == old["panels"][name]["activeAfterReceipt"]
                )
                for key, v in panel["vs"].items():
                    assert v == old["panels"][name]["vs"][key]
            for k in ("toward_all", "either_8"):
                rec = {n: cap.report((v - lows[k])[sl]) for n, v in upper.items()}
                if mode == "confirmed":
                    assert rec == old["bounds"][k][name]
                bounds.setdefault(mode + "_" + k, {})[name] = rec
        print(mode, flush=True, file=sys.stderr)
    return {
        "run": 1560,
        "newTargets": 0,
        "privileged": True,
        "forecasts": earlier.LOCK,
        "counts": counts,
        "first": first.tolist(),
        "confirmed": t.tolist(),
        "panels": panels,
        "bounds": bounds,
        "denominator": old["denominator"],
        "uniformDenominator": old["uniformDenominator"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run())
