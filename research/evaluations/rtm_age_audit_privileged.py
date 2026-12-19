"""R1559. Privileged causes versus privileged outcomes at fixed active mass."""

import numpy as np
import rtm_age_audit_cause_ceiling as bound
import torch

ev = bound.evaluation
cap = bound.cap
LOCK = "5a3411c5d03a243032166757c778e88cca679fe34fdb35e145cf016bcf3c8e44"
LIMITS = bound.LIMITS[1:]


def directed(z, phase, k):
    base = min(1, sum(row[1] for row in z))
    if phase not in (1, 2):
        return base
    c, f = map(sum, z[1:3])
    if not (c and f):
        return base
    a, b = (1, k) if k else (0, 1)
    if phase == 1:
        a, b = b, a
    return min(
        1, z[0][1] + z[3][1] + (c + f) * (z[1][1] * a + z[2][1] * b) / (c * a + f * b)
    )


def costs(z, q, y, ph, t):
    fixed = {str(k or "all"): np.empty_like(q) for k in LIMITS}
    fixed["wrong"] = np.empty_like(q)
    lows = {
        f"{mode}_{k}": np.empty_like(q, dtype=np.int64)
        for k in fixed
        if k != "wrong"
        for mode in ("toward", "either")
    }
    for i, j in np.ndindex(y.shape):
        phase = int(ph[i, j]) if j >= t[i] else 0
        target = int(y[i, j])
        paths = [
            [[bound.as_fraction(x) for x in row] for row in case] for case in z[i, j]
        ]
        qs = list(map(bound.as_fraction, q[i, j]))
        base = [directed(x, 0, 1) for x in paths]

        def blend(pred, b, qs=qs):
            return qs[b] * pred[b] + (1 - qs[b]) * pred[1 - b]

        wrong = [directed(x, 3 - phase if phase in (1, 2) else 0, 8) for x in paths]
        for b in range(2):
            fixed["wrong"][i, j, b] = float(blend(wrong, b))
        for k in LIMITS:
            name = str(k or "all")
            go = [directed(x, phase, k) for x in paths]
            choose = max if target else min
            toward = [choose(a, b) for a, b in zip(base, go, strict=True)]
            either = (
                [bound.optimal(x, target, k) for x in paths]
                if phase in (1, 2)
                else base
            )
            for b in range(2):
                fixed[name][i, j, b] = float(blend(go, b))
                for mode, v in (("toward", toward), ("either", either)):
                    loss = cap.UNIT * (blend(v, b) - target) ** 2
                    lows[mode + "_" + name][i, j, b] = (
                        loss.numerator // loss.denominator
                    )
    for k, value in fixed.items():
        if k != "wrong":
            a, b = lows["either_" + k], lows["toward_" + k]
            assert (a <= b).all() and (b <= cap.upward(value, y) + 1).all()
    return fixed, lows


def run():
    p, y, ph, novel, t, _, _, _, _, bits, block = ev.assemble(LOCK)
    doc = ev.grader.read(ev.study.PATH, LOCK)
    q = ev.prior.score.orient(np.asarray(doc["belief"]["internal"]), bits)
    z = np.asarray(block["states"])
    ordered = np.where(bits[:, None, None, None, None] == 0, z, z[:, :, ::-1])
    fixed, lows = costs(ordered, q, y, ph, t)
    upper = {k: cap.upward(v, y) for k, v in p.items()}
    panels, bounds = {}, {}
    draws = ev.prior.score.old.draws()
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        pred = {k: v[sl] for k, v in p.items()} | {
            "privileged_" + k: v[sl] for k, v in fixed.items()
        }
        panel = ev.prior.score.evaluate(
            pred, y[sl], ph[sl], novel[sl], draws, primary="privileged_8"
        )
        panel["activeAfterReceipt"] = int(
            (np.isin(ph[sl], [1, 2]) & (np.arange(64)[None, :] >= t[sl, None])).sum()
        )
        panel["diagnosticPass"] = panel.pop("pass")
        panels[name] = panel
        for k, cost in lows.items():
            bounds.setdefault(k, {})[name] = {
                n: cap.report((v - cost)[sl]) for n, v in upper.items()
            }
    return {
        "run": 1559,
        "newTargets": 0,
        "privileged": True,
        "forecasts": LOCK,
        "panels": panels,
        "bounds": bounds,
        "denominator": str(4096 * cap.UNIT),
        "uniformDenominator": str(16 * 4096 * cap.UNIT),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    ev.seal.b.decoder.print_report(run())
