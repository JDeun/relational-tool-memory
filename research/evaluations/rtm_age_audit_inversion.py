"""R1551. Which evidence would have to license contradicting an audit?"""

import numpy as np
import rtm_age_audit_noninverting as g
import torch

cap = g.cap


def required(extra, need):
    assert (extra >= 0).all()
    if need <= 0:
        return 0
    for count, x in enumerate(sorted(map(int, extra.flat), reverse=True), 1):
        need -= x
        if need <= 0:
            return count
    return None


def limits(omit, reply, opposite, pi, threshold):
    base = np.minimum(omit, reply)
    low = np.where(pi < threshold, np.minimum(base, opposite), base)
    return base, low


def panel(base, low, controls):
    extra = (base - low)[..., 0]
    result = {}
    for k, up in controls.items():
        target = (4096 * cap.UNIT + 1999) // 2000
        need = target - int((up - base)[..., 0].sum())
        r = cap.report(up - low)
        r["minSites"] = required(extra, need)
        r["minHistories"] = required(extra.sum(1), need)
        assert (r["minSites"] is None) == (int(r["cleanNumerator"]) < target)
        result[k] = r
    return result


def run():
    data, p, bits, y, _, _ = cap.score.load(cap.experiment.SOURCE)
    pi = cap.score.orient(np.asarray(data["held"]["pi"]), bits)
    assert ((pi > 0) & (pi < 1)).all()
    inputs = [g.down(p[k], y) for k in ("noCheck", "received", "opposite")]
    controls = {k: cap.upward(v, y) for k, v in p.items()}
    results = {}
    previous = None
    for limit in (1 / 16, 1 / 2, 1):
        base, low = limits(*inputs, pi, limit)
        assert previous is None or (low <= previous).all()
        previous = low
        results[str(limit)] = {
            name: panel(base[sl], low[sl], {k: v[sl] for k, v in controls.items()})
            for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128)))
        }
    return {
        "run": 1551,
        "newTargets": 0,
        "source": cap.experiment.SOURCE,
        "bounds": results,
        "denominator": str(4096 * cap.UNIT),
        "uniformDenominator": str(16 * 4096 * cap.UNIT),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cap.experiment.seal.b.decoder.print_report(run())
