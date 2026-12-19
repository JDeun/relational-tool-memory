"""R1531. Exact hindsight bounds on routing stored binary predictions."""

import json
from fractions import Fraction

import numpy as np
import rtm_age_audit_attribution as a
import torch
from rtm_trust_receipt_exact import dyadic


def ratio(n, d):
    q = Fraction(int(n), int(d))
    return {
        "numerator": str(q.numerator),
        "denominator": str(q.denominator),
        "gain": float(q),
        "below": q < Fraction(1, 2000),
    }


def ceilings(y, forecasts, post):
    # The first row is the reference, available at every decision.
    assert forecasts.ndim == 3 and y.shape == forecasts.shape[1:] == post.shape
    assert np.isin(y, [0, 1]).all() and post.dtype == bool
    assert forecasts.min() >= 0 and forecasts.max() <= 1
    p, unit = dyadic(forecasts)
    q = p[0]
    either = np.stack((q**2 - p.min(0) ** 2, (unit - q) ** 2 - (unit - p.max(0)) ** 2))
    site = np.where(y == 1, either[1], either[0])
    target = y.astype(int).astype(object) * unit
    delta = (q - target) ** 2 - (p - target) ** 2
    np.testing.assert_array_equal(site, delta.max(0))
    values = {
        "history": delta.sum(2).max(0).sum(),
        "postHistory": (delta * post).sum(2).max(0).sum(),
        "site": site.sum(),
        "postSite": site[post].sum(),
        "anyBinaryTargets": either.max(0).sum(),
    }
    assert values["history"] <= values["site"] <= values["anyBinaryTargets"]
    assert values["postHistory"] <= values["postSite"] <= values["site"]
    return {k: ratio(v, unit**2 * y.size) for k, v in values.items()}


def run():
    _, y, _, choices, pred = a.load()
    source = a.seal.root / "rtm-autoresearch-1530-attribution.json"
    ref = json.loads(source.read_bytes())
    assert ref["source"] == a.seal.sha(a.REF)
    post = np.arange(64)[None, :] >= np.array([t for t, _, _ in choices])[:, None]
    out = {}
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        out[name] = {}
        for m, v in pred.items():
            p = np.stack([v[k][sl] for k in ("disabled", "after", "before")])
            pair = ceilings(y[sl], p[:2], post[sl])
            triple = ceilings(y[sl], p, post[sl])
            old = ref["results"][name][m]
            g = (y[sl] - p[0]) ** 2 - (y[sl] - p[1]) ** 2
            np.testing.assert_allclose(
                g.mean(1), old["total"]["perHistory"], atol=1e-15, rtol=0
            )
            assert old["total"]["mean"] <= pair["history"]["gain"] + 1e-15
            for replay in old["replay"].values():
                assert (
                    replay["vsDisabled"]["gain"] <= pair["postHistory"]["gain"] + 1e-15
                )
            assert all(pair[k]["gain"] <= triple[k]["gain"] for k in pair)
            out[name][m] = {"pair": pair, "triple": triple}
    return {"run": 1531, "source": a.seal.sha(source), "newTargets": 0, "results": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    a.seal.b.decoder.print_report(run())
