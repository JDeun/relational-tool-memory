"""R1532. Matched audit contrasts and overlap of influential histories."""

import numpy as np
import rtm_age_audit_attribution as a
import torch


def contrasts(y, d0, d1, m0, m1):
    l0, l1, u0, u1 = [(p - y) ** 2 for p in (d0, d1, m0, m1)]
    before, after = l0 - u0, l1 - u1
    delta = after - before
    np.testing.assert_allclose(delta, (u0 - u1) - (l0 - l1), atol=5e-16, rtol=0)
    return {
        "without": before,
        "with": after,
        "difference": delta,
        "directAudit": l0 - l1,
        "internalAudit": u0 - u1,
    }


def overlap(rows):
    top = {
        k: np.argsort(-v.mean(1), kind="stable")[:3].tolist() for k, v in rows.items()
    }
    return {
        k: {
            "top": top[k],
            "common": {m: len(set(t) & set(top[k])) for m, t in top.items()},
            "withoutTop": {
                m: float(np.delete(v, t, axis=0).mean()) for m, t in top.items()
            },
        }
        for k, v in rows.items()
    }


def run():
    ref, y, ph, choices, pred = a.load()
    plan = a.seal.b.fresh.read(a.seal.plan.PLAN)
    valid = np.array([e["matched"] for e in plan["entries"]], bool)
    raw = a.seal.b.fresh.read(a.seal.forecasts.FORECASTS)["predictions"]
    direct = [np.asarray(raw[k])[valid] for k in ("reassess", "both")]
    pre = np.arange(64)[None, :] < np.array([t for t, _, _ in choices])[:, None]
    np.testing.assert_array_equal(direct[0][pre], direct[1][pre])
    draws = a.trial.score.previous.draws()
    results = {}
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        out = {}
        rows = {}
        for m, v in pred.items():
            z = contrasts(
                y[sl], direct[0][sl], direct[1][sl], v["before"][sl], v["after"][sl]
            )
            assert abs(z["difference"][pre[sl]]).max() < 1e-9
            rows[m] = z["with"]
            scores = {k: a.compare(g, draws) for k, g in z.items()}
            old = ref["panels"][name]["tests"]
            assert scores["with"] == old[m]["vs"]["both"]
            assert scores["directAudit"] == old["both"]["vs"]["reassess"]
            assert scores["internalAudit"] == old[m]["vs"][m + "_before"]
            sub = {
                k: a.subtotal(z["difference"], ph[sl] == i)
                for i, k in enumerate(a.trial.score.previous.NAMES)
            }
            assert (
                abs(
                    sum(s["contribution"] for s in sub.values())
                    - scores["difference"]["gain"]
                )
                < 1e-15
            )
            out[m] = {"scores": scores, "differencePhases": sub}
        results[name] = {"contrasts": out, "influence": overlap(rows)}
    return {
        "run": 1532,
        "source": a.seal.sha(a.REF),
        "newTargets": 0,
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    a.seal.b.decoder.print_report(run())
