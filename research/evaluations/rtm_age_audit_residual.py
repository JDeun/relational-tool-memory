"""R1565. Why a better cause probability need not improve the tool prediction."""

import json

import numpy as np
import rtm_age_audit_diagnosis_score as diag
import torch

trial, sc, score, seal = diag.trial, diag.sc, diag.score, diag.seal
LOCK = "33357044fd088308c126026515ca714d8438845b80a64484241fffee53ef7d3b"


def reference(z, h):
    mass = z.sum(-1)
    a = mass[..., 1:3].sum(-1)
    low = mass[..., 1:3].min(-1) == 0

    def cond(k):
        return np.divide(
            z[..., k, 1], mass[..., k], out=np.zeros_like(a), where=mass[..., k] > 0
        )

    c, f = cond(1), cond(2)
    d = np.where(low, 0, a * (f - c))
    intercept = (
        z[..., 0, 1] + z[..., 3, 1] + np.where(low, z[..., 1:3, 1].sum(-1), a * c)
    )
    return intercept + d * h, d, low


def split(b, p, rb, rp, y, h, u, d):
    cause = (rb - h) ** 2 - (rp - h) ** 2
    tool = (b - y) ** 2 - (p - y) ** 2
    weighted = d * d * cause
    coupling = (b - u) ** 2 - (p - u) ** 2 - weighted
    residual = 2 * (p - b) * (y - u)
    np.testing.assert_allclose(tool, weighted + coupling + residual, rtol=0, atol=1e-12)
    return {
        "cause": cause,
        "tool": tool,
        "sensitivitySquared": d * d,
        "weighted": weighted,
        "coupling": coupling,
        "residual": residual,
    }


def summarize(data, mask, draws, ref):
    result = {}
    for mode, avg in (("clean", lambda x: x[..., 0]), ("uniform", score.average)):
        d = {k: avg(v) for k, v in data.items()}
        stats = {k: score.paired(v, draws, mask) for k, v in d.items()}
        for k in ("tool", "cause"):
            for key in ("gain", "bounds"):
                np.testing.assert_allclose(
                    stats[k][key], ref[k][mode][key], rtol=0, atol=1e-12
                )
        means = stats["cause"]["gain"] * stats["sensitivitySquared"]["gain"]
        sites = mask.sum(1)
        n = draws @ sites

        def boot(v, n=n):
            return (draws @ (mask * v).sum(1)) / np.maximum(1, n)

        prod = boot(d["cause"]) * boot(d["sensitivitySquared"])
        for k, m, x in (
            ("product", means, prod),
            (
                "covariance",
                stats["weighted"]["gain"] - means,
                boot(d["weighted"]) - prod,
            ),
        ):
            stats[k] = {
                "gain": m,
                "bounds": np.quantile(x[n > 0], [0.025, 0.975]).tolist(),
                "empty": int((n == 0).sum()),
            }
        result[mode] = stats
    return result


def run():
    raw = sc.grader.read(trial.PATH, LOCK)
    ref = json.loads((seal.root / "rtm-autoresearch-1564-diagnosis.json").read_bytes())
    assert (
        ref["source"] == LOCK
        and raw["early"] == trial.EARLY
        and raw["late"] == trial.LATE
    )
    data, _, bits, y, ph, _ = score.load(trial.study.train.SOURCE)
    states = sc.prior.load(trial.cause.STATES)["held"]
    z = np.asarray(states["states"])
    prob = trial.study.train.encode(data["held"])[2].numpy()[..., None, None]
    joint = z * prob + z[:, :, ::-1] * (1 - prob)
    h = (ph == 2)[..., None]
    u, d, low = reference(joint, h)
    np.testing.assert_allclose(
        joint.sum(-1), raw["paths"]["off"]["mass"], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        u + d * (np.array(raw["paths"]["off"]["fault"]) - h),
        joint[..., 1].sum(-1),
        atol=1e-12,
        rtol=0,
    )
    pre = np.arange(64)[None, :] < np.array(data["held"]["steps"])[:, None]
    active = np.isin(ph, [1, 2])
    draws = score.old.draws()
    out = {}
    for kind, path, lock in (
        ("early", trial.study.PATH, trial.EARLY),
        ("late", trial.cause.PATH, trial.LATE),
    ):
        doc = sc.grader.read(path, lock)

        def pair(k, doc=doc, kind=kind):
            key = "off" if k == "off" else kind + "_" + k
            return np.asarray(
                doc["off"] if k == "off" else doc["predictions"][k]
            ), np.asarray(raw["paths"][key]["fault"])

        p, rp = pair("internal")
        for control in ("conditional", "off"):
            b, rb = pair(control)
            values = split(b, p, rb, rp, y[..., None], h, u, d)
            oriented = {k: score.orient(v, bits) for k, v in values.items()}
            assert abs(values["coupling"][pre]).max() < 1e-12
            key = "off" if control == "off" else kind + "_" + control
            for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
                mask = active[sl]
                report = out.setdefault(
                    name,
                    {
                        "zeroSupport": score.orient(low, bits)[sl][mask]
                        .sum(0)
                        .tolist(),
                        "vs": {},
                    },
                )
                old = ref["panels"][name]["vs"][kind][key]["active"]
                rec = summarize(
                    {k: v[sl] for k, v in oriented.items()}, mask, draws, old
                )
                rec["maxPrefixCoupling"] = float(
                    abs(values["coupling"][sl][pre[sl]]).max()
                )
                report["vs"][kind + "_" + control] = rec
    return {"run": 1565, "newTargets": 0, "source": LOCK, "panels": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run())
