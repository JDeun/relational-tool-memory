"""R863. Separate conditional verification value from realized squared-error gain."""

import json

import numpy as np
import rtm_pair_variance as trained
import torch

panel, ROOT, b = trained.panel, trained.ROOT, trained.b


def ceiling(values):
    assert values.shape == (4, 32, 8)

    def maximum(z):
        per_assignment = z[panel.SLOTS, panel.ASSIGN]
        return np.sort(per_assignment, axis=-1)[:, -2:].sum(-1).mean() / 8

    return np.array([maximum(v) for v in values.reshape(-1, 8, 8)]).reshape(4, 4)


def summarize(blocks):
    assert blocks.shape == (4, 4)
    return {"mean": float(blocks.mean()), "bounds": panel.policy.audit.bootstrap(blocks)}


def account(weight, values, observed, maximum):
    def contribution(z):
        return (weight * z).reshape(4, 4, -1).mean(-1)

    value = contribution(values)
    realized = contribution(observed)
    residual = contribution(observed - values)
    np.testing.assert_allclose(value + residual, realized, atol=1e-12, rtol=0)
    assert (maximum - value).min() >= -1e-12
    return {
        "impliedGain": summarize(value),
        "realizedGain": summarize(realized),
        "residual": summarize(residual),
        "headroom": summarize(maximum - value),
    }


def run():
    ref = json.loads((ROOT / "rtm-autoresearch-860-balanced.json").read_bytes())
    report = json.loads((ROOT / "rtm-autoresearch-861-variance.json").read_bytes())
    raw, (base, full), _, v = panel.samples(with_value=True)
    assert panel.source.study.digest(panel.rows(raw)) == ref["inputDigest"]
    z = {}
    for model in panel.policy.MODELS:
        path = ROOT / f"rtm-autoresearch-860-{model}.json.gz"
        assert b.decoder.sha256_file(path) == ref["models"][model]["sha256"]
        states = panel.fit.states(b.fresh.read(path), raw.shape)
        table = trained.policy_scores(raw, states, v[:4], False)
        for k in ("linear", "uniform", "value"):
            if k in z:
                np.testing.assert_array_equal(z[k], table[k])
            z[k] = table[k]
        z[model] = table["internal"]
    maximum = ceiling(v[4:])
    stats = {}
    for k, scores in z.items():
        row = account(panel.allocation(scores), v[4:], base[4:] - full[4:], maximum)
        arm = "internal" if k in panel.policy.MODELS else k
        name = k if arm == "internal" else panel.policy.MODELS[0]
        ref_brier = report["models"][name]["forecast"]["brier"][arm]
        assert abs(row["realizedGain"]["mean"] - (base[4:].mean() - ref_brier)) < 1e-12
        stats[k] = row
    cap = stats["linear"]["headroom"]
    return {
        "run": 863,
        "heldTargets": 896,
        "newTargets": 0,
        "maximumImpliedGain": summarize(maximum),
        "policies": stats,
        "impliedMarginExcluded": cap["mean"] < 0.0005,
        "upperIntervalBelowMargin": cap["bounds"][1] < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
