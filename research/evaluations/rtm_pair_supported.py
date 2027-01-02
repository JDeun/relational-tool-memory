"""R866. Learn a bounded correction from surviving temporal states only."""

import json

import numpy as np
import rtm_pair_transfer_check as transfer
import torch

signed, panel = transfer.signed, transfer.panel
b, ROOT, policy = panel.b, panel.ROOT, panel.policy


def second_labels():
    y = [a[2][:, 1] for a in panel.source.datasets()]
    s, key = signed.published()
    for v in signed.trial.COHORTS:
        evidence = b.fresh.read(signed.outcome_path(v))
        assert evidence["seal"] == key and evidence["run"] == v
        with signed.trial.active(v):
            y.append(signed.study.run.outcomes(evidence | {"sealed": s["entries"][str(v)]})[:, 1])
    return np.array(y)[..., None]


def load():
    results = {}
    for v, tag in ((860, "balanced"), (864, "transfer")):
        ref = json.loads((ROOT / f"rtm-autoresearch-{v}-{tag}.json").read_bytes())
        rows = b.fresh.read(ROOT / f"rtm-autoresearch-{v}-inputs.json.gz")["rows"]
        assert ref["inputDigest"] == signed.digest(rows)
        raw = np.asarray([x[1] for x in rows]).reshape(2, 8, 32, 8, 16)
        features = {}
        for model in policy.MODELS:
            path = ROOT / f"rtm-autoresearch-{v}-{model}.json.gz"
            assert b.decoder.sha256_file(path) == ref["models"][model]["sha256"]
            assert ref["models"][model]["ordinaryPreserved"]
            states = panel.fit.states(b.fresh.read(path), raw.shape)
            features[model] = states["aligned"][1]
            features[model + "Random"] = states["random"][1]
        results[v] = {"prior": raw[0], "linear": raw[1], "quadratic": panel.fit.lm.quadratic(raw[1]), **features}
    joined = {}
    for name, x in results[860].items():
        np.testing.assert_array_equal(x[:4], results[864][name][:4])
        joined[name] = np.concatenate([x, results[864][name][4:]])
    return joined


def support_check(prior, post):
    old = prior.reshape(*prior.shape[:-1], 2, 8)
    kept = post.reshape(old.shape)
    r, off, on, bit = policy.temporal.trust.decode(post)
    allowed = bit[..., None, None] == np.array([False, False, True, True] * 2)

    def project(v):
        m = np.where(allowed, v, 0)
        return 0.5 * m / m.sum(-1, keepdims=True)

    result = project(old)
    np.testing.assert_allclose(result, kept, rtol=0, atol=1e-12)
    changed = np.where(allowed, old, old[..., [1, 0, 3, 2, 5, 4, 7, 6]])
    np.testing.assert_array_equal(result, project(changed))
    assert np.any(old != changed)
    return r, off, on


def train(x, gate, residual):
    flat = x.reshape(-1, x.shape[-1])
    mu, std = flat.mean(0), flat.std(0)
    std[std < 1e-10] = 1

    def design(v):
        return np.concatenate([np.ones_like(v[..., :1]), (v - mu) / std], axis=-1)

    a = design(flat) * gate.reshape(-1, 1)
    coef = np.linalg.solve(a.T @ a + 8 * np.eye(a.shape[1]), a.T @ residual.ravel())

    def predict(z):
        return design(z) @ coef

    return predict


def correct(r, off, on, delta):
    return (off + r * (on - off) + 4 * r * (1 - r) * delta).clip(0, 1)


def report(features, y, novel):
    r, off, on = support_check(features["prior"], features["linear"])
    p = correct(r, off, on, 0)
    pred = {"base": p[4:]}
    for k, x in features.items():
        if k == "prior":
            continue
        read = train(x[:4], 4 * r[:4] * (1 - r[:4]), y[:4] - p[:4])
        delta = read(x[4:])
        pred[k] = correct(r[4:], off[4:], on[4:], delta)
        if k in policy.MODELS:
            pred[k + "Removed"] = correct(r[4:], off[4:], on[4:], read(np.zeros_like(x[4:])))
        for status, expected in ((0, off), (1, on)):
            fully = correct(status, off[4:], on[4:], delta)
            np.testing.assert_allclose(fully, expected[4:], rtol=0, atol=1e-12)
            restored = correct(r[4:], off[4:], on[4:], read(x[4:]))
            np.testing.assert_array_equal(restored, pred[k])
            np.testing.assert_array_equal(fully, correct(status, off[4:], on[4:], read(x[4:])))
    loss = {k: ((v - y[4:]) ** 2).mean(-1) for k, v in pred.items()}
    reports = {}
    for idx, sl in enumerate((slice(4), slice(4, 8))):
        brier = {k: float(v[sl].mean()) for k, v in loss.items()}
        models = {}
        for m in policy.MODELS:
            controls = ("base", "linear", "quadratic", m + "Random", m + "Removed")
            gains = {k: brier[k] - brier[m] for k in controls}
            blocks = (loss["linear"][sl] - loss[m][sl]).reshape(4, 4, 8).mean(-1)
            bounds = policy.audit.bootstrap(blocks)
            unseen = float((loss["base"][sl] - loss[m][sl])[novel[sl]].mean())
            models[m] = {
                "gain": gains,
                "bounds": bounds,
                "novelVsBase": unseen,
                "pass": min(gains.values()) >= 0.0005 and bounds[0] > 0 and unseen >= 0,
            }
        reports[("827", "848")[idx]] = {"brier": brier, "models": models}
    return {
        "run": 866,
        "heldTargets": 256,
        "newTargets": 0,
        "panels": reports,
        "survivingInputsPreserved": True,
        "conditionalRecovery": True,
        "pass": all(m["pass"] for r in reports.values() for m in r["models"].values()),
    }


def novelty():
    rows = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"][4:]
    more = signed.published()[0]["batch"]["sets"]
    return np.asarray([r["novel"] for r in rows + more], bool)


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(load(), second_labels(), novelty()))
