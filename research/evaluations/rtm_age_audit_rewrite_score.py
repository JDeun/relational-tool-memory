"""R1542. Compare all arms under the same corrupted record per domain."""

import argparse

import numpy as np
import rtm_age_audit_rewrite as audit
import rtm_age_audit_write_score as study
import torch

seal = study.seal


def paired(delta):
    # [domains, histories, times, flag], with flag 1 meaning the wrong bit.
    assert delta.ndim == 4 and delta.shape[-1] == 2 and np.isfinite(delta).all()
    correct, inverted = delta.mean(2).transpose(2, 0, 1)
    d = inverted - correct
    n = d.shape[1]
    at = d.argmin(1)
    change = d.min(1)
    baseline = correct.mean(1)
    avg = baseline + d.mean(1) / n
    low = baseline + np.minimum(0, change) / n
    assert low.mean() <= min(baseline.mean(), avg.mean()) + 1e-14
    return {
        "normal": float(baseline.mean()),
        "random": float(avg.mean()),
        "worst": float(low.mean()),
        "index": np.where(change < 0, at, -1).tolist(),
        "domainWorst": low.tolist(),
        "pass": bool(min(baseline.mean(), avg.mean()) >= 0.0005 and low.mean() >= 0),
    }


def run(lock):
    wrong = study.read(audit.PATH, lock)
    doc = study.read(study.study.PATH, wrong["parent"])
    items, _, ref, saved, labels = study.score.verify(False)
    assert wrong["source"] == doc["source"] == ref["commitment"]
    valid = np.array([e["matched"] for e in items], bool)
    good = {k: np.asarray(v)[valid] for k, v in doc["predictions"].items()}
    good["disabled"] = study.verify(doc, items, saved)[valid]
    good["reassess"] = np.array([e["predictions"]["reassess"] for e in items])[valid]
    assert good.keys() == wrong["predictions"].keys()
    assert wrong["steps"] == [c["step"] for e in items for c in e["choices"]]
    y = np.stack([v[0] for v in labels])[valid]
    pre = np.arange(64)[None, :] < np.array(wrong["steps"])[:, None]
    losses = {}
    for k, p in good.items():
        q = np.array(wrong["predictions"][k])
        np.testing.assert_allclose(p[pre], q[pre], rtol=0, atol=1e-10)
        assert p.shape == q.shape == y.shape == (128, 64)
        losses[k] = np.stack([(p - y) ** 2, (q - y) ** 2], -1).reshape(8, 16, 64, 2)
    main = losses.pop("internal")
    panels = {
        name: {k: paired((v - main)[sl]) for k, v in losses.items()}
        for name, sl in (("usual", slice(4)), ("shifted", slice(4, 8)))
    }
    return {
        "run": 1542,
        "newTargets": 0,
        "parent": wrong["parent"],
        "forecasts": lock,
        "panels": panels,
        "pass": all(rec["pass"] for p in panels.values() for rec in p.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))
