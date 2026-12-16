"""R765. Expected effect of a hypothetical source check on already logged targets."""

import numpy as np
import rtm_provenance_input as signal
import torch

delayed = signal.delayed


def risk(accuracy, old, ignore, r, truth, y):
    # The source label weights evaluation only. Neither candidate forecast sees it.
    if accuracy == 1:
        positive, negative = np.ones_like(r), np.zeros_like(r)
    else:
        a, b = accuracy, 1 - accuracy
        positive = a * r / (a * r + b * (1 - r))
        negative = b * r / (b * r + a * (1 - r))
    high = ignore + positive * (old - ignore)
    low = ignore + negative * (old - ignore)
    weight = np.where(truth, accuracy, 1 - accuracy)
    return weight * (high - y) ** 2 + (1 - weight) * (low - y) ** 2


def study():
    parts = []
    rows, train, test, labels, correct, fresh = signal.dataset(components=parts)
    assert len(parts) == 512
    truth = np.concatenate([labels, correct])
    actual = list(delayed.labels(train))
    for t in test:
        j, i = t["index"]
        run = signal.regime.RUNS[j // 16]
        signal.trial.select_fixture(run)
        scope = fresh["sealed"]["data"]["groups"][str(run)][j % 16]
        meta = scope["meta"]
        packet = fresh["outcomes"][meta["name"]][i]
        actual.append(signal.trial.verified_outcome(meta, scope["rows"][i], packet, fresh["seal"], scope["split"]))
    observed = np.array(actual)
    novel = np.array([s["novel"] for s in train + test])
    raw = np.array([m for _, m, _ in rows])
    r = np.array([p for _, _, p in rows])
    a, c = [torch.stack(v).numpy() for v in zip(*parts, strict=True)]
    np.testing.assert_allclose(c + r[:, None] * (a - c), raw, atol=1e-10, rtol=0)
    old, ignore = a[:, 1::2].sum(1), c[:, 1::2].sum(1)
    base = (raw[:, 1::2].sum(1) - observed) ** 2
    risks = {str(rate): risk(rate, old, ignore, r, truth, observed) for rate in (0.5, 0.8, 1.0)}
    np.testing.assert_allclose(risks["0.5"], base, atol=1e-10, rtol=0)
    reports = {}
    for name, ix in (("747", slice(0, 256)), ("756", slice(256, None))):
        reports[name] = {
            "brier": {k: float(v[ix].mean()) for k, v in risks.items()},
            "gain": {k: delayed.compare((base - v)[ix], novel[ix]) for k, v in risks.items()},
            "meanAbsoluteContrast": float(np.abs(old - ignore)[ix].mean()),
        }
    return {
        "run": 765,
        "observedTargets": 512,
        "sourceChecksExecuted": 0,
        "reports": reports,
        "advance": all(item["gain"]["0.8"]["pass"] for item in reports.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    signal.b.decoder.print_report(study())
