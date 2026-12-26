"""R2061. Estimate how flipping only the latest delivery changes retention gains."""

import json
import sys

import numpy as np
import rtm_carry_transfer_expire_trial as study
import rtm_carry_transfer_twins as twins
import torch

LOCK = "48c7ba97399abd82dc832ff4083adc7a4d174d9483467a13b308fd74a59db91a"
model = twins.model
seal = study.seal


def effect(h, v, draws):
    assert h.shape == v.shape and draws.shape[1] == 128
    count = np.bincount(h, minlength=128)
    sums = np.bincount(h, v, minlength=128)
    den = draws @ count
    samples = (draws @ sums)[den > 0] / den[den > 0]
    return {
        "mean": float(v.mean()),
        "bounds": np.quantile(samples, [0.025, 0.975]).tolist(),
        "valid": len(samples),
    }


def contrast(pred, y, table, draws, offset):
    h, t, _, _, normal, flipped, _, first = table.T
    assert len(h) > 0 and np.all(h // 128 == offset // 128)
    np.testing.assert_allclose(
        pred[:, h, normal, first], pred[:, h, flipped, first], atol=1e-10, rtol=0
    )

    def gain(j):
        keep, off = pred[:, h, j, t]
        return (off - y[h, t]) ** 2 - (keep - y[h, t]) ** 2

    a, b = gain(normal), gain(flipped)
    return {
        "histories": len(np.unique(h)),
        "pairs": len(h),
        "requests": len(np.unique(table[:, :2], axis=0)),
        "delivered": effect(h - offset, a, draws),
        "flipped": effect(h - offset, b, draws),
        "difference": effect(h - offset, a - b, draws),
    }


def report(lock):
    assert seal.sha(twins.PATH) == LOCK and seal.sha(model.PATH) == lock
    data = twins.prepare()
    with np.load(twins.PATH, allow_pickle=False) as f:
        for k, v in data.items():
            np.testing.assert_array_equal(v, f[k])
    with np.load(model.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["names"]) == model.NAMES and tuple(f["sizes"]) == model.basis.SIZES
        )
        assert model.NAMES[1:3] == ("always", "erase")
        pred = f["forecast"][:, 1:3]
    prior = seal.SEAL.with_name("rtm-autoresearch-2048-surrogate-transfer.json")
    assert seal.sha(prior) == study.OLD
    ref = json.loads(prior.read_text())
    archive = study.previous.panel.b.fresh.read(study.previous.panel.PATH)
    assert (
        ref["seal"] == study.KEY
        and seal.sha(study.previous.panel.PATH)
        == "d0ff3f2ec68c6a1668f16cf3c813114f6b2462f1b14fd07709909ba0edbc8e99"
    )
    rows = []
    for item in archive["entries"]:
        v = item["version"]
        assert seal.sha(seal.target(v)) == ref["sources"][str(v)]["sha256"]
        arc = study.previous.panel.b.fresh.read(seal.target(v))
        rows.append(study.previous.decode(item, arc, study.KEY)[0])
    y = np.concatenate(rows)
    table = data["pairs"]
    results = {}
    for j, panel in enumerate(("usual", "shifted")):
        draws = study.previous.old.draws(seal.SEEDS[j])
        sub = table[table[:, 0] // 128 == j]
        results[panel] = {
            k: contrast(p, y, sub, draws, 128 * j)
            for k, p in zip(model.basis.SIZES, pred, strict=True)
        }
    main = [r["large"]["difference"] for r in results.values()]
    return {
        "run": 2061,
        "pairs": LOCK,
        "predictions": lock,
        "development": True,
        "newTargets": 0,
        "rows": results,
        "predictionMet": all(r["mean"] > 0 for r in main),
        "support": all(r["bounds"][0] > 0 for r in main),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
