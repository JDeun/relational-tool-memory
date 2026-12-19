"""R1176–78. Score locked forecast moments under intact and swapped recall."""

import argparse

import numpy as np
import rtm_link_recall as trial
import torch

test = trial.test
LOCK = "b104da1297764f21faf9a21af1349936879753cfe88a4694324616d240507345"


def read(m, lock):
    doc = test.b.fresh.read(trial.path(m))
    assert test.digest(doc) == lock
    new, rows = trial.generate(m)
    assert new == doc
    return rows


def squared(pred, target):
    a, b = pred
    loss = (b - 2 * target * a + target**2).mean(1)
    assert loss.min() >= -1e-12
    return loss


def summarize(rows):
    assert len(rows) == 128
    result = {}
    for method in rows[0]:
        metrics = {
            k: np.array([r[method][k] for r in rows]).reshape(32, 4).mean(1)
            for k in rows[0][method]
        }
        result[method] = {
            "mean": {k: float(a.mean()) for k, a in metrics.items()},
            "orders": {k: a.tolist() for k, a in metrics.items()},
        }
    return result


def gate(method, controls, data, soft):
    def values(k):
        return np.asarray(data[k]["orders"]["equal"])

    diffs = {}
    for k in controls:
        d = values(k) - values(method)
        diffs[k] = {"gain": float(d.mean()), "wins": int((d > 1e-12).sum())}
    harm = data[method]["mean"]["clean"] - data["keep"]["mean"]["clean"]
    good = all(d["gain"] >= 0.0005 and d["wins"] >= 24 for d in diffs.values())
    return {
        "method": method,
        "controls": diffs,
        "harm": harm,
        "pass": good and (not soft or harm <= 0.00005),
    }


def report(m=None, lock=None):
    assert bool(m) == bool(lock)
    base = read(None, LOCK)
    if m:
        extra = read(m, lock)
        for (meta, rows, choices, p), (meta2, more, checks, q) in zip(
            base, extra, strict=True
        ):
            for k in ("seed", "ids"):
                assert meta[k] == meta2[k]
            np.testing.assert_array_equal(p, q)
            rows.update(more)
            choices.update(checks)
    inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].reshape(-1, 64)[:, -1] for k in ("pairs", "mixed")])
    assert y.shape == (192,)
    panels = {"pairs": [], "mixed": []}
    for meta, rows, choices, p in base:
        ids = np.array(meta["ids"])
        assert np.all(ids < 128) or np.all(ids >= 128)
        rec = {}
        for name, pred in rows.items():
            loss = squared(pred, y[ids])
            dist = squared(pred, p)
            normal = float(loss[0])
            swap = float(loss[1:].mean())
            item = {
                "clean": normal,
                "swap": swap,
                "equal": 0.5 * (normal + swap),
                "driftClean": float(dist[0]),
                "driftSwap": float(dist[1:].mean()),
            }
            if name in choices:
                item["hit"] = float((choices[name][1:] * trial.swap.MASK).sum(1).mean())
                assert abs(dist[0]) < 1e-12
            rec[name] = item
        np.testing.assert_allclose(
            rec["uniform"]["driftSwap"],
            0.875 * rec["keep"]["driftSwap"],
            rtol=0,
            atol=1e-13,
        )
        panels["pairs" if ids[0] < 128 else "mixed"].append(rec)
    results = {}
    hard = ["keep", "codebook_hit", "no_bit"]
    soft = hard + ["codebook_value"]
    for k, rows in panels.items():
        data = summarize(rows)
        gates = {
            "hard": gate("codebook_value", hard, data, False),
            "soft": gate("codebook_soft", soft, data, True),
        }
        if m:
            direct = sorted(n for n in data if not n.startswith(m + "_"))
            for suffix in ("value", "soft"):
                gates[m + "_" + suffix] = gate(
                    m + "_" + suffix, direct, data, suffix == "soft"
                )
        results[k] = {"policies": data, "gates": gates}
    return {
        "run": 1178 if m else 1176,
        "model": m,
        "direct": LOCK,
        "internal": lock,
        "newTargets": 0,
        "uniqueAvailableTargets": 192,
        "orders": 32,
        "swaps": 30720,
        "pass": {
            key: all(t["gates"][key]["pass"] for t in results.values())
            for key in results["pairs"]["gates"]
        },
        **results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    parser.add_argument("--digest")
    args = parser.parse_args()
    test.b.decoder.print_report(report(args.model, args.digest))
