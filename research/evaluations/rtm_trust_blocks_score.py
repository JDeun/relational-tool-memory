"""R1232–33. Score recurring trust updates and common-observation upper bounds."""

import argparse
import json

import numpy as np
import rtm_trust_blocks as study
import torch

b, root, plan, digest = study.b, study.root, study.plan, study.digest
base, past = study.surf.baseline, study.study.past
earlier = base.earlier
LOCK = "ae86235385f5f6880f07982c14d297c075d21a2a80b21f0ebd2b621d5ce2b3e3"


def curve(part, expire):
    a = np.array(part["mass"]).sum(2)
    if expire:
        i = part["stop"]
        a[i:] = a[i:].sum(1, keepdims=True) * 0.5
    return a


def envelope(data, y, old, radius, expire):
    result = {}
    total = np.zeros((64, 6))
    for j, cut in enumerate(study.CUTS):
        same = np.asarray(old["firstDifference"]["active"]) >= cut
        targets = y[:, cut : cut + 16]
        paths = [
            [{"curve": curve(row[j], expire), "ranges": [[-16.0, 16.0]]}]
            for row in data
        ]
        opt = study.study.limit.evaluate
        gains = np.empty_like(total)
        for i in range(64):
            ix = slice(i * 2, i * 2 + 2)
            if same[i]:
                values = opt(paths[ix], targets[ix], 16 * radius)
            else:
                values = np.mean(
                    [
                        opt([p], [t], 16 * radius)
                        for p, t in zip(paths[ix], targets[ix], strict=True)
                    ],
                    axis=0,
                )
            gains[i] = values[0] - values
            assert values[-1] == 0
        total += gains
        result[str(cut)] = {
            "tied": int(same.sum()),
            "upper": float(gains[:, 1].mean()),
            "grid": float(gains[:, 3].mean()),
        }
    return {
        "cuts": result,
        "upper": float(total[:, 1].mean()),
        "grid": float(total[:, 3].mean()),
        "byPair": total[:, [1, 3]].tolist(),
    }


def path(model):
    return root / f"rtm-autoresearch-1233-{model}-blocks.json.gz"


def internal(model, key):
    doc = b.fresh.read(study.PATH)
    assert digest(doc) == LOCK
    old, _ = study.study.inputs()
    aligned = base.link(model, key)
    return {
        "run": 1233,
        "model": model,
        "parent": key,
        "source": LOCK,
        "forecasts": study.forecasts(doc["data"], aligned, old),
    }


def metrics_for(joint, y, phase):
    p = joint[:, :, :, 1].sum(2)
    c, f = joint[:, :, 1:3].sum(3).transpose(2, 0, 1)
    r = np.divide(c, c + f, out=np.full_like(c, 0.5), where=c + f > 0)
    return earlier.measures(p, r, y, phase)


def report(model=None, key=None, locked=None):
    doc = b.fresh.read(study.PATH)
    assert digest(doc) == LOCK
    old, _ = study.study.inputs()
    aligned = base.link(None, study.surf.DIRECT)
    assert doc["forecasts"] == study.forecasts(doc["data"], aligned, old)
    forecasts = dict(doc["forecasts"])
    if model:
        extra = b.fresh.read(path(model))
        assert digest(extra) == locked and extra == internal(model, key)
        forecasts.update(extra["forecasts"])
    utility = past.link(None, study.study.DIRECT)
    more = b.fresh.read(earlier.prior.PATH)
    ref = json.loads((root / "rtm-autoresearch-1209-predictive.json").read_bytes())
    assert digest(old) == earlier.prev.LOCK and digest(more) == ref["forecasts"]
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    controls = {}
    for name, rec in ref["arms"].items():
        data = more if name in earlier.prior.NAMES else old
        x = np.array([v[name]["joint"] for v in data["paths"]])
        loss = (x[:, :, :, 1].sum(2) - y) ** 2
        assert abs(loss.mean() - rec["tool"]) < 1e-12
        controls[name] = loss

    original = np.asarray([row["active"]["joint"] for row in old["paths"]])
    baseline, stats = metrics_for(original, y, phase)
    np.testing.assert_array_equal(baseline, controls["active"])
    for source in (aligned, utility):
        for tag, paths in source["paths"].items():
            metric, cut = tag.split("_")
            if metric != "active":
                continue
            cut = int(cut)
            for name in source["signals"]:
                for branch in "BCD":
                    value = baseline.copy()
                    p = np.asarray([row[name][branch]["p"] for row in paths])
                    value[:, cut:] = (p - y[:, cut:]) ** 2
                    controls[f"{name}_{cut}_{branch}"] = value
    outcomes = {k: metrics_for(np.asarray(v), y, phase) for k, v in forecasts.items()}
    controls.update({k: outcomes[k][0] for k in doc["forecasts"]})
    results = {}
    compare = earlier.prev.study.compare
    for k, (cost, metrics) in outcomes.items():
        refs = {name: l for name, l in controls.items() if k != name}
        strongest = min(refs, key=lambda key: refs[key].mean())
        checks = {name: compare(ref - cost, True) for name, ref in refs.items()}
        diag = {
            key: stats[key] - metrics[key] for key in ("cause", "fault", "returned")
        }
        results[k] = {
            "scores": metrics,
            "vsZero": diag,
            "best": strongest,
            "vs": checks,
            "contribution": (
                (baseline - cost).reshape(128, 4, 16).mean((0, 2)) / 4
            ).tolist(),
            "pass": all(v["pass"] for v in checks.values()) and min(diag.values()) >= 0,
        }
    primary = (model or "time_bilinear") + "_block"
    caps = (
        {}
        if model
        else {
            k: {
                str(t): envelope(doc["data"], y, old, t, k == "until_check")
                for t in (0.1, 1.0)
            }
            for k in ("block", "until_check")
        }
    )
    return {
        "run": 1233 if model else 1232,
        "source": LOCK,
        "model": model,
        "internal": key,
        "locked": locked,
        "pairs": 64,
        "newTargets": 0,
        "envelope": caps,
        "results": results,
        "primary": primary,
        "pass": results[primary]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=base.trial.internal.MODELS)
    parser.add_argument("--internal")
    parser.add_argument("--locked")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.internal) and (args.model or not args.locked)
    if args.model and not args.locked:
        out = path(args.model)
        assert not out.exists()
        doc = internal(args.model, args.internal)
        b.fresh.write(out, doc)
        print(digest(doc))
    else:
        b.decoder.print_report(report(args.model, args.internal, args.locked))
