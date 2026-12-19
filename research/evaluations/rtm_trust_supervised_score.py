"""R1202–04. Information available to paired histories and return-aware trust."""

import json

import numpy as np
import rtm_trust_supervised as train
import torch

before, study, root, b = train.before, train.study, train.root, train.b
LOCK = "b6b60d5ecff2e5ccb6a546101caad37aba69bd471821c34c09b939e84fbf5eec"


def windows(phase, visible):
    active = np.isin(phase, [1, 2])
    returned = phase >= 3
    age = np.cumsum(returned.reshape(-1, 64), axis=1).ravel()
    windows = {
        "before": phase == 0,
        "early": returned & (age <= 4),
        "late": returned & (age > 4),
    }
    if visible is None:
        windows["active"] = active
    else:
        windows.update(hidden=active & ~visible, revealed=active & visible)
    assert np.all(np.stack(list(windows.values())).sum(0) == 1)
    return windows


def partition(mass, y, phase, seen, allrows):
    p, d, r, _ = mass.T
    active = np.isin(phase, [1, 2])
    gold = (phase == 1).astype(float)
    cuts = windows(phase, seen)
    base = (p - y) ** 2
    out = {}
    for k, (q, w) in allrows.items():
        diff = base - (q - y) ** 2
        row = {}
        for j, mask in cuts.items():
            if not mask.any():
                continue
            row[j] = {
                "n": int(mask.sum()),
                "contribution": float(diff[mask].sum() / len(diff)),
                "mean": float(diff[mask].mean()),
                "movement": float(abs(q[mask] - p[mask]).mean()),
            }
        assert abs(sum(v["contribution"] for v in row.values()) - diff.mean()) < 1e-12
        out[k] = row
    result = {"windows": out}
    if seen is not None:
        hidden = cuts["hidden"]

        def split(v):
            return np.moveaxis(v.reshape(64, 2, 64), 1, 0)

        a, c = split(hidden)
        np.testing.assert_array_equal(a, c)
        u, v = split(gold)
        assert np.all((u + v)[a] == 1)
        floor = 0.25 * hidden.sum() / active.sum()
        scores = {}
        for k, (_, w) in allrows.items():
            l, h = split(w)
            np.testing.assert_allclose(l[a], h[a], rtol=0, atol=1e-12)
            loss = ((gold - w) ** 2)[active].mean()
            hiddenExcess = float(((w[hidden] - 0.5) ** 2).sum() / active.sum())
            revealed = float(
                ((w[cuts["revealed"]] - gold[cuts["revealed"]]) ** 2).sum()
                / active.sum()
            )
            assert abs(loss - floor - hiddenExcess - revealed) < 1e-12
            scores[k] = {
                "total": float(loss),
                "hiddenExcess": hiddenExcess,
                "revealed": revealed,
            }

        def value(mask):
            step = np.where(mask, d * (gold - r), 0.0)
            return float((base - (p + step - y) ** 2).mean())

        result.update(
            floor=float(floor),
            scores=scores,
            oracle=value(active),
            after=value(cuts["revealed"]),
            fraction=value(cuts["revealed"]) / value(active),
        )
    return result


def report():
    raw = b.fresh.read(train.PATH)
    assert study.digest(raw) == LOCK and raw == train.prepare()
    earlier = b.fresh.read(study.PATH)
    assert study.digest(earlier) == before.LOCK
    ref = json.loads((root / "rtm-autoresearch-1055-direct.json").read_bytes())
    assert ref["forecasts"] == before.prev.FROZEN
    _, inputs, values = before.prev.controls()
    _, z = study.encode(study.source()["held"]["x"])
    out = {}
    for name, idx in (("pairs", slice(None, 8192)), ("mixed", slice(8192, None))):
        v, y, phase = inputs[name]
        controls = {k: t.ravel() for k, t in (v | values[name]).items()}
        assert {
            k: float(((t - y.ravel()) ** 2).mean()) for k, t in controls.items()
        } == ref["tool"][name]["brier"]

        def pred(rec, sl=idx):
            return tuple(np.asarray(rec[j])[sl] for j in ("tool", "weight"))

        prior = {k: pred(t) for k, t in earlier["outputs"].items()}
        controls.update(
            {k: t[0] for k, t in prior.items() if k not in study.old.MODELS}
        )
        fresh = {k: pred(t) for k, t in raw["outputs"].items()}
        renamed = {
            k.removeprefix("gated_")
            if k.removeprefix("gated_") in study.old.MODELS
            else k: v
            for k, v in fresh.items()
        }
        panel = before.panel(name, z[idx], renamed, controls, y.ravel(), phase.ravel())
        for model in study.old.MODELS:
            panel["methods"]["gated_" + model] = panel["methods"].pop(model)
        seen = None
        if name == "pairs":
            _, vis = before.prev.score.pairs.cal.reuse.paired.gap.visibility(phase)
            seen = np.broadcast_to(vis[..., None, :], phase.shape).ravel()
        allrows = {"base": pred(earlier["base"]), **prior, **fresh}
        panel["diagnostic"] = partition(z[idx], y.ravel(), phase.ravel(), seen, allrows)
        out[name] = panel
    return {
        "run": [1202, 1203, 1204],
        "forecasts": LOCK,
        "prior": before.LOCK,
        "newTargets": 0,
        **out,
        "passed": {
            k: all(v["methods"][k]["pass"] for v in out.values())
            for k in ("cause_norm_gate", "gated_olmo-1b")
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
