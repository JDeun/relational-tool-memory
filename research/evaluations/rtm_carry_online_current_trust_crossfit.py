"""R2501–2505. Separate response baseline, stratum, and individual score gains."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_joint_score as joint
import torch

prev = joint.prev
study = joint.study
score = joint.score
train = joint.train
SOURCE = "18c4c457f62a3d2399905ae01346847a66227c431365652f950c67ddd199d05b"
REF = "35f256c316a41a02c73a4baa626785142bf4ee6ca36ccfe12e02f2707c363a75"
KINDS = ("internal", "direct", "mlp6", "mlp64", "mixed", "permuted")
STAGES = ("off", "global", "stratum", "individual")


def crossfit(v, group, w):
    # Exclude the complete panel, including every paired transmission path.
    panel = np.arange(len(group)) // (len(group) // 3)
    assert len(group) % 3 == 0 and w.shape == (group.shape[1],)
    weight = np.broadcast_to(w, group.shape)
    common, local = np.empty_like(v), np.empty_like(v)
    missing = np.zeros_like(group, bool)
    for a in range(3):
        test = panel == a
        train_mask = ~test
        mean = np.average(
            v[train_mask].reshape(-1, 4), axis=0, weights=weight[train_mask].ravel()
        )
        common[test] = mean
        for i in np.unique(group[test]):
            idx = group == i
            src = idx & train_mask[:, None]
            dst = idx & test[:, None]
            if not src.any():
                missing[dst] = True
                local[dst] = mean
            else:
                local[dst] = np.average(v[src], weights=weight[src], axis=0)
    return common, local, missing


def path(v, t, features, active):
    coef = t[0] + v @ t[1:]
    return np.where(
        active, 1 / (1 + np.exp(-(features * coef[..., None, :]).sum(-1))), 0.0
    )


def evaluate(inputs, ctx, stop, raw, theta, k, expected):
    x, _, active, b, f = inputs
    idx = (*np.indices(stop.shape), stop)
    with np.load(train.data.PATH) as d:
        wrong = d["test_x"][idx][..., 1, 3].astype(int)
    group = stop * 2 + wrong
    features = prev.fit.features(x, f - b, True)
    v = np.tanh(raw[k][idx])
    glob, local, missing = crossfit(v, group, train.W)
    values = np.stack(
        [
            path(u, theta[k], features, active)
            for u in (np.zeros_like(v), glob, local, v)
        ]
    )
    pred = b + values * (f - b)
    np.testing.assert_allclose(pred[-1], expected, atol=1e-13, rtol=0)
    count, err = score.trial.prefix.audit(np.moveaxis(values, 0, -1), ctx[1], ctx[2])
    assert count > 0 and err < 1e-10
    weight = (abs(f - b) > 1e-12) * train.W[None, :, None]

    def means(a):
        return ((a * weight).sum((1, 2, 3)) / weight.sum()).tolist()

    loss, masks = score.trial.review.previous.risks(pred)
    diagnostics = {
        "prefixes": count,
        "error": err,
        "missing": int(missing.sum()),
        "meanWeights": means(values),
        "meanAbsChange": means(abs(np.diff(values, axis=0))),
        "brier": loss.mean((1, 2, 3)).tolist(),
    }
    return loss, masks, diagnostics


def report(replay):
    raw, theta, weights, _ = joint.verify(SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2494-joint.json")
    assert joint.fit.model.sha(ref_path) == REF
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    profiles = {}
    rows = {}
    draws = []
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        data = prev.inputs(replay, ctx, stop)
        forecasts, _, _ = joint.outputs(replay, ctx, stop, raw, theta, weights)
        profiles[name] = {}
        effects = {}
        for k in KINDS:
            loss, masks, diag = evaluate(data, ctx, stop, raw, theta, k, forecasts[k])
            np.testing.assert_allclose(
                diag["brier"][-1], ref["profiles"][name]["brier"][k], rtol=0, atol=1e-13
            )
            profiles[name][k] = diag
            for phase in score.TARGET:
                mask = masks[phase]
                gain = (loss[0] - loss[-1])[mask].mean()
                parts = -np.diff(loss[:, mask], axis=0).mean(1)
                np.testing.assert_allclose(parts.sum(), gain, rtol=0, atol=1e-13)
                if k == "internal":
                    target = ref["rows"][f"{name}/relationOff/{phase}"]["mean"]
                    np.testing.assert_allclose(gain, target, rtol=0, atol=1e-13)
                diag[phase] = {"components": parts.tolist(), "total": float(gain)}
            effects[k] = loss[2] - loss[3]
        effects.update(
            {"internal-" + k: effects["internal"] - effects[k] for k in KINDS[1:]}
        )
        for k, delta in effects.items():
            for phase in score.TARGET:
                row, boot = study.contrast(delta, masks[phase], ctx[-1])
                rows[f"{name}/{k}/{phase}"] = row
                draws.append(boot)
    assert len(rows) == 44 and len(ctx[-1]) == 20000
    critical, lower = study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(draws)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2505,
        "source": SOURCE,
        "reference": REF,
        "stages": STAGES,
        "critical": critical,
        "profiles": profiles,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
