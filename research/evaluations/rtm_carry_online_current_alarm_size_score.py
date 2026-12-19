"""R2298–2299. Compare frozen alarms, the same writes linearized, and timing controls."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_size as study
import rtm_carry_online_current_deadline_inputs as inputs
import rtm_carry_online_current_random_stop as prior
import torch

model = study.model
prev = prior.prev
dev = prev.dev
trial = prev.trial
PATHS = {
    key: study.INPUT.with_name("rtm-autoresearch-" + name + ".npz")
    for key, name in (("0.8B", "2296-deadline-08"), ("2B", "2297-deadline-2b"))
}


def verified(path, backbone, lock, x):
    assert model.sha(path) == lock and model.sha(study.WEIGHTS) == study.LOCK
    with np.load(path) as f, np.load(study.WEIGHTS) as w:
        assert str(f["input"]) == study.SOURCE and str(f["weights"]) == study.LOCK
        assert str(f["backbone"]) == backbone and tuple(f["names"]) == study.NAMES
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        s = f["scores"]
        assert s.shape == (4, 384, 9, 3) and np.isfinite(s).all() and not s[1].any()
        h = f["mixed"]
        scale = float(f["scale"])
        assert abs(np.sqrt((h * h).sum((1, 2)).mean()) - scale) < 1e-12
        if backbone == "0.8B":
            assert float(w["scale"]) == scale
            with np.load(prev.fit.PATH) as original:
                np.testing.assert_allclose(
                    s[0], original["scores"][0, ..., :3], atol=1e-8, rtol=0
                )
        b = w["internal"][0] @ h[3] @ w["internal"][1].T / scale
        np.testing.assert_allclose(f["compact"], b, rtol=1e-12, atol=1e-12)
        simple = np.einsum("...i,ij,...j->...", x[..., 0, :], b, x[..., 1, :])
        np.testing.assert_allclose(simple, s[3], atol=1e-10, rtol=0)
        offset = np.log((x[..., 0, 5] + 1e-5) / (float(w["cut"]) + 1e-5))
        logits = offset + 2 * np.tanh(s)
        cuts = offset + 2 * np.tanh(simple)
        np.testing.assert_array_equal(logits[3] >= 0, cuts >= 0)
        return logits, {
            "lock": lock,
            "scale": scale,
            "deviation": float(abs(simple - s[3]).max()),
            "checks": f["checks"].tolist(),
            "times": f["seconds"].tolist(),
        }


def decisions(logits):
    fired = logits >= 0
    return np.where(fired.any(-1), fired.argmax(-1), 3)


def report(replay, locks):
    assert model.sha(study.INPUT) == study.SOURCE
    exported = inputs.export()
    with np.load(study.INPUT) as f:
        for k, v in exported.items():
            np.testing.assert_array_equal(v, f[k])
    x = exported["x"]
    steps, flips, _ = trial.verify(*replay)
    pred, choices, _, other, _ = prev.forecasts(replay, prior.LOCK)
    q = replay[1]
    review = trial.review
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    loss = (q[1:5] - y) ** 2
    direct = prev.matched.risk_of_randomized_stop(other, loss)
    draws = review.paired.draws()
    results = {}
    selected = []
    for (key, path), lock in zip(PATHS.items(), locks, strict=True):
        z, diagnostics = verified(path, key, lock, x)
        alarms = dict(zip(study.NAMES, decisions(z), strict=True))
        fp, j, audit = dev.select_all(q, steps, flips, alarms)
        if key == "0.8B":
            np.testing.assert_array_equal(j["internal"], choices["internal"])
        np.testing.assert_array_equal(j["relationOff"], choices["relationOff"])
        selected.append(j["internal"])
        for k in ("direct", "mlp", "ordinal"):
            fp[k] = pred[k]
            j[k] = choices[k]
        values, masks = review.previous.risks(np.stack([*fp.values(), replay[0]]))
        scores = dict(zip([*fp, "none"], values, strict=True))
        scores["matchedDirect"] = direct
        rows = {}
        for k, risk in scores.items():
            if k in ("internal", "none"):
                continue
            diff = risk - scores["internal"]
            row = {
                phase: trial.compare(diff, masks[phase], draws) for phase in dev.PHASES
            }
            if k == "matchedDirect":
                change = (
                    1
                    - np.take_along_axis(other, j["internal"][..., None], axis=-1)[
                        ..., 0
                    ]
                )
            else:
                change = j["internal"] != j[k]
                np.testing.assert_array_equal(fp["internal"][~change], fp[k][~change])
            row["changed"] = float((change @ dev.W).mean())
            row["histories"] = int((change > 0).any(-1).sum())
            rows[k] = row
        protect = {
            k: trial.compare(scores["none"] - scores["internal"], masks[k], draws)
            for k in dev.PROTECTED
        }
        checks = prev.gates(rows, protect)
        results[key] = {
            "diagnostics": diagnostics,
            "audit": audit,
            "brier": {k: float(v.mean()) for k, v in scores.items()},
            "gains": rows,
            "protected": protect,
            "checks": checks,
            "pass": all(checks.values()),
        }
    agreement = float(((selected[0] == selected[1]) @ dev.W).mean())
    return {
        "run": 2299,
        "input": study.SOURCE,
        "weights": study.LOCK,
        "draws": len(draws),
        "profiles": results,
        "agreement": agreement,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay(), sys.argv[1:])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
