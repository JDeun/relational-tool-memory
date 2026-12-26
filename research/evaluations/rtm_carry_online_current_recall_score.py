"""R2379–2381. Choose which previous record to verify, holding the time fixed."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_fallback as test
import rtm_carry_online_current_recall as memory
import torch

trial, dev, prev = test.trial, test.dev, test.prev
LOCK = "84007e546950fa314ec382f6791d64ebaaab7618a1744a21817bec7d4eeb2bf4"
REF = "0efd6fb09a5eb2d2829c42f8e738f37014ac3e16d0b61d5939d3b09d3d9b1204"


def latest_max(scores, stop):
    assert scores.shape == (*stop.shape, 4) and np.isfinite(scores).all()
    assert (stop >= 0).all() and (stop < 4).all()
    valid = np.where(np.arange(4) <= stop[..., None], scores, -np.inf)
    return 3 - valid[..., ::-1].argmax(-1)


def choices(grid, stop, adjust):
    h, p = np.indices(stop.shape)
    current = grid[h, p, stop]
    risk = current[..., 0]
    at_receipt = grid[..., np.arange(4), np.arange(4), 0]
    out = {
        "latest": stop,
        "first": np.zeros_like(stop),
        "receipt": latest_max(at_receipt, stop),
        "updated": latest_max(risk, stop),
        "information": latest_max(current[..., 3], stop),
    }
    for k, a in adjust.items():
        out[k] = latest_max(np.log(risk + 1e-5) + a, stop)
    return out


def evaluate(replay, ctx, grid, stop, adjust):
    base, q = replay[:2]
    steps, flips = ctx[1:3]
    chosen = choices(grid, stop, adjust)
    forecasts = {}
    audits = {}
    for k, j in chosen.items():
        prediction, when = memory.apply(base, q, steps, stop, j)
        visible = np.where(np.arange(64) >= when[..., None], j[..., None] + 1, 0)
        check = np.stack([visible, prediction], -1)
        count, err = trial.prefix.audit(check, steps, flips)
        assert count > 0 and err < 1e-10
        forecasts[k] = prediction
        audits[k] = {
            "prefixes": count,
            "maxError": err,
            "earlier": float(((j < stop) @ test.W).mean()),
            "positions": ((np.eye(4)[j].transpose(0, 2, 1) @ test.W).mean(0)).tolist(),
        }
    risks, masks = trial.review.previous.risks(np.stack([*forecasts.values(), base]))
    scores = dict(zip([*forecasts, "none"], risks, strict=True))

    def compare(diff):
        return {
            phase: trial.compare(diff, masks[phase], ctx[-1]) for phase in dev.PHASES
        }

    rows = {}
    for k, j in chosen.items():
        if k == "internal":
            continue
        change = chosen["internal"] != j
        np.testing.assert_array_equal(
            forecasts[k][~change], forecasts["internal"][~change]
        )
        row = compare(scores[k] - scores["internal"])
        row["changed"] = float((change @ test.W).mean())
        row["histories"] = int(change.any(-1).sum())
        rows[k] = row
    protect = {
        k: trial.compare(scores["none"] - scores["internal"], masks[k], ctx[-1])
        for k in dev.PROTECTED
    }
    checks = prev.gates(
        {("relationOff" if k == "updated" else k): v for k, v in rows.items()}, protect
    )
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "brier": {k: float(v.mean()) for k, v in scores.items()},
        "gains": rows,
        "protected": protect,
        "audit": audits,
        "updateOverLatest": compare(scores["latest"] - scores["updated"]),
        "updateOverReceipt": compare(scores["receipt"] - scores["updated"]),
    }


def report(replay):
    assert memory.model.sha(memory.PATH) == LOCK
    ctx = test.prepare(replay)
    with np.load(memory.PATH) as f:
        np.testing.assert_array_equal(ctx[1], f["steps"])
        np.testing.assert_array_equal(ctx[2], f["flips"])
        assert (
            str(f["source"]) == memory.mix.LOCK and str(f["mixture"]) == memory.old.LOCK
        )
        assert f["errors"].max() < 1e-12
        grid = f["grid"]
        assert grid.shape == (384, 9, 4, 4, 4) and np.isfinite(grid).all()
    fit = prev.fit
    _, logits = fit.anchor.run.validate(test.old.prior.LOCK, **fit.OPTIONS)
    raw = dict(zip(test.old.prior.NAMES, logits[..., :4], strict=True))
    with np.load(fit.PATH) as f:
        adjust = {
            k: 2 * np.tanh(f["scores"][i, ..., :4])
            for i, k in enumerate(fit.fit.NAMES[:3])
        }
    for k, a in adjust.items():
        np.testing.assert_allclose(a, raw[k] - raw["relationOff"], atol=1e-13, rtol=0)
    early = ctx[4]["internal"]
    fixed = np.full_like(early, 3)
    profiles = {
        k: evaluate(replay, ctx, grid, stop, adjust)
        for k, stop in (("alarm", early), ("fourth", fixed))
    }
    ref = memory.PATH.with_name("rtm-autoresearch-2375-rule.json")
    assert memory.model.sha(ref) == REF
    orig = json.loads(ref.read_text())["profiles"]["0.8B"]["brier"]
    assert abs(profiles["alarm"]["brier"]["latest"] - orig["internal"]) < 1e-13
    avg = trial.review.previous.risks(replay[1][4:5])[0].mean()
    assert abs(profiles["fourth"]["brier"]["latest"] - avg) < 1e-13
    return {
        "run": 2381,
        "reference": REF,
        "source": LOCK,
        "weights": test.old.prior.LOCK,
        "draws": len(ctx[-1]),
        "profiles": profiles,
        "pass": all(v["pass"] for v in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
