"""R2838–2840. Compare full internal response to matched two-point slopes."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_response_write_slopes as read
import torch

study = read.study
prior = study.prior
fit = read.fit
score = study.score
SOURCE = "877908a67f83ea66746ed4ee3139ead0fbcdbdb0fa551431cc0e6f7073af0cfa"
SLOPES = ("wide", "local")
DIRECT = ("direct", "mixed", "mlp6", "mlp64", "scalar")


def limits(p, q):
    return abs(p - q) * np.maximum(p + q, 2 - p - q)


def slope(raw, step):
    assert step > 0
    u = np.tanh(raw)
    return (u[..., 0, :] - u[..., 1, :]) / (2 * step)


def verify(lock):
    assert fit.model.sha(read.PATH) == lock
    with np.load(read.PATH) as f, np.load(fit.PATH) as base:
        assert str(f["source"]) == read.LOCK and tuple(f["names"]) == tuple(
            read.METHODS
        )
        np.testing.assert_array_equal(f["steps"], list(read.METHODS.values()))
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (3, 6) and abs(f["checks"]).max() < 1e-8
        values = f["scores"]
        assert values.shape == (3, 384, 9, 4, 2, 4) and np.isfinite(values).all()
        np.testing.assert_allclose(values[0], base["scores"][0], atol=1e-10, rtol=0)
    return {
        k: slope(v, read.METHODS[k]) for k, v in zip(SLOPES, values[1:], strict=True)
    }


def predictions(replay, ctx, stop, common, weights, slopes):
    prev, _ = study.predictions(replay, ctx, stop, common, weights)
    fixed, signals, live = weights
    idx = (*np.indices(stop.shape), stop)
    b, f = prev["none"], prev["full"]
    columns = prior.study.policy.baseline.prev.inputs(replay, ctx, stop)[0]
    _, x, _ = fit.base.prior.features(columns, b, f, common[1][idx], common[2][idx])
    pred = {
        "internal": prev["internal"],
        "full": f,
        "external": np.mean([prev[k] for k in DIRECT], axis=0),
    }
    e = signals["scalar"][0][idx]
    for k, v in slopes.items():
        z = e * v[idx]
        a = fit.gate(
            *(
                torch.from_numpy(u)
                for u in (x, fixed, z, signals["internal"][1], live[idx])
            )
        ).numpy()
        pred[k] = prior.prediction(a, b, f)
        off = ~live[idx]
        np.testing.assert_array_equal(pred[k][off], pred["internal"][off])
    count, err = score.trial.prefix.audit(
        np.stack(list(pred.values()), -1), ctx[1], ctx[2]
    )
    assert count > 0 and err < 1e-10
    return pred, {"prefixes": count, "error": err}


def report(replay, lock):
    ref = prior.study.policy.reference("2834-response-write", SOURCE)
    evidence = prior.study.policy.reference("2824-evidence", ref["source"])
    _, _, ctx, common = prior.inputs(replay, evidence["evidence"])
    weights = study.verify(read.LOCK)
    slopes = verify(lock)
    early = ctx[4]["internal"]
    rows, draws, profiles = {}, [], {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = predictions(replay, ctx, stop, common, weights, slopes)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        assert (
            abs(risk["internal"].mean() - ref["profiles"][name]["brier"]["internal"])
            < 1e-13
        )
        profiles[name] = {
            "brier": {k: float(v.mean()) for k, v in risk.items()},
            "audit": audit,
        }
        for k in (*SLOPES, "external", "full"):
            diff = risk[k] - risk["internal"]
            bound = prior.old.crossed.average_paths(limits(pred["internal"], pred[k]))
            move = prior.old.crossed.average_paths(abs(pred[k] - pred["internal"]))
            assert (abs(diff) <= bound + 1e-13).all()
            for phase in score.TARGET:
                mask = masks[phase]
                row, draw = prior.study.policy.gate.cal.study.contrast(
                    diff, mask, ctx[-1]
                )
                ident = f"{name}/{k}/{phase}"
                if k == "full":
                    assert abs(row["mean"] - ref["rows"][ident]["mean"]) < 1e-13
                rows[ident] = {
                    **row,
                    "upperAbs": float(bound[mask].mean()),
                    "movement": float(move[mask].mean()),
                }
                draws.append(draw)
    assert len(rows) == len(draws) == 16 and all(len(d) == 20000 for d in draws)
    critical = prior.old.crossed.intervals(rows, draws)
    return {
        "run": 2840,
        "source": SOURCE,
        "slopes": lock,
        "profiles": profiles,
        "rows": rows,
        "critical": critical,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        output = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
