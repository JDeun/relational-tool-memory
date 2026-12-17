"""R1612. Exact two-factor attribution of paired Brier differences."""

import json

import numpy as np
import rtm_carry_split as study
import torch

LOCK = "774737c003856279126d220a20a9c2657252e8978da190d757c771ad1c6c463a"
OLD = "b20dd30cf5ad25396e74a3f30f968a5624310f9f0ebe9b9e275336d0ecfdadd0"
b, paired = study.b, study.earlier.score.paired


def split(loss, i, j):
    a, both = loss[i, i], loss[j, j]
    now = (a - loss[i, j] + loss[j, i] - both) * 0.5
    past = (a - loss[j, i] + loss[i, j] - both) * 0.5
    np.testing.assert_allclose(now + past, a - both, rtol=0, atol=1e-12)
    return {"current": now, "past": past, "total": a - both}


def flags(high):
    late = np.zeros_like(high)
    late[..., 1:] = high[..., :-1]
    masks = {
        "enter": high & ~late,
        "stay": high & late,
        "leave": late & ~high,
        "low": ~high & ~late,
    }
    assert np.all(sum(masks.values()) == 1)
    return masks, late


def report():
    assert b.decoder.sha256_file(study.PATH) == LOCK
    src = study.PATH.with_name("rtm-autoresearch-1610-select.json")
    assert b.decoder.sha256_file(src) == OLD
    old = json.loads(src.read_bytes())
    with np.load(study.PATH, allow_pickle=False) as f:
        assert (
            str(f["parent"]) == study.earlier.LOCK
            and tuple(f["models"]) == study.MODELS
        )
        assert tuple(f["policies"]) == ("direct", "selected", "late")
        high = f["selected"]
        preds = f["forecasts"]
    _, _, _, y, phase, _ = study.earlier.direct.load()
    assert high.shape == y.shape and preds.shape == (3, 3, 3, *y.shape)
    events, late = flags(high)
    masks = events | {
        "all": np.ones_like(high),
        "stable": phase == 0,
        "change": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
    }
    draws = paired.draws()
    rows = {}
    for m, p in zip(study.MODELS, preds, strict=True):
        loss = (p - y) ** 2
        reviews = {}
        for name, i, j, changed in (
            ("selected", 0, 1, high),
            ("late", 0, 2, late),
            ("selectedVsLate", 2, 1, high != late),
        ):
            diff = split(loss, i, j)
            np.testing.assert_allclose(diff["current"][~changed], 0, atol=1e-12, rtol=0)
            if j == 1:
                prior = "direct" if i == 0 else "late"
                ref = old["models"][m]["paired"][prior]["all"]["mean"]
                assert abs(diff["total"].mean() - ref) < 1e-12
            stats = {}
            for k, mask in masks.items():
                stats[k] = {
                    r: paired.estimate(v, draws, mask)
                    | {"contribution": float((v * mask).mean())}
                    for r, v in diff.items()
                }
            for r in diff:
                assert (
                    abs(
                        sum(stats[k][r]["contribution"] for k in events)
                        - stats["all"][r]["mean"]
                    )
                    < 1e-12
                )
            reviews[name] = stats
        parts = reviews["selected"]
        signed = parts["enter"]["current"]["contribution"]
        total = parts["all"]["total"]["mean"]
        rows[m] = {"met": bool(total < 0 and signed <= total / 2), "contrasts": reviews}
    return {
        "run": 1612,
        "source": LOCK,
        "previous": OLD,
        "models": rows,
        "predictionMet": all(rows[m]["met"] for m in ("olmo-1b", "qwen-2b")),
        "newTargets": 0,
        "heldTargets": y.size,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
