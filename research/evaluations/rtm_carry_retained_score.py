"""R1641. Split selection effects from predictive memory at fixed locations."""

import numpy as np
import rtm_carry_retained_checks_trial as trial
import torch

LOCK = "92e3633bad44e6138c073c63cf32102b1d44b20ef7d27cefa3b04e54f3b5e077"
b, source = trial.b, trial.source
paired = source.paired


def load():
    assert b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["policies"]) == trial.POLICIES and tuple(f["modes"]) == trial.MODES
        )
        assert str(f["source"]) == source.LOCK
        return f["predictions"].reshape(2, 5, 3, 128, 64), f["steps"]


def timing(checks):
    times = np.arange(checks.shape[-1])
    last = np.maximum.accumulate(np.where(checks, times, -1), axis=-1)
    delay = times - last
    other = (~checks) & (last >= 0)
    lags = {
        "first4": other & (delay <= 4),
        "next12": other & (delay >= 5) & (delay <= 16),
        "later": other & (delay > 16),
    }
    np.testing.assert_array_equal(sum(lags.values()), other)
    return {
        "all": np.ones_like(checks),
        "check": checks,
        "before": last < 0,
        "other": ~checks,
        "exposed": other,
        **lags,
    }


def effects(loss):
    retained, fixed, fresh, past, none = loss
    return {
        "total": fresh - retained,
        "location": fresh - fixed,
        "state": fixed - retained,
        "pastOnly": none - past,
        "current": past - retained,
        "full": none - retained,
    }


def report():
    preds, steps = load()
    old, checks = source.load()
    np.testing.assert_array_equal(np.nonzero(checks)[2], steps.ravel())
    np.testing.assert_allclose(preds[:, 0], old[1, [0, 4]], rtol=0, atol=1e-12)
    _, _, t, y, phase, novel = source.direct.load()
    parts = timing(checks)
    exposed = parts["exposed"]
    masks = parts | {
        "novel": np.broadcast_to(novel[..., None], y.shape),
        "exposedNovel": exposed & novel[..., None],
    }
    for j, name in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1):
        mask = (phase == j) & t[..., None]
        masks[name] = mask
        masks["exposed_" + name] = mask & exposed
    draws = paired.draws()

    def summarize(d):
        return {k: paired.estimate(d, draws, mask) for k, mask in masks.items()}

    rows = {}
    differences = []
    for mode, p in zip(trial.POLICIES, preds, strict=True):
        loss = (p - y) ** 2
        d = effects(loss)
        for a, c in (("location", "state"), ("pastOnly", "current")):
            np.testing.assert_allclose(
                d[a] + d[c],
                d["total" if a == "location" else "full"],
                rtol=0,
                atol=1e-12,
            )
        np.testing.assert_array_equal(d["location"][~checks], 0)
        np.testing.assert_array_equal(d["current"][~checks], 0)
        np.testing.assert_array_equal(d["total"][parts["before"]], 0)
        differences.append(d["total"])
        rows[mode] = {
            "brier": dict(zip(trial.MODES, loss.mean((1, 2, 3)).tolist(), strict=True)),
            "effects": {k: summarize(v) for k, v in d.items()},
        }
    delta = differences[1] - differences[0]
    np.testing.assert_allclose(
        delta[~checks],
        (((old[1, 0] - y) ** 2 - (old[1, 4] - y) ** 2)[~checks]),
        rtol=0,
        atol=1e-12,
    )
    extra = summarize(delta)
    return {
        "run": 1641,
        "source": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "rows": rows,
        "interaction": extra,
        "memoryMet": rows["tool"]["effects"]["total"]["exposed"]["bounds"][0] > 0,
        "locationMet": extra["exposed"]["mean"] > 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
