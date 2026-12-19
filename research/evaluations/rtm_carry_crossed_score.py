"""R1643. Attribute gains at fixed inspection budgets, on existing histories."""

import numpy as np
import rtm_carry_crossed as trial
import torch

LOCK = "4b495238b60517384b1bfa39c526965c080b6d78be7b77cf2902bf37f7f8a424"
prev = trial.previous
source = prev.source


def load():
    assert trial.b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert tuple(f["modes"]) == trial.RULES and str(f["source"]) == prev.LOCK
        return f["predictions"].reshape(5, 2, 3, 128, 64)


def split(loss):
    (a, b), (c, d) = loss[:2]
    forecast = 0.5 * ((a - b) + (c - d))
    select = 0.5 * ((a - c) + (b - d))
    np.testing.assert_allclose(forecast + select, a - d, rtol=0, atol=1e-12)
    return {
        "total": a - d,
        "forecast": forecast,
        "selection": select,
        "difference": forecast - select,
        "blankChoice": a - b,
        "storedChoice": c - d,
        "blankForecast": a - c,
        "storedForecast": b - d,
        "interaction": (a - b) - (c - d),
    }


def report():
    p = load()
    _, checks = source.load()
    _, _, t, y, phase, novel = source.direct.load()
    masks = prev.timing(checks)
    masks["novel"] = np.broadcast_to(novel[..., None], y.shape)
    masks["exposedNovel"] = masks["exposed"] & masks["novel"]
    for j, k in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1):
        masks[k] = (phase == j) & t[..., None]
        masks["exposed_" + k] = masks[k] & masks["exposed"]
    weights = prev.paired.draws()

    def summarize(delta):
        return {
            k: prev.paired.estimate(delta, weights, mask) for k, mask in masks.items()
        }

    loss = (p - y) ** 2
    effects = split(loss)
    np.testing.assert_array_equal(effects["blankForecast"][~checks], 0)
    np.testing.assert_array_equal(effects["total"][masks["before"]], 0)
    decomposition = {k: summarize(v) for k, v in effects.items()}
    rows = {}
    for name, (empty, stored) in zip(trial.RULES, loss, strict=True):
        rows[name] = {
            "brier": [float(empty.mean()), float(stored.mean())],
            "vsStored": summarize(loss[1, 1] - stored),
            "memory": summarize(empty - stored),
        }
    primary = rows["min"]["vsStored"]
    return {
        "run": 1643,
        "source": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "rows": rows,
        "effects": decomposition,
        "retentionMet": decomposition["blankChoice"]["exposed"]["bounds"][0] > 0,
        "forecastMet": decomposition["difference"]["all"]["mean"] > 0,
        "minimumMet": primary["all"]["mean"] >= 0 and primary["fault"]["mean"] > 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())
