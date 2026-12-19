"""R1636. Separate immediate intervention gains from later memory effects."""

import numpy as np
import rtm_carry_rollout as trial
import torch

LOCK = "41e97e39bbfb158bc9b9975f7df03f0e271c6b16725d33968ce3ec8fa90dce48"
paired, direct = trial.source.paired, trial.source.direct
b = trial.b


def load():
    assert b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == trial.MODES and tuple(f["errors"]) == trial.ERRORS
        assert str(f["source"]) == trial.source.LOCK and f["choices"].shape == (
            2,
            5,
            384,
            8,
        )
        np.testing.assert_allclose(
            f["toolInputs"][1, ..., 1].sum(-1),
            f["predictions"][1, 4],
            rtol=0,
            atol=1e-12,
        )
        selected = np.zeros((384, 64), bool)
        selected[np.arange(384)[:, None], f["steps"]] = True
        assert (selected.sum(-1) == 8).all()
        return f["predictions"].reshape(2, 5, 3, 128, 64), selected.reshape(3, 128, 64)


def report():
    preds, checks = load()
    _, _, t, y, phase, novel = direct.load()
    weights = paired.draws()
    masks = {
        "all": np.ones_like(checks),
        "check": checks,
        "other": ~checks,
        "stable": phase == 0,
        "changeMatched": (phase == 1) & t[..., None],
        "faultMatched": (phase == 2) & t[..., None],
        "returnedRuleMatched": (phase == 3) & t[..., None],
        "returnedFaultMatched": (phase == 4) & t[..., None],
        "unmatched": np.broadcast_to(~t[..., None], y.shape),
        "novel": np.broadcast_to(novel[..., None], y.shape),
    }

    def compare(delta):
        return {k: paired.estimate(delta, weights, mask) for k, mask in masks.items()}

    rows = {}
    loss = (preds - y) ** 2
    for key, errors in zip(("one", "five"), loss, strict=True):
        values = {}
        for name, risk in zip(trial.MODES, errors, strict=True):
            pair = compare(errors[0] - risk)
            np.testing.assert_allclose(
                pair["all"]["mean"],
                (pair["check"]["mean"] + 7 * pair["other"]["mean"]) / 8,
                atol=1e-12,
                rtol=0,
            )
            values[name] = {
                "brier": float(risk.mean()),
                "panels": risk.mean((1, 2)).tolist(),
                "vsSame": pair,
                "vsTool": compare(errors[-1] - risk),
            }
        rows[key] = values
    change = {k: compare(u - v) for k, u, v in zip(trial.MODES, *loss, strict=True)}
    primary = rows["five"]["tool"]["vsSame"]["all"]
    return {
        "run": 1636,
        "source": LOCK,
        "rows": rows,
        "fiveVsOne": change,
        "newTargets": 0,
        "heldTargets": y.size,
        "histories": 384,
        "predictionMet": min(primary["panelSums"]) > 0 and primary["bounds"][0] > 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
