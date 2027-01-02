"""R876. Reconsider an old source assessment using recent verified notices."""

import numpy as np
import rtm_pair_decay as decay
import torch

trial = decay.trial


def joint(past, current, rate):
    table = (decay.switch(past, rate)[:, :, None] * current[:, None, :]).reshape(2, -1)
    np.testing.assert_allclose(table.sum(-1), 1, atol=1e-12, rtol=0)
    return table


def assess(pairs, y, novel):
    past, current = [trial.calibration(n, trial.rates("verified")) for n in (64, 16)]
    rules = {"adapt": joint(past, current, 0.25), "pooled": joint(past, current, 0.0)}
    recent = trial.risks(pairs, y, current).mean(0)
    endpoints = []
    for rate in (0.0, 1.0):
        actual = joint(past, current, rate)
        values = {k: trial.risks(pairs, y, actual, assumed=t).mean(0) for k, t in rules.items()}
        old = trial.risks(pairs, y, decay.switch(past, rate), assumed=decay.switch(past, 0.25)).mean(0)
        endpoints.append(values | {"recent": recent, "old": old})
    rows = {}
    for p in decay.RATES:
        risk = {k: (1 - p) * v + p * endpoints[1][k] for k, v in endpoints[0].items()}
        gains = {}
        for k in ("pooled", "recent", "old"):
            delta = risk[k] - risk["adapt"]
            gains[k] = {
                "mean": float(delta.mean()),
                "novel": float(delta[novel].mean()),
                "bounds": trial.repeated.pair.audit.bootstrap(delta.reshape(4, 4, 8).mean(-1)),
            }
        rows[str(p)] = {"brier": {k: float(v.mean()) for k, v in risk.items()}, "gains": gains}
    primary = rows["0.25"]["gains"]
    return {
        "rows": rows,
        "pass": all(v["bounds"][0] > 0 and v["mean"] > 0 for v in primary.values())
        and primary["recent"]["novel"] >= 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    panels = {k: assess(*args) for k, args in zip(("827", "848"), trial.repeated.panels(), strict=True)}
    trial.repeated.signed.b.decoder.print_report(
        {
            "run": 876,
            "heldTargets": 2048,
            "newTargets": 0,
            "simulated": True,
            "panels": panels,
            "pass": all(v["pass"] for v in panels.values()),
        }
    )
