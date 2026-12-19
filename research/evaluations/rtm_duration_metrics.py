"""Score only after the independent forecasts for both cohorts have been sealed."""

import numpy as np
import rtm_current_relation as current
import rtm_product_revision_prospective as trial


def evaluate(data, reports, runs):
    sections = np.full((32, 64), 3)
    trial.select_fixture(runs[0])
    for i, scope in enumerate(data["groups"][str(runs[0])]):
        start, stop, _ = trial.excursion(trial.domain(scope["split"]), scope["group"])
        sections[i, :start], sections[i, start:stop], sections[i, stop:] = 0, 1, 2
    summary, losses = {}, {}
    for key in ("previousActive", "active"):
        p = np.array([row[key] for row in data["cases"]]).reshape(32, 64)
        assert np.all((p >= 0) & (p <= 1))
        scopes = list(zip(sections, p, strict=True))
        losses[key] = ((p - (sections == 1)) ** 2).mean(1)
        summary[key] = {"stateBrier": float(losses[key].mean()), "detection": current.metrics(scopes, 0.5)}
    delta = losses["previousActive"] - losses["active"]
    blocks = delta.reshape(2, 2, 8)
    draw = np.random.default_rng(71101).integers(0, 2, (10000, 2, 2, 8))
    samples = blocks[np.arange(2)[None, :, None, None], draw, np.arange(8)].mean((1, 2, 3))
    low, high = np.quantile(samples, [0.025, 0.975]).tolist()
    candidate, baseline = ("partial", "independent") if runs[0] in (718, 720) else ("duration", "adaptive")
    change, stable = [reports[str(run)]["comparisons"][candidate][baseline] for run in runs]
    return {
        "state": summary,
        "stateGain": float(delta.mean()),
        "stateInterval": [low, high],
        f"{candidate}Pass": low > 0 and change["gain"] >= 0 and stable["gain"] >= -0.0005,
        "targetPass": change["pass"] and stable["gain"] >= -0.0005,
    }
