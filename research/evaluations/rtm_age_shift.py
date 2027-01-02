"""R1141. Exact lower envelope under environment prevalence shifts on R1041."""

import argparse
import json
from itertools import combinations

import numpy as np
import rtm_age_internal as trial
import torch

b, root = trial.b, trial.root


def intervals(lines, threshold):
    lo, hi = 0.0, 1.0
    for left, right in lines.values():
        if max(left, right) < threshold:
            return None
        if left < threshold:
            lo = max(lo, (threshold - left) / (right - left))
        elif right < threshold:
            hi = min(hi, (left - threshold) / (left - right))
    return [lo, hi] if lo <= hi else None


def analyze(lines):
    assert lines and all(len(v) == 2 and np.isfinite(v).all() for v in lines.values())
    candidates = {0.0, 1.0}
    for (a, c), (d, e) in combinations(lines.values(), 2):
        slope = (c - a) - (e - d)
        if slope and 0 < (q := (d - a) / slope) < 1:
            candidates.add(q)

    def margins(q):
        return {k: (1 - q) * left + q * right for k, (left, right) in lines.items()}

    q = max(sorted(candidates), key=lambda z: min(margins(z).values()))
    vals = margins(q)
    value = min(vals.values())
    ranges = {str(t): intervals(lines, t) for t in (0.0, 0.0005)}
    for t, region in ranges.items():
        if region:
            assert min(min(margins(z).values()) for z in region) >= float(t) - 1e-12
        else:
            assert value <= float(t) + 1e-12
    return {
        "rate": q,
        "gain": value,
        "limiting": [k for k, v in vals.items() if abs(v - value) < 1e-12],
        "ranges": ranges,
        "byControl": {
            k: {
                "endpoints": v,
                "tie": intervals({k: v}, 0.0),
                "target": intervals({k: v}, 0.0005),
            }
            for k, v in lines.items()
        },
    }


def report(model):
    old = json.loads((root / f"rtm-autoresearch-1041-{model}.json").read_bytes())
    raw = root / f"rtm-autoresearch-1041-{model}.json.gz"
    assert b.decoder.sha256_file(raw) == old["sha256"]
    x, meta = trial.verify(model, b.fresh.read(raw))
    assert meta["valid"] and old["valid"]
    data = b.fresh.read(trial.direct.data.PATH)
    assert trial.direct.digest(data) == trial.direct.SOURCE
    p = trial.direct.predict(data["held"]["x"], x["residual"])["mixed"]
    controls, y, phase = trial.score.controls()["mixed"]
    assert (
        y.shape == (4, 2, 8, 64)
        and np.all(phase[:, 1] == 0)
        and np.all((phase[:, 0] != 0).any(-1))
    )
    extra, key = trial.direct.controls()
    assert key == trial.FROZEN and not controls.keys() & extra["mixed"].keys()
    arms = controls | extra["mixed"] | {model: p}
    prior = old["mixed"]
    assert {k: float(((v - y) ** 2).mean()) for k, v in arms.items()} == prior["brier"]
    losses = {k: ((v - y) ** 2).mean((0, 2, 3))[::-1] for k, v in arms.items()}
    lines = {k: (v - losses[model]).tolist() for k, v in losses.items() if k != model}
    np.testing.assert_allclose(
        lines["apply"], prior["byEnvironment"][::-1], rtol=0, atol=1e-12
    )
    for k, v in lines.items():
        assert abs(np.mean(v) - prior["vs"][k]["gain"]) < 1e-12
    return {
        "run": 1141,
        "model": model,
        "source": old["sha256"],
        "heldTargets": y.size,
        "newTargets": 0,
        "endpoints": ["stable", "changing"],
        "brier": losses[model].tolist(),
        "envelope": analyze(lines),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=trial.MODELS, required=True)
    b.decoder.print_report(report(parser.parse_args().model))
