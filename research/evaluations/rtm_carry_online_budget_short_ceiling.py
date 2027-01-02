"""R4565–4576. Label-aware recovery limits for the registered late-read intervention."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_short_trial as trial
import torch

forecast = trial.score.forecast
REGISTER = "d2b1693785adb53522c0b952737bc06d944d0b34"
MAIN = forecast.ROOT / "rtm-autoresearch-4540-short-trial.json"
COLUMNS = (
    "actual",
    "locked",
    "revisable",
    "chooseLate",
    "cornersLate",
    "cornersArrival",
)
ARMS = ("internal", "direct")


def limits(doc, t, y):
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    target = y[:, None].astype(float)
    corners = np.stack([doc[key][t] for key in ("one", "two", "ab", "ba")])
    u = doc["steps"][:, 5, None, None] + 2
    v = doc["steps"][:, 6, None, None]
    k = np.arange(64)
    editable = (v > u) & (k >= v)
    best = np.where(target, corners.max(0), corners.min(0))
    first = (corners[0] - target) ** 2
    cap = first - (best - target) ** 2
    np.testing.assert_allclose(
        cap, first - ((corners - target) ** 2).min(0), rtol=0, atol=2e-15
    )
    assert not np.where(k < u, cap, 0.0).any() and cap.min() >= 0
    a = np.zeros((3, 2, 256, 9, 64))
    opt = np.zeros_like(a)
    for seed in range(5):
        out = forecast.forecasts(doc, t, seed)
        actual = first - (out[:, :2] - target) ** 2
        held = first - (out[:, 9:] - target) ** 2
        np.testing.assert_array_equal(np.where(editable, 0.0, actual - held), 0.0)
        a += actual / 5
        opt += np.maximum(actual, held) / 5
    frozen = np.where(editable, 0.0, a)
    active = np.where(editable, a, 0.0)
    late = frozen + np.where(editable, cap, 0.0)
    full = np.broadcast_to(cap, a.shape)
    assert (
        (opt >= a - 1e-15).all()
        and (late >= opt - 2e-15).all()
        and (full >= late - 2e-15).all()
    )
    weight = doc["prob"][t, ..., None]
    assert weight.min() >= 0
    return np.stack(
        [(weight * z).sum(-2) for z in (a, frozen, active, opt, late, full)], -1
    )


def measure(doc, y, masks):
    result = {}
    for t, name in enumerate(forecast.SCHEDULES):
        data = limits(doc, t, y)
        for j, env in enumerate(("usual", "shifted")):
            for part, mask in masks.items():
                sub = mask & (np.arange(256)[:, None] // 128 == j)
                assert sub.any()
                result[f"{env}/{name}/{part}"] = data[:, :, sub].mean(2)
    assert len(result) == 24
    return result


def summarize(records, means, candidates):
    result = {}
    for i, c in enumerate(candidates):
        by_arm = {}
        for h, arm in enumerate(ARMS):
            rows = {}
            for key in records[0]:
                values = np.mean([r[key][i, h] for r in records], axis=0)
                orig = means[key][c][arm]
                assert abs(values[0] - orig) < 1e-15
                assert abs(values[1] + values[2] - orig) < 1e-15
                assert np.diff(values[[0, 3, 4, 5]]).min() >= -2e-15
                rows[key] = dict(zip(COLUMNS, values.tolist(), strict=True))
            bad = {
                name: [
                    k
                    for k, r in rows.items()
                    if not k.endswith("/all") and r[name] < -1e-12
                ]
                for name in ("actual", *COLUMNS[3:])
            }
            assert not bad["cornersArrival"]
            assert (
                set(bad["cornersLate"]) <= set(bad["chooseLate"]) <= set(bad["actual"])
            )
            by_arm[arm] = {"belowFirst": bad, "rows": rows}
        result[c] = by_arm
    return result


def check():
    doc = forecast.replay()
    y = list(forecast.port.score.prior.panels())[2][4]
    masks = list(forecast.port.score.study.old.metadata())[2][2]
    records = measure(doc, y, masks)
    scores = trial.score.panel_scores(doc, y, masks)[0]["rows"]
    results = summarize(
        [records], {k: v["mean"] for k, v in scores.items()}, forecast.CANDIDATES
    )
    assert results["Qwen4388"] == results["Gemma4388"]
    del results["Gemma4388"]
    return {"fixture": 3456, "registration": REGISTER, "limits": results}


def report():
    # The primary report must be frozen first. Never initiate target acquisition.
    source = json.loads(MAIN.read_text())
    items, key, docs = trial.seal.load()
    head, hashes, panels = trial.outcomes(items, key)
    assert key == source["seal"] and head == source["publication"]
    assert {str(k): v for k, v in hashes.items()} == source["sources"]
    assert source["run"] == 4540 and len(panels) == 4
    records = [measure(d, *p) for d, p in zip(docs, panels, strict=True)]
    return {
        "run": 4576,
        "registration": REGISTER,
        "primary": forecast.sha(MAIN),
        "limits": summarize(records, source["means"], forecast.CANDIDATES),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            check() if p.parse_args().check else report(),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
