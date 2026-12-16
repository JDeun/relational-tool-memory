"""R1016. Freeze return and outcome predictions without decoding transfer labels."""

import numpy as np
import rtm_forecast_audit as audit
import rtm_record_return_calibration as cal
import torch

data, b, digest = cal.task.data, cal.b, cal.digest
PATH = cal.root / "rtm-autoresearch-1016-forecasts.json.gz"
CALIBRATION = "698961cf958b38b0edbffa7e6e26458f994a6c919546037049cb15ccea61e158"
BILINEAR = "014e89641c7b8120925cfaa1d5c8381c738bcfdaea749d600227ce13872a1f89"
plan = data.plan


def ids(entries):
    return [
        r["query"]["attempt"]
        for e in entries.values()
        for group in e["data"]["groups"].values()
        for s in group
        for r in s["rows"]
    ]


def prepare():
    src = b.fresh.read(audit.inputs.PATH)
    assert digest(src) == audit.observations
    training = b.fresh.read(plan.paths.archive)
    dev = b.fresh.read(plan.archive)
    new = ids(src["entries"])
    for item in (training, dev):
        old = ids(item["entries"])
        assert digest(sorted(old)) == item["ids"] and len(old) == 16384
    assert len(set(ids(training["entries"]) + ids(dev["entries"]) + new)) == 40960
    assert digest(sorted(new)) == src["attemptDigest"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    batches = []
    for i, v in enumerate(audit.versions):
        entry = src["entries"][str(v)]
        with audit.transfer.active(v):
            pair, drift = data.batch(weights, entry, i + 4, 2)
        assert drift < 1e-10
        x = np.stack(pair)
        checks = np.asarray([r["all"] for r in entry["cells"]])[entry["matched"]]
        np.testing.assert_allclose(
            x[:, :, :, 1, :, 1].sum(-1).reshape(16, 64), checks, atol=1e-10, rtol=0
        )
        batches.append(x)
        print(v, flush=True)
    # [family, changing/stable, environment, step, memory off/on, cause, outcome]
    states = np.stack(batches)
    assert states.shape == (4, 2, 8, 64, 2, 4, 2)
    x = data.collapse(states)
    original = b.fresh.read(cal.task.direct.PATH)
    assert digest(original) == BILINEAR
    direct = cal.task.direct
    m, d, _ = direct.fit.inputs(x.tolist(), "cpu")
    w = torch.tensor(original["outputs"]["bilinear"]["matrix"], dtype=torch.float32)
    s = (direct.model.bilinear(m, d, w).sigmoid() - 0.5).numpy()
    pred, a = direct.predict(x, s)
    u, v, q = 4 * x[..., 7], 4 * x[..., 15], 4 * x[..., 10:12].sum(-1)

    def mix(r):
        return (v + (1 - r) * a * (u - v)).clip(0, 1)

    np.testing.assert_allclose(mix(0), pred, rtol=0, atol=1e-12)
    outcome = {
        "apply": v.clip(0, 1),
        "ignore": u.clip(0, 1),
        "soft": (v + q * (u - v)).clip(0, 1),
        "bilinear": pred,
    }
    r = states[..., 1, 3, :].sum(-1).clip(0, 1)
    forecasts = {"original": r}
    outcome["reuse"] = mix(r)
    lock = b.fresh.read(cal.PATH)
    assert digest(lock) == CALIBRATION
    h = torch.tensor(lock["h"], dtype=torch.float64)
    for k, record in lock["outputs"].items():
        coef = torch.tensor(record["coef"], dtype=torch.float64)
        z = (cal.features(torch.from_numpy(r), h, k) @ coef).sigmoid().numpy()
        forecasts[k] = z
        outcome[k] = mix(z)
    return {
        "run": 1016,
        "source": audit.observations,
        "attempts": src["attemptDigest"],
        "training": training["ids"],
        "dev": dev["ids"],
        "calibration": CALIBRATION,
        "direct": BILINEAR,
        "states": digest(states.tolist()),
        "forecasts": {k: v.tolist() for k, v in forecasts.items()},
        "outcome": {k: v.tolist() for k, v in outcome.items()},
    }


def vacant():
    assert not PATH.exists()
    for v in audit.versions:
        assert (
            not audit.target(v).exists()
            and not audit.target(v).with_suffix(".started").exists()
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    vacant()
    row = prepare()
    vacant()
    b.fresh.write(PATH, row)
    print(digest(row), flush=True)
