"""R1357. Compatibility of two uncertain records before current evidence."""

import numpy as np
import rtm_trust_readmit_trial as trial
import torch

b, plan, digest = trial.b, trial.plan, trial.digest
select = plan.panel.source.plan.select
PATH = plan.root / "rtm-autoresearch-1357-compatibility.json.gz"


def factor(a, other, prior):
    a, other, prior = (np.asarray(x, dtype=float) for x in (a, other, prior))
    assert a.shape == other.shape == prior.shape and a.ndim == 1
    for x in (a, other, prior):
        assert x.min() >= 0 and abs(x.sum() - 1) < 1e-10
    assert prior.min() > 0
    z = float(a @ (other / prior))
    odds = (1 + z) / 2
    # Sum the four linkage states independently before normalizing.
    on, off = (
        sum(float(prior @ ((x / prior) * (y / prior))) for y in (other, prior))
        for x in (a, prior)
    )
    assert abs(on / off - odds) <= 1e-10 * odds
    return odds


def recover(v, i, data, weights):
    out = []
    history = select.budget.history
    links = history.replay.checks.replay.pair.PAIRS
    with plan.fresh.active(v):
        for version in select.training.replay.pilot.study.RUNS[:2]:
            select.provider.select_fixture(version)
            scopes = data["groups"][str(version)]
            records = {
                (s["split"], s["group"]): select.provider.calibration_masks(
                    s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
                )
                for s in scopes
            }
            for s in scopes:
                idx = len(out)
                h, flag = (idx + i) % 4, (idx // 4 + i) % 2
                u, w = links[h]
                split, g = s["split"], s["group"]
                items = [
                    records[split, (g + 3 * u) % 8][0],
                    records[split, (g + 5 * w) % 8][1],
                ]
                a, other = [
                    weights.posterior([items[j]])[0].numpy() for j in (flag, 1 - flag)
                ]
                out.append(factor(a, other, weights.prior.numpy()))
    assert len(out) == 32
    return np.asarray(out)


def forecast(odds, pred):
    logs = np.log(odds)[:, None]
    current = np.cumsum(pred["delta"], axis=-1)
    assert current.shape == (len(odds), 64)
    arms = {
        "neutral": current,
        "compat": logs + current,
        "sqrt": 0.5 * logs + current,
        "double": 2 * logs + current,
        "past": np.broadcast_to(logs, current.shape),
    }
    use, ignore = (np.asarray(pred["predictions"][k]) for k in ("force", "ignore"))
    forecasts = {}
    for k, x in arms.items():
        w = np.exp(-np.logaddexp(0.0, -x))
        y = w * use + (1 - w) * ignore
        assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
        forecasts[k] = y.tolist()
    np.testing.assert_allclose(
        forecasts["neutral"], pred["predictions"]["posterior"], atol=1e-12, rtol=0
    )
    # Direct, unnormalized mixture of the two marginalized branches.
    p = np.asarray(pred["weight"])
    mass = p * odds[:, None]
    err = float(
        np.max(
            abs(
                (mass * use + (1 - p) * ignore) / (mass + (1 - p)) - forecasts["compat"]
            )
        )
    )
    assert err < 1e-10
    return {"forecasts": forecasts, "odds": odds.tolist(), "error": err}


def prepare():
    obs = b.fresh.read(plan.OBS)
    pred = b.fresh.read(plan.PRED)
    assert (
        digest(obs)
        == pred["observations"]
        == "518e8087d30be8222a3cca2069ec1c32c02f48c2f9646d9d19e54d86a6679fc7"
    )
    assert (
        digest(pred)
        == "92eca9f75c507ad4dab96a90ec84c243c8689762f7fe80959a8c7b4057272ce5"
    )
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    entries = []
    for i, (v, item, x) in enumerate(
        zip(plan.fresh.VERSIONS, obs["entries"], pred["entries"], strict=True)
    ):
        assert (
            v == item["version"] == x["version"] and digest(item) == x["observations"]
        )
        entry = forecast(recover(v, i, item["data"], weights), x)
        entries.append({"version": v, **entry})
    return {
        "run": 1357,
        "observations": digest(obs),
        "source": digest(pred),
        "entries": entries,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        assert not any(trial.target(v).exists() for v in plan.fresh.VERSIONS)
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), max(x["error"] for x in doc["entries"]))
