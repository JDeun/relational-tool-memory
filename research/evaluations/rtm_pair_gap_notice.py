"""R905. Vary only a noisy notice after the relevant provenance has been verified."""

import numpy as np
import rtm_pair_gap_score as score
import torch

trial, b, ROOT = score.trial, score.b, score.ROOT
periods = trial.periods


def neutral(x):
    _, off, on, _ = trial.choice.decode(x)
    # Marginalize the quality and provenance priors but keep both possible forecasts.
    single = np.stack([1 - off, off, 1 - on, on], axis=-1) / 8
    state = np.concatenate([single, single], axis=-1)
    return score.gap.adjacent(np.concatenate([state, state], axis=-1))


def intervene(x, draws):
    latest = x[..., 8:].reshape(-1, 8, 2, 2, 2)
    none, flipped = [], []
    for record, row in zip(draws, latest, strict=True):
        past, recent, bits = record["observed"]
        likelihood = np.stack(
            [periods.trial.repeated.law(bits, *v) for v in periods.WORLDS]
        )
        without = row / likelihood[..., None]
        without = 0.5 * without / without.sum((-3, -2, -1), keepdims=True)
        mass = 2 * without.sum(-3)
        rebuilt = periods.states(mass, past, recent, bits)[..., 8:]
        np.testing.assert_allclose(rebuilt, row.reshape(8, 8), atol=1e-12, rtol=0)
        none.append(without.reshape(8, 8))
        flipped.append(
            periods.states(mass, past, recent, [1 - v for v in bits])[..., 8:]
        )
    return {
        k: score.gap.adjacent(
            np.concatenate([x[..., :8], np.asarray(v).reshape(*x.shape[:-1], 8)], -1)
        )
        for k, v in (("none", none), ("flipped", flipped))
    }


def readout(x, w, fn):
    rows = [{"x": x.reshape(-1, 16).tolist()}]
    mem, change = score.fit.train.tensors(rows, "cpu")
    return (
        score.fit.project(fn(mem, change, torch.tensor(w)))
        .numpy()
        .reshape(x.shape[:-1])
    )


def evaluate(x, t, alt, direct):
    neutral0 = neutral(x)
    outputs = {}
    _, off, on, _ = trial.choice.decode(x)
    changed = {}
    for name, proposal in alt.items():
        _, a, c, _ = trial.choice.decode(proposal)
        maxerr = max(float(np.abs(a - off).max()), float(np.abs(c - on).max()))
        other = neutral(proposal)
        same = bool(np.array_equal(neutral0.astype("f"), other.astype("f")))
        changed[name] = {"maxConditionalDiff": maxerr, "neutralEqualFloat32": same}
    for tag, func in (("linear", score.base.linear), ("bilinear", score.base.bilinear)):
        w = direct[tag]["matrix"]
        original = readout(x, w, func)
        result = {}
        for name, proposal in alt.items():
            g = readout(proposal, w, func)
            diff = np.abs((g - original) * (off - on))
            diff = np.where(t[..., None], diff, 0)
            result[name] = {
                k: {
                    "max": float(diff[i].max()),
                    "meanMatched": float(diff[i, t[i]].mean()),
                    "countOver0001": int((diff[i] > 0.0001).sum()),
                    "fraction": float((diff[i, t[i]] > 0.0001).mean()),
                }
                for i, k in enumerate(score.PANELS)
            }
        outputs[tag] = result
    return {
        "checks": changed,
        "direct": outputs,
        "sensitive": max(z["maxConditionalDiff"] for z in changed.values()) <= 1e-12
        and all(
            max(report["flipped"][k]["fraction"] for report in outputs.values()) >= 0.05
            for k in score.PANELS
        ),
    }


def run():
    source = b.fresh.read(ROOT / "rtm-autoresearch-903-inputs.json.gz")
    assert (
        trial.digest(source)
        == "ff7a9d01bdf7eda859d2a82b843b79ccd6f3b86c33503781f8d8a53dca2aa8aa"
    )
    old = b.fresh.read(ROOT / "rtm-autoresearch-877-manifest.json.gz")["draws"][128:]
    fresh, key = trial.published()
    for v in trial.inputs.VERSIONS:
        old.extend(fresh["entries"][str(v)]["observation"]["histories"])
    x = np.array([r["x"] for r in source["sets"][4:]]).reshape(3, 128, 8, 16)
    t = np.concatenate(
        [trial.choice.verify(), trial.observations(fresh)["truth"][None]]
    )
    assert (t.sum(-1) == 64).all()
    _, direct = score.controls(source)
    return {
        "run": 905,
        "heldTargets": 3072,
        "newTargets": 0,
        "usesHeldLabels": False,
        "simulatedNotices": True,
        "parent": key,
        **evaluate(x, t, intervene(x, old), direct),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
