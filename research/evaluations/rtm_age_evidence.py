"""R1042–43. Sequential evidence for change versus a stable environment."""

import argparse
from itertools import product

import numpy as np
import rtm_age_internal as fixed
import torch

score = fixed.score
freq = fixed.direct.data.freq
b, digest, root = score.b, score.digest, score.root
PATH = root / "rtm-autoresearch-1043-forecasts.json.gz"


def ratio(before, f):
    assert np.all(before > 0) and 0 < f[-1] < 1
    p = f[-1]
    bf = ((1 - f) - (1 - p) * before) / (p * before)
    assert np.isfinite(bf).all() and bf.min() >= -1e-12
    np.testing.assert_allclose(bf[..., 0], 1.0, rtol=0, atol=1e-12)
    return np.maximum(bf, 0.0)


def check():
    # Null emits Bernoulli(.2); under change it becomes Bernoulli(.85)
    # at one uniformly distributed position between indices 1 and 7.
    n = 8
    bits = np.array(list(product((0.0, 1.0), repeat=n)))
    null = np.cumprod(np.where(bits, 0.2, 0.8), axis=-1)
    clock = np.arange(n)
    alt = np.stack(
        [
            np.cumprod(
                np.where(
                    bits,
                    np.where(clock >= i, 0.85, 0.2),
                    np.where(clock >= i, 0.15, 0.8),
                ),
                axis=-1,
            )
            for i in range(1, n)
        ]
    ).mean(0)
    p = 0.4
    f = p * clock / (n - 1)
    before = (1 - f) * null / ((1 - p) * null + p * alt)
    bf = ratio(before, f)
    np.testing.assert_allclose(bf, alt / null, rtol=1e-12, atol=1e-12)
    for t in range(n - 1):
        parent = bf[:, t].reshape(-1, 2, 2 ** (n - t - 2))[:, 0, 0]
        children = bf[:, t + 1].reshape(-1, 2, 2 ** (n - t - 2))[:, :, 0]
        np.testing.assert_allclose(
            children @ np.array([0.8, 0.2]), parent, rtol=1e-12, atol=1e-12
        )
    hit = (bf >= 10).any(1)
    alarm = float(null[hit, -1].sum())
    assert 0 < alarm <= 0.1 and 10 * alarm <= alt[hit, -1].sum() + 1e-12
    return {
        "paths": len(bits),
        "maxRatioError": float(np.abs(bf - alt / null).max()),
        "everNull": alarm,
        "everAlternative": float(alt[hit, -1].sum()),
    }


def decisions(bf, before):
    peak = np.maximum.accumulate(bf, axis=-1)
    prior = np.zeros_like(peak)
    prior[..., 1:] = peak[..., :-1]
    return {
        "first10": peak >= 10,
        "current10": bf >= 10,
        "first2": peak >= 2,
        "first20": peak >= 20,
        "lag10": prior >= 10,
        "halfPosterior": np.minimum.accumulate(before, axis=-1) <= 0.5,
    }


def prepare():
    states = score.frozen()
    h, _ = score.forecast.learn()
    f = freq.cumulative(h[3, 0])
    out = {}
    for name, state in states.items():
        before = state[..., 3, :, 0, :].sum(-1)
        bf = ratio(before, f)
        out[name] = {
            "logBF": np.log(bf).tolist(),
            "choices": {k: v.tolist() for k, v in decisions(bf, before).items()},
        }
    return {
        "run": 1043,
        "source": score.SOURCE,
        "p": float(f[-1]),
        "outputs": out,
        "check": check(),
    }


def alarm(mask, phase):
    event = (phase == 1) | (phase == 2)
    assert event.shape == mask.shape
    at_risk = event.any(-1)
    first = np.where(mask.any(-1), mask.argmax(-1), mask.shape[-1])
    detected = (event & (np.arange(mask.shape[-1]) == first[..., None])).any(-1)
    start = event.argmax(-1)
    when = (first - start)[detected]
    premature = (first < start) & at_risk
    return {
        "stable": int((~at_risk).sum()),
        "stableAlerts": int((mask.any(-1) & ~at_risk).sum()),
        "dynamic": int(at_risk.sum()),
        "premature": int(premature.sum()),
        "detected": int(detected.sum()),
        "late": int((mask.any(-1) & at_risk & ~premature & ~detected).sum()),
        "miss": int((~mask.any(-1) & at_risk).sum()),
        "medianDelay": float(np.median(when)) if len(when) else None,
        "first": first.tolist(),
    }


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    added, key = fixed.direct.controls()
    assert key == fixed.FROZEN
    inputs = score.controls()
    alarms = {}
    for name, rows in doc["outputs"].items():
        y, phase = inputs[name][1:]
        choices = {k: np.array(v) for k, v in rows["choices"].items()}
        robust, flexible = added[name]["low_learned"], added[name]["age_both"]
        alarms[name] = alarm(choices["first10"], phase)
        for k, choice in choices.items():
            assert choice.shape == y.shape
            added[name][k] = np.where(choice, flexible, robust)
    ok = alarms["mixed"]["stableAlerts"] <= 3 and all(
        2 * v["detected"] >= v["dynamic"] for v in alarms.values()
    )
    assert alarms["mixed"]["stable"] == 32
    return {
        "run": 1043,
        "forecasts": digest(doc),
        "heldTargets": 12288,
        "newTargets": 0,
        "evidence": {"run": 1042, "pass": ok, "check": doc["check"], **alarms},
        **score.evaluate(inputs, added, "first10", "age_both"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(digest(doc), doc["check"])
    else:
        b.decoder.print_report(report())
