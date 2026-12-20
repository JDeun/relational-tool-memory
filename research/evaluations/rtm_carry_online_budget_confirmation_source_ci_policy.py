"""R5733. Fit the no-duration control and freeze validation choices separately."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_trust as trust

score = trust.prior
direct = score.fit.direct
REG = "6c5203647e1e3dd2c62391787bc26c0f5736addc"
FIT = score.path(5733, "choice")
DEST = score.path(5733, "trust")
LOCK = "45887bb06249638fc917dc15e75de4da41f667ca75e31acb325c3e26f7a1cfe3"
TEST = "a9e3aea4fb8f68afdd28f18134275fbf190b237e80ca09397c45703935dca0be"
KEYS = ("run", "registration", "validation", "training", "arms", "seeds")
INPUTS = ("observations", "x", "start", "y", "probs")


def blank(x):
    """Omit historical durations while retaining completion ages and event mix."""
    x = np.asarray(x)
    direct._features(x)
    z = x.copy()
    z[:, 0, :4] = 0
    return z


def fallback(params, x):
    z = blank(x)
    return direct._neural(params, direct._features(z))[:, :, 1]


def read(p, digest):
    score.source.prev.verify(p, digest)
    with np.load(p.with_suffix(".npz")) as data:
        return {k: data[k] for k in INPUTS}


def shared():
    return {
        "run": 5733,
        "registration": REG,
        "validation": score.VALIDATION,
        "training": score.fit.LOCK,
        "arms": trust.ARMS,
        "seeds": direct.SEEDS,
    }


def choose():
    score.locked_validation()
    score.source.prev.verify(score.train.DEST, score.fit.LOCK)
    score.source.prev.verify(score.fit.DEST, score.FITTED)
    with np.load(score.train.RAW) as archive:
        age = float(np.median(archive["observations"][:, 4]))
        fit = direct.fit(blank(archive["x"]), archive["y"])
    with np.load(score.fit.RAW) as original:
        np.testing.assert_array_equal(fit["order"], original["order"])
    val = read(score.path(5731, "validation"), score.VALIDATION)
    val["fallback"] = fallback(fit, val["x"])
    choices = trust.choose(age, val)
    if FIT.with_suffix(".npz").exists():
        with np.load(FIT.with_suffix(".npz")) as previous:
            fit["seconds"] = previous["seconds"]
    doc = {
        **shared(),
        "choices": choices,
        "model": "mlp12 with masked duration columns, companion linear fit unused",
        "axes": {
            "fallback": "validation row, seed, class",
            "seconds": "seed, linear then mlp12",
            "history": "seed, method, step, pre-step loss and gradient norm",
        },
    }
    raw = dict(**fit, fallback=val["fallback"], ageCut=age, weights=choices["weights"])
    return doc, raw


def evaluate():
    if not LOCK or not TEST:
        raise ValueError("Missing decision or test digest")
    score.source.prev.verify(FIT, LOCK)
    frozen = json.loads(FIT.read_text())["choices"]
    selected = score.locked_validation()["selected"]
    val = read(score.path(5731, "validation"), score.VALIDATION)
    with np.load(FIT.with_suffix(".npz")) as p:
        val["fallback"] = fallback(p, val["x"])
        np.testing.assert_array_equal(val["fallback"], p["fallback"])
        age = p["ageCut"].item()
        if trust.choose(age, val) != frozen:
            raise ValueError("Changed validation rule")
        test = read(score.path(5732, "test"), TEST)
        test["fallback"] = fallback(p, test["x"])
    doc, raw = trust.summarize(age, val, test, selected)
    if doc["choices"] != frozen:
        raise ValueError("Selection drift")
    return (
        {**shared(), **doc, "test": TEST, "choice": LOCK},
        {**raw, "fallback": test["fallback"]},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("choose", "test"))
    if parser.parse_args().stage == "choose":
        score.source.store_results(*choose(), FIT, KEYS)
    else:
        score.source.store_results(*evaluate(), DEST, (*KEYS, "test", "choice"))
