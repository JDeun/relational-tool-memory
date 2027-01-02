"""R6022. Create adjudicated histories without revealing environment parameters to policies."""

import json

import numpy as np
import rtm_blind_text as text
import rtm_patch_feed as prior
import rtm_patch_probe as probe

d = prior.d
DEST = d.file(6022, "blind-observations")
WORLDS = ((0.05, 0.4), (0.4, 0.05), (0.15, 0.15), (0.45, 0.45))
REPEATS = 12


def roles(i):
    name = d.feed.MODELS[i]
    new = d.file(6020 + i, "blind-" + name)
    old = d.file(5977 + i, "clause-" + name)
    m = json.loads(new.read_text())
    if not (
        m["revision"] == json.loads(old.read_text())["revision"]
        and m["registration"] == text.REG
        and m["source"] == d.PINS[6019]
        and m["ordinary"] == [6, 0]
        and m["name"] == name
    ):
        raise ValueError("Wrong role model")
    train = d.io.load(old, d.PINS[5977 + i])["record_hidden"][
        np.argsort(d.feed.text.order()[1])[:64]
    ]
    actors = d.io.load(new, d.PINS[6020 + i])["hidden"][np.argsort(text.order())]
    # Keep the original 16 training quartets. New queries need only the role
    # coordinate. Both address slots point to the same pair, the second is unused.
    records = np.vstack([train, actors])
    idx = d.feed.links()
    address = np.arange(64, 192).reshape(64, 2)
    idx[64::2] = address[:, None]
    idx[65::2] = address[:, None, ::-1]
    v = d.memory.retrieve(records, idx)
    d.audit.check(records, idx, v["episode"], v["relation"])
    x = v["axes"][:, 64:, 0]
    np.testing.assert_allclose(x[:, ::2], -x[:, 1::2], rtol=0, atol=1e-12)
    if not np.isfinite(x).all() or np.any(x == 0):
        raise ValueError("Invalid role or unresolved tie")
    return x[:, ::2]


def perm():
    return np.random.default_rng(601903).permutation(48)


def history(role, witness):
    rng = np.random.default_rng(601902)
    u = rng.random((4, REPEATS, 16, 3)).reshape(48, 16, 3)
    base = np.repeat(WORLDS, REPEATS, axis=0)[:, None, :]
    reverse, wrong = np.moveaxis(u[:, :, :2] < base, -1, 0)
    first = u[:, :, 2] < 0.5
    actual = first ^ reverse
    ref = actual ^ wrong
    tool = np.arange(16) % 4
    # One observation on the possibly mismatched test route and one
    # adjudication on the true calibration route. All are separate from targets.
    b = witness[tool, ref.astype(int)]
    y = witness[tool, actual.astype(int)]
    past = np.sign(role[:, 0, None, :16]).astype(int) * (2 * first.astype(int) - 1)
    order = perm()
    return {
        "past": past[:, order],
        "signal": 2 * b[order] - 1,
        "truth": 2 * y[order] - 1,
    }


def report():
    role = np.stack([roles(i) for i in (0, 1)])
    test = probe.probe()
    return {
        "run": 6022,
        "registration": text.REG,
        "sources": [d.PINS[n] for n in (5977, 5978, 6019, 6020, 6021)],
        "models": d.feed.MODELS,
        "axes": "Role scores: model, joint/episode/relation, 16 prior and 48 evaluation pairs. Past: model, shuffled history, calibration row. Signal and truth omit model.",
    }, {"role": role, **test, **history(role, test["witness"])}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
