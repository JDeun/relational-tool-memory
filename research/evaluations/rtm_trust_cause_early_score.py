"""R1731. Value of a single immediate correction with a common readout."""

import json
import sys

import numpy as np
import rtm_trust_cause_early as early
import rtm_trust_cause_reply_trial as trial
import torch

seal = early.seal
compare = trial.grade.score.compare
REF = "0133d66b4ed76275b923b41c8f271f7ae2506b6c0ab30a73f32b1bbe909d898b"
BASE = "2d6af5a0d01469affadd48b74493134631d56b16bfb18ac00f06a275368f7a98"


def held():
    items, key, *_ = seal.load()
    source = seal.root / "rtm-autoresearch-1725-trial.json"
    assert seal.sha(source) == REF
    ref = json.loads(source.read_bytes())
    assert ref["seal"] == key
    decoded = []
    for item in items:
        v = item["version"]
        raw = seal.target(v)
        assert seal.sha(raw) == ref["source"][str(v)]["sha256"]
        decoded.append(trial.decode(item, trial.panel.b.fresh.read(raw), key))
    y, phase = map(np.stack, zip(*decoded, strict=True))
    valid = np.array([e["matched"] for e in items], bool)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(8, 32, -1)[
        ..., 0
    ]
    return (
        key,
        y.reshape(-1, 64),
        phase.reshape(-1, 64),
        valid.reshape(-1),
        novel.reshape(-1),
    )


def paths(data, y):
    _, index, q, p, _ = data
    loss = np.broadcast_to((p[0] - y)[:, None, :] ** 2, (len(y), 256, 64)).copy()
    for t, rate in enumerate(early.RATES):
        i, j = np.nonzero(index == t)
        bit = early.BITS[None, :, t]
        prior = rate[early.PREFIX[:, t]][None]
        original = p[bit, i[:, None], j[:, None]]
        other = p[1 - bit, i[:, None], j[:, None]]
        evidence = q[bit, i[:, None], j[:, None]]
        e = early.flip(prior, evidence)
        pred = (1 - e) * original + e * other
        loss[i, :, j] = (pred - y[i, j, None]) ** 2
    benefit = loss - (p[0] - y)[:, None, :] ** 2
    gain = np.stack(
        [(benefit * (index == t)[:, None]).sum(-1) for t in range(8)], axis=-1
    )
    assert abs(gain.sum(-1) - benefit.sum(-1)).max() < 1e-10
    return loss, benefit, gain


def policies(data, y, choices):
    loss, benefit, gain = paths(data, y)
    index = data[1]

    def average(a):
        return np.einsum("ijk,j->ik", a, early.MASS)

    base = average(loss)
    out = {"delayed": base, "uniform": base - average(benefit) / 8}
    for t in range(8):
        out[f"at{t + 1}"] = base - average(benefit) * (index == t)
    np.testing.assert_allclose(
        out["uniform"], sum(out[f"at{i + 1}"] for i in range(8)) / 8, rtol=0, atol=1e-12
    )
    oracle = gain.argmax(-1)
    for name, v in (choices | {"oracle": oracle}).items():
        assert v.shape == oracle.shape and ((v >= 0) & (v < 8)).all()
        out[name] = base - average(benefit * (index[:, None] == v[:, :, None]))
        total = np.take_along_axis(gain, v[..., None], -1)[..., 0] @ early.MASS
        np.testing.assert_allclose(
            total, (base - out[name]).sum(-1), rtol=0, atol=1e-11
        )
    for k, v in out.items():
        assert (v.mean(1) >= out["oracle"].mean(1) - 1e-12).all() or k == "delayed"
    return out


def summarize(out, choices, target, phase, valid, novel):
    path = seal.root / "rtm-autoresearch-1729-hidden.json"
    assert seal.sha(path) == BASE
    ref = json.loads(path.read_bytes())
    counts = trial.grade.prev.previous.old.earlier.score.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        sl = slice(start, start + 128)
        good = valid[sl]
        assert (good.reshape(4, 2, 16).sum(-1) == 8).all()

        def take(x, sl=sl, good=good):
            return x[sl][good].reshape(4, 2, 8, 64)

        def test(delta, mask=None, take=take):
            d = take(delta)
            return compare(
                d, np.ones_like(d, bool) if mask is None else take(mask), counts
            )

        brier = {k: float(take(v).mean()) for k, v in out.items()}
        assert abs(brier["delayed"] - ref["panels"][name]["brier"]["updated"]) < 1e-12
        vs = {k: test(v - out[target]) for k, v in out.items() if k != target}
        timing = {}
        for k, v in choices.items():
            timing[k] = [
                ((v[sl][good] == t) @ early.MASS).mean().item() for t in range(8)
            ]
            assert abs(sum(timing[k]) - 1) < 1e-12
        masks = {k: phase == i for i, k in enumerate(trial.grade.score.NAMES)}
        masks["novel"] = np.broadcast_to(novel[:, None], phase.shape)
        stable = np.broadcast_to(
            (np.arange(len(valid)) % 32 >= 16)[:, None], phase.shape
        )
        masks.update(stable=stable, dynamic=~stable)
        effects = {}
        for k in ("uniform", "value"):
            d = out[k] - out[target]
            effects[k] = {
                "groups": {g: test(d, m) for g, m in masks.items()},
                "mismatch": float(d[sl][~good].mean()),
            }
        panels[name] = {
            "brier": brier,
            "vs": vs,
            "timing": timing,
            "effects": effects,
            "ceilingAbove": float(brier[target] - brier["oracle"]),
        }
    return panels


def load(key):
    assert seal.sha(early.PATH) == key
    with np.load(early.PATH, allow_pickle=False) as f:
        for k, v in early.build().items():
            np.testing.assert_array_equal(v, f[k])
        return dict(zip(early.NAMES, f["chosen"].transpose(2, 0, 1), strict=True))


def report(lock):
    choices = load(lock)
    key, y, phase, valid, novel = held()
    out = policies(early.read(), y, choices)
    panels = summarize(out, choices, "value", phase, valid, novel)
    return {
        "run": 1731,
        "source": lock,
        "seal": key,
        "panels": panels,
        "primary": "value",
        "exploratory": True,
        "beatsUniform": all(
            trial.grade.score.better(v["vs"]["uniform"]) for v in panels.values()
        ),
        "room": all(v["ceilingAbove"] >= 0.0005 for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
