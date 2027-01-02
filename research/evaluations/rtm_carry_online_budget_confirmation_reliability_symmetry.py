"""R5610/11. Align complementary answers before or after learning the readout."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_reliability as base
import torch

source = base.source
REG = "a10ce1fa7705cb2cff5d693cb77983a3d6d87610"
LOCK = "54a8b5e2b09d585df4d18caf68ed8c5e07faf66027e8eadc15ccd4dede327e01"
ID = np.arange(8)
E = ID ^ 4
RQ = ID ^ 3
BOTH = ID ^ 7
ROOT = source.ROOT


def projection(x, axis):
    if x.shape[axis] != 8:
        raise ValueError("Need binary old, first and additional answers")
    return (
        (x - x.take(E, axis=axis)) + (x.take(BOTH, axis=axis) - x.take(RQ, axis=axis))
    ) / 4


def probabilities(p):
    # Average valid forecasts, reversing the class for either single inversion.
    out = 0.5 + projection(p - 0.5, -1)
    assert (out >= -1e-12).all() and (out <= 1 + 1e-12).all()
    return out.clip(0, 1)


def features(x):
    z = projection(x, -2)
    a = abs(x[:, base.TRAIN, :2]).max()
    b = abs(z[:, base.TRAIN, :2]).max()
    if b <= 1e-12 * a:
        return np.zeros_like(x)
    return z


def law(mass, target):
    for idx in (E, RQ, BOTH):
        np.testing.assert_allclose(mass, mass[:, idx], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            target if idx is BOTH else 1 - target, target[:, idx], atol=1e-12, rtol=0
        )


def orthogonal(p, z, mass, before, after):
    err = 0.0
    for c, d in zip(before["cells"], after["cells"], strict=True):
        assert (c["law"], c["n"]) == (d["law"], d["n"])
        take = np.flatnonzero(
            (base.D == base.LAWS.index(c["law"])) & (base.N == c["n"])
        )
        movement = ((p - z) ** 2).mean((1, 2))[:, take, :2]
        energy = np.einsum("akjb,kb->aj", movement, mass[take])
        gain = np.array(
            [
                np.array(c["scores"][n]["brier"]) - d["scores"][n]["brier"]
                for n in base.ARMS
            ]
        )
        err = max(err, float(abs(gain - energy).max()))
    assert err < 1e-12
    return err


def compare(before, after):
    return [
        a["scores"]["hidden"]["brier"][1] - b["scores"]["hidden"]["brier"][1]
        for a, b in zip(before["cells"], after["cells"], strict=True)
    ]


def archive(run):
    return ROOT / f"rtm-autoresearch-{run}-confirmation-reliability-symmetry.json"


def record(doc, values):
    dest = archive(doc["run"])
    doc["raw"] = base.run.read.write_arrays(
        dest.with_suffix(".npz"),
        run=doc["run"],
        registration=REG,
        arms=base.ARMS,
        keys=source.KEYS,
        bits=source.BITS,
        **values,
    )
    doc["pass"] = all(doc[name]["pass"] for name in base.READS)
    doc["improved"] = all(min(doc[name]["gain"]) > 0 for name in base.READS)
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not dest.exists():
        with dest.open("x") as f:
            f.write(data)
    assert data == dest.read_text()
    print(base.run.read.sha(dest))


@torch.no_grad()
def report():
    sha = base.run.read.sha
    assert (
        sha(base.DEST) == LOCK
        and sha(source.ref.DEST) == source.LOCK
        and sha(source.DEST) == base.run.LOCK
    )
    prior = json.loads(base.DEST.read_text())
    assert sha(base.RAW) == prior["raw"]
    parent = json.loads(source.ref.DEST.read_text())
    mass, target = base.truth(parent)
    law(mass, target)
    post = {"registration": REG, "run": 5610, "source": LOCK}
    pre = {"registration": REG, "run": 5611, "source": LOCK, "penalty": base.PENALTY}
    v0, v1 = {}, {}
    with np.load(base.RAW) as f:
        assert tuple(f["arms"]) == base.ARMS
        np.testing.assert_array_equal(f["keys"], source.KEYS)
        for name in base.READS:
            p = f[name]
            z = probabilities(p)
            v0[name] = z
            a = base.evaluate(z, mass, target, parent)
            error = orthogonal(p, z, mass, prior[name], a)
            direct = base.ARMS.index("direct")
            direct_error = float(abs(z[direct] - p[direct]).max())
            assert direct_error < 1e-8
            post[name] = {
                **a,
                "gain": compare(prior[name], a),
                "identityError": error,
                "directError": direct_error,
            }
            heads, vals = zip(
                *(
                    base.fit([features(x) for x in views], mass, target)
                    for views in base.trials(name)
                ),
                strict=True,
            )
            pred = np.stack(vals, axis=1)
            v1[name] = pred
            b = base.evaluate(pred, mass, target, parent)
            pre[name] = {
                **b,
                "gain": compare(a, b),
                "heads": list(heads),
                "symmetryError": float(abs(pred - probabilities(pred)).max()),
            }
    record(post, v0)
    pre["prior"] = sha(archive(5610))
    record(pre, v1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    report()
