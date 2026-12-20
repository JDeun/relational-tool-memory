"""R5614. Read the actual old/first-answer pair once, retaining its context."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate as four
import torch

base, source, gate = four.base, four.source, four.gate
NAMES, TRAIN = four.NAMES, four.TRAIN
REG = "c17b99aefe9253f8e12123252d2cc13dd02e4b38"
LOCK = "1ab3f82e5f6ff5793324b2d669f0b6b9fae6d578a5784332b46fc050cca11a2e"
CONTROL = source.ROOT / "rtm-autoresearch-5613-confirmation-source-gate.json"
DEST = source.ROOT / "rtm-autoresearch-5614-confirmation-source-single.json"
RAW = DEST.with_suffix(".npz")
CONTEXT = source.BITS[::2, :2]


def initial(x):
    """Extract one earlier vector per E,R using its own empty-history baseline."""
    if x.ndim != 5 or x.shape[:4] != (3, base.run.N, 4, 8):
        raise ValueError("Expected rotation, key, stage, observation, feature")
    before = x[:, base.BASE_SWITCH, 0]
    if not abs(before[:, :, ::2] - before[:, :, 1::2]).max() < 1e-8:
        raise ArithmeticError("Initial read depends on future Q")
    value = before[:, :, ::2]
    return value - value[:, base.BASE_COUNT]


def fit_head(x, train):
    """One ridge per writer shared across lengths, rotations and all E,R pairs."""
    mass, success = train
    z = x[:, TRAIN]
    if z.shape[:-1] != (3, TRAIN.sum(), 4):
        raise ValueError("Expected four contexts for every training key and rotation")
    w = np.broadcast_to(mass[None, :, None], z.shape[:-1]) / 12
    y = np.broadcast_to(success[None, :, None], z.shape[:-1])
    return gate.fit(z.reshape(-1, z.shape[-1]), w.ravel(), y.ravel(), True)


def forecast(a):
    """Map [..., E/R] to [..., stage, E/R/Q], keeping the actual E/R for both Qs."""
    if a.shape[-1] != 4:
        raise ValueError("Need four old/first pairs")
    e, r, q = source.BITS.T
    b = np.repeat(a, 2, axis=-1)
    first = np.broadcast_to(np.where(e == r, 0.8, 0.2), b.shape)
    answers = (q, 1 - q, 1 - (1 - q))
    return np.stack([first, *(gate.combine(b, e, r, z) for z in answers)], -2)


def fit(views, train):
    learned = {}
    sources = []
    counts = views[base.NAMES.index("raw")][..., 12:14]
    for name, z in zip(NAMES[:-1], [*views[:6], counts], strict=True):
        x = initial(z)
        if name == "counts":
            actual = np.stack((base.K, base.N - base.K), -1)[:, None, :] / 16
            np.testing.assert_array_equal(x, np.broadcast_to(actual, x.shape))
        h = fit_head(x, train)
        learned[name] = h
        sources.append(gate.accuracy(x, 0.25 * base.D[:, None], h))
    zero = np.zeros_like(initial(views[0]))
    sources.append(gate.accuracy(zero, 0.25 * base.D[:, None], learned["hidden"]))
    a = np.stack(sources)
    np.testing.assert_array_equal(a[-1], 0.7)
    np.testing.assert_array_equal(a[:, :, base.N == 0], 0.7)
    return learned, a, forecast(a)


def replay(a, pred, ref_a, ref_pred):
    """Check the four-read artifact and the unchanged counts and disabled arms."""
    if a.shape != (len(NAMES), 5, 3, base.run.N, 4) or ref_a.shape != a.shape[:-1]:
        raise ValueError("Misaligned reliability forecasts")
    np.testing.assert_allclose(four.forecast(ref_a), ref_pred, rtol=0, atol=1e-12)
    errors = {}
    for name in ("counts", "off"):
        i = NAMES.index(name)
        error = max(
            float(abs(a[i] - ref_a[i, ..., None]).max()),
            float(abs(pred[i] - ref_pred[i]).max()),
        )
        if not error < 1e-8:
            raise ArithmeticError(f"{name} diverged from R5613")
        errors[name] = error
    return errors


def evaluate(pred, mass, target, parent, prior, control):
    # The R5613 evaluator scores each writer and rotation before aggregation.
    result = four.evaluate(pred, mass, target, parent, prior)
    for cell, ref in zip(result["cells"], control["cells"], strict=True):
        n, law = cell["n"], cell["law"]
        assert (n, law) == (ref["n"], ref["law"])
        first = parent[law][str(n)]["minFlip"]["bayes"]
        required = list(range(first, n + 1)) if first is not None else []
        for score in cell["scores"].values():
            for direction in score["conflicts"].values():
                assert direction["required"] == required
        single, pooled = (c["scores"]["hidden"] for c in (cell, ref))
        change = single["brier"][1] - pooled["brier"][1]
        cell["vsFour"] = {
            "addedBrier": pooled["brier"][1],
            "addedChange": change,
            "increaseAtLeast001": change >= 0.001,
            **{k: pooled[k] for k in ("falseMass", "missedMass")},
            **{
                k + "Change": single[k] - pooled[k] for k in ("falseMass", "missedMass")
            },
        }
    result["anyIncreaseAtLeast001"] = any(
        c["vsFour"]["increaseAtLeast001"] for c in result["cells"]
    )
    return result


@torch.no_grad()
def report():
    sha = base.run.read.sha
    assert sha(CONTROL) == LOCK and sha(four.sym.archive(5611)) == four.PRIOR
    assert sha(source.DEST) == base.run.LOCK and sha(source.ref.DEST) == source.LOCK
    control = json.loads(CONTROL.read_text())
    assert control["registration"] == four.REG and control["run"] == 5613
    assert control["prior"] == four.PRIOR and control["reference"] == source.LOCK
    assert sha(CONTROL.with_suffix(".npz")) == control["raw"]
    prior = json.loads(four.sym.archive(5611).read_text())
    parent = json.loads(source.ref.DEST.read_text())
    mass, target = base.truth(parent)
    train = four.training(parent)
    training = {
        "keys": np.array(source.KEYS)[TRAIN].tolist(),
        "mass": train[0].tolist(),
        "success": train[1].tolist(),
    }
    assert training == control["training"]
    doc = {
        "run": 5614,
        "registration": REG,
        "training": training,
        "source": base.run.LOCK,
        "reads": base.READS,
        "reference": source.LOCK,
        "prior": four.PRIOR,
        "four": LOCK,
        "fourRaw": control["raw"],
        "axes": {
            "accuracy": "arm writer rotation key context(E,R)",
            "prediction": "arm writer rotation key stage observation(E,R,Q)",
            "vsFour": "R5613 levels and R5614 minus R5613 changes for hidden. Rates condition on all conflicts.",
        },
    }
    raw = {}
    with np.load(CONTROL.with_suffix(".npz")) as f:
        assert int(f["run"]) == 5613 and str(f["registration"]) == four.REG
        assert tuple(f["names"]) == NAMES
        np.testing.assert_array_equal(f["keys"], source.KEYS)
        np.testing.assert_array_equal(f["bits"], source.BITS)
        for name in base.READS:
            heads, acc, p = zip(
                *(fit(x, train) for x in base.trials(name)), strict=True
            )
            a, pred = np.stack(acc, axis=1), np.stack(p, axis=1)
            ka, kp = name + "_accuracy", name + "_prediction"
            raw[ka], raw[kp] = a, pred
            errors = replay(a, pred, f[ka], f[kp])
            doc[name] = {
                "heads": list(heads),
                "replayError": errors,
                **evaluate(pred, mass, target, parent, prior[name], control[name]),
            }
    for key in ("pass", "improved", "transition"):
        doc[key] = all(doc[name][key] for name in base.READS)
    doc["stable16IncreaseAtLeast001"] = any(
        c["vsFour"]["increaseAtLeast001"]
        for name in base.READS
        for c in doc[name]["cells"]
        if c["law"] == "stable" and c["n"] == 16
    )
    return doc, raw


def save(doc, raw):
    doc["raw"] = base.run.read.write_arrays(
        RAW,
        run=5614,
        registration=REG,
        names=NAMES,
        keys=source.KEYS,
        bits=source.BITS,
        context=CONTEXT,
        **raw,
    )
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    assert DEST.read_text() == data
    print(base.run.read.sha(DEST), doc["raw"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    save(*report())
