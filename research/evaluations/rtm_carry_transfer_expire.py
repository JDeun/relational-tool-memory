"""R2058. Expire only the nonlinear readout component at the next confirmation."""

import sys

import numpy as np
import rtm_carry_transfer_calibration as calibration
import rtm_carry_transfer_read as read
import torch

basis = calibration.basis
size = basis.size
panel = read.panel
features = panel.features
PATH = read.PATH.with_name("rtm-autoresearch-2058-expire.npz")
BASIS = "2cf3d7c91258e60103b8cc911fe86f69fe4463cbaade81b6533741df965f34db"
SOURCE = "b26b1f54f930cdacc6cd03da06fa35054f01e6ad13ade29e4997ab9d21016f3e"
PREVIOUS = "0245ae1c854c2f55adcae8ded9e9682c1a5d8df0b495a6da7c4f1c4d187df2ea"
NAMES = (
    "expire",
    "always",
    "erase",
    "late",
    "refit",
    "directExpire",
    "directAlways",
    "original08",
    "original2B",
    "simple08",
    "simple2B",
    "direct",
    "mlp",
    "ridge",
    "relationOff",
    "keep",
)


def design(x, raw, coeff, i):
    c = basis.context(x)
    q = basis.interaction(x) @ coeff["simple"][:, i]
    ext = basis.extended(x) @ coeff["extended"][:, i]
    return calibration.design(c, q, raw), calibration.design(c, q, ext), q


def learned(coeff):
    assert basis.sha(size.frozen.PATH) == SOURCE and str(coeff["source"]) == SOURCE
    _, held, _, weight, _ = size.model.inputs()
    x, _, keep, valid = held
    rows = x[valid].numpy()
    mass = weight[None, :, None].expand_as(valid)[valid].numpy()
    y, _ = size.trial.trial.evidence()
    target = (y - keep.numpy())[valid.numpy()]
    with np.load(size.size.WEIGHTS) as small, np.load(size.frozen.PATH) as large:
        raw = (small["scores"][0, valid.numpy()], large["internal"])
    out = np.zeros((2, 3, 12))
    for i, v in enumerate(raw):
        a, b, _ = design(rows, v, coeff, i)
        for j, z in enumerate((a, a[:, :7], b)):
            out[i, j, : 1 + z.shape[1]] = calibration.fit(z, target, mass)
    return out


def apply(a, b, weights, added):
    assert added.dtype == bool and len(a) == len(b) == len(added)

    def score(x, w):
        base = w[0] + x[:, :7] @ w[1:8]
        total = base + x[:, 7:] @ w[8:]
        return base, total

    off, full = score(a, weights[0])
    refit = score(a, weights[1])[0]
    erased, ext = score(b, weights[2])
    return np.stack(
        [
            np.where(added, off, full),
            full,
            off,
            np.where(added, full, off),
            refit,
            np.where(added, erased, ext),
            ext,
        ]
    )


def groups(doc):
    updated, left, right = features.audit(doc)
    slot = doc["slot"]
    idx = features.drift.study.first_index(slot)
    first = (slot != 0) & (idx == np.arange(64))
    same = (slot != 0) & ~(updated | first)
    assert not (updated & first).any()
    return {"first": first, "same": same, "new": updated}, left, right


def prepare(lock):
    assert basis.sha(read.PATH) == lock and basis.sha(basis.PATH) == BASIS
    assert panel.sha(panel.PATH) == PREVIOUS
    _, d = read.size.params()
    unique_inputs, inverse, valid = read.inputs()
    doc = panel.read(features.PATH)
    x, state, keep, mask = features.batch(doc)
    assert torch.equal(mask, valid)
    split, left, right = groups(doc)
    old = panel.read(panel.PATH)
    prev = panel.validate(doc, old)
    z = panel.read(read.PATH)
    assert str(z["source"]) == read.LOCK and str(z["weights"]) == read.size.LOCK
    assert str(z["revision"]) == read.size.REVISION and float(z["divisor"]) == d
    assert z["checks"].shape == (6,) and abs(z["checks"]).max() < 1e-8
    assert (
        z["internal"].shape == z["relationOff"].shape == (len(unique_inputs),)
        and not z["relationOff"].any()
    )
    np.testing.assert_array_equal(z["ordinary"], [6, 0])
    with np.load(size.frozen.PATH) as original:
        assert float(z["scale"]) == float(original["scale"])
    rows = x[valid].numpy()
    coeff = panel.read(basis.PATH)
    weights = learned(coeff)
    idx = panel.NAMES.index
    raw = (old["scores"][idx("previous"), valid.numpy()], z["internal"][inverse])
    scores = np.zeros((2, len(NAMES), *valid.shape))
    for i, v in enumerate(raw):
        a, b, q = design(rows, v, coeff, i)
        scores[i, :7][:, valid.numpy()] = apply(
            a, b, weights[i], split["new"][valid.numpy()]
        )
        scores[:, 7 + i][:, valid.numpy()] = v
        scores[:, 9 + i][:, valid.numpy()] = q
    for k in ("direct", "mlp", "ridge"):
        scores[:, NAMES.index(k)] = old["scores"][idx(k)]
    scores[:, -2][:, valid.numpy()] = z["relationOff"][inverse]
    pred = size.baseline.direct.project(state, torch.from_numpy(scores), keep).numpy()
    for k, key in (
        ("original08", "previous"),
        ("simple08", "distilled"),
        ("keep", "keep"),
        ("relationOff", "keep"),
        ("direct", "direct"),
        ("mlp", "mlp"),
        ("ridge", "ridge"),
    ):
        for row in pred:
            np.testing.assert_allclose(
                row[NAMES.index(k)], prev[idx(key)], atol=1e-10, rtol=0
            )
    for row in pred:
        np.testing.assert_array_equal(row[0], np.where(split["new"], row[2], row[1]))
        np.testing.assert_array_equal(row[3], np.where(split["new"], row[1], row[2]))
        features.reuse.discrepancy(np.moveaxis(row, 0, -1), left, right, 1e-10)
    assert -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12 and np.isfinite(scores).all()
    return {
        "forecast": pred,
        "source": np.array(lock),
        "basis": np.array(BASIS),
        "names": np.array(NAMES),
        "weights": weights,
        "sizes": np.array(basis.SIZES),
        "prior": np.array(PREVIOUS),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    features.fresh.save(PATH, prepare(sys.argv[1]))
