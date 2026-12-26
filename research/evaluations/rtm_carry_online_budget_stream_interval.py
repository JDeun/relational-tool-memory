"""R5383. Split archived training losses by the range of alternative cause orders."""

import hashlib
import json

import numpy as np
import rtm_carry_online_budget_stream_archive as archive
import torch

REG = "43f9c9929b642d6d5df3941c992ee360b1ccbb19"
LOCK = "0aec377e27d8fe99a32bed5b75532cbb0853db7845931bad518a5cd31bfd13af"
refit = archive.refit


def inside(z, odds):
    if (
        z.shape != (3, len(odds))
        or odds.ndim != 1
        or not (((z >= 0) & (z <= 1)).all() and ((odds >= 0) & (odds <= 1)).all())
    ):
        raise ValueError("Expected three probabilities and a common reference")
    return (z.min(0) <= odds) & (odds <= z.max(0))


class Split:
    def __init__(self):
        prefix = (4, 2, 2, 2, 4, 2, 6)
        self.terms = np.zeros((*prefix, 2, 74))
        self.scores = np.zeros((*prefix, 5))
        self.mass = np.zeros((*prefix, 2))
        self.calls = np.zeros(prefix[:5], dtype=int)

    def __call__(self, ix, z, o, k, v, s, w, window):
        self.calls[ix] += 1
        hit = inside(z, o)
        for shift in (1, 2):
            np.testing.assert_array_equal(hit, inside(np.roll(z, shift, 0), o))
        assert np.array_equal(k < 24, np.broadcast_to(k[0] < 24, k.shape))
        for b, mask in enumerate((~hit, hit)):
            key = ix + (b,)
            select = window * mask
            self.scores[key] += select @ np.einsum("srn,rn->ns", s, w)
            for regime in range(2):
                self.mass[key][:, regime] += select @ (
                    w.sum(0) * (k[0] // 24 == regime)
                )
            for l, row in enumerate(select):
                if row.any():
                    self.terms[key][l] += archive.pooled.reduce_terms(k, v, row)


def expected():
    paths = refit.weights
    panel = refit.load()
    values = []
    for i in range(4):
        file = paths.pred.inputs.path(i)
        with np.load(file) as src, np.load(paths.path(i)) as d:
            assert paths.pred.sha(file) == str(d["source"])
            length = 64 - (src["steps"][:, 5] + 2)
            assert (length >= 0).all()
            values.append((panel[i, 1].sum(-1) * length).reshape(2, 2, 128).sum(-1).T)
    return np.stack(values)


def report():
    split = Split()
    d = archive.report(split=split)
    raw = (json.dumps(d, sort_keys=True, allow_nan=False) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == LOCK
    return summarize(split, d, expected())


def summarize(split, d, expected_mass):
    # Stored axes: repeat, environment, schedule, error rate, window, range, method.
    assert (split.calls == 5).all()
    terms = split.terms.swapaxes(4, 6)
    scores = split.scores.swapaxes(4, 6)
    mass = split.mass.swapaxes(4, 6)
    err = max(
        float(abs(terms.sum(5) - d["terms"]).max()),
        float(abs(scores.sum(5) - d["scores"]).max()),
    )
    mass_error = float(
        abs(mass[:, :, :, :, 0].sum((4, 6)) - expected_mass[:, :, :, None, None]).max()
    )
    assert err < 1e-9 and mass_error < 1e-9, (err, mass_error)
    w = mass[:, :, :, :, 0].sum((0, 1, 2, 3, 6)).T
    energy = terms[:, :, :, :, 0, ..., 50:].sum((0, 1, 2, 3, 6, 7)).T
    assert (w > 0).all()
    return {
        "run": 5383,
        "registration": REG,
        "source": LOCK,
        "train": d["train"],
        "arms": d["arms"],
        "windows": d["windows"],
        "env": d["env"],
        "schedules": d["schedules"],
        "rates": d["rates"],
        "methods": d["methods"],
        "groups": ["outside", "inside"],
        "terms": terms.tolist(),
        "scores": scores.tolist(),
        "mass": mass.tolist(),
        "counts": d["counts"],
        "expectedMass": expected_mass.tolist(),
        "insideShare": (w[:, 1] / w.sum(1)).tolist(),
        "meanSquare": (energy / w).tolist(),
        "error": err,
        "massError": mass_error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
