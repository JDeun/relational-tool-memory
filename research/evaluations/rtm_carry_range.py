"""R1587. Independent suppression at every position in every candidate interval."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_preserve as study
import torch

b, root, review = study.b, study.root, study.review
PATH = root / "rtm-autoresearch-1587-range.json.gz"
LOCK = "7bc02bbef132441bc0eb63618d66aa1d18d87325b53bb83ac5afbaa369c1fbcb"


def limits(parts, signals):
    base, (t, i, j, a, b, diff) = parts

    def endpoints(low, high):
        def combine(value):
            return base + np.stack(
                [np.bincount(t, weights=z, minlength=len(base)) for z in value]
            )

        return np.stack(
            [combine(np.minimum(low, high)), combine(np.maximum(low, high))], -1
        )

    unrestricted = endpoints((-a * diff)[None], (b * diff)[None])[0]
    contrast = signals[..., 0, :] - signals[..., 1, :]

    def apply(value):
        prefix = np.pad(value.cumsum(-1), ((0, 0), (0, 0), (1, 0)))
        z = prefix[:, t, j + 1] - prefix[:, t, i]
        return study.redistribute(a, b, z) * diff

    bounded = endpoints(apply(contrast.clip(max=0)), apply(contrast.clip(min=0)))
    assert np.all(bounded[..., 0] >= unrestricted[..., 0] - 1e-12)
    assert np.all(bounded[..., 1] <= unrestricted[..., 1] + 1e-12)
    assert np.all(bounded[..., 0] <= base + 1e-12) and np.all(
        bounded[..., 1] >= base - 1e-12
    )
    assert unrestricted.min() >= -1e-12 and unrestricted.max() <= 1 + 1e-12
    return bounded, unrestricted


def prepare(folder):
    data, manifest, _, signals, _, hashes = review.trial.raw.inputs()
    doc = b.fresh.read(study.PATH)
    assert review.prior.digest(doc) == LOCK
    mix, base = study.timed.inputs()
    weights = study.timed.ratios(mix)
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    values = np.empty((len(signals) * 2, 12, 32, 64, 2))
    free = np.empty(values.shape[1:])
    start = perf_counter()
    for i, entry in enumerate(data["sets"][4:]):
        v = entry["version"]
        factors = study.timed.timing.state.factors.load(folder, v)
        assert (
            study.timed.timing.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        for g, row in enumerate(zip(*factors, strict=True)):
            none, paths, _ = review.spans(row)
            idle, live, p = study.timed.adjust(none, paths, weights)
            raw = s[:, i, g]
            checked = review.policy(p, raw)[0][:, 0]
            full = np.broadcast_to(
                (raw[..., 1:] - raw[..., :1]).transpose(0, 2, 1)[:, None], checked.shape
            )
            values[:, i, g], free[i, g] = limits(
                study.prepare_spans(idle, live), np.concatenate((checked, full))
            )
        print(v, perf_counter() - start, flush=True)
    result = {}
    for m, pair in zip(signals, zip(*np.split(values, 2), strict=True), strict=True):
        result[m] = {}
        for name, v in zip(("review", "full"), pair, strict=True):
            bounds = v.reshape(*base.shape, 2)
            forecast = np.asarray(doc["models"][m]["predictions"][name])
            assert np.all(bounds[..., 0] <= forecast + 1e-12) and np.all(
                forecast <= bounds[..., 1] + 1e-12
            )
            result[m][name] = bounds.tolist()
    return {
        "run": 1587,
        "parent": LOCK,
        "proofs": hashes,
        "free": free.reshape(*base.shape, 2).tolist(),
        "models": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(review.prior.digest(doc))
