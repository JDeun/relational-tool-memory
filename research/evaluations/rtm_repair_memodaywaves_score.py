"""R9110. Enumerate all binary paths and score two-stage confirmations."""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_memodaywaves_policy as data


def integrate():
    # One representative order suffices by exchangeability. Every reply stream
    # has a unique assignment to the adaptively selected sites.
    groups = np.arange(64).reshape(8, 8)
    past = np.zeros(64, int)
    out = np.full((3, 2, 7), Fraction(0), object)
    mass = out.copy()
    for k in range(1, 8):
        for bits in product((0, 1), repeat=8):
            stream = iter(bits)
            result, record = data.inspect(
                past,
                groups,
                lambda sites, stream=stream: [next(stream) for i in sites],
                k,
            )
            covered = len(set(record[:, 0] // 8))
            ones = sum(bits)
            repeated = covered == 7
            positive = int(result.sum()) - ones
            for h, p in enumerate(map(Fraction, data.base.RATES)):
                weight = p**ones * (1 - p) ** (8 - ones)
                mass[h, 1, k - 1] += weight
                out[h, 1, k - 1] += weight * (positive * (1 - p) + (56 - positive) * p)
                if repeated and not bits[k]:
                    continue
                seen = ones - int(repeated)
                weight = p**seen * (1 - p) ** (covered - seen)
                mass[h, 0, k - 1] += weight
                out[h, 0, k - 1] += weight * (8 - covered) * 8 * p
    if not (mass == 1).all():
        raise ValueError("Incomplete probability mass")
    return out


def outcomes(raw, panel, labels):
    # A wrong orientation exchanges the two observed tenants.
    target = labels[None] ^ (1 - raw["past"][:, None]) ^ np.arange(2)[:, None, None]
    mismatch = (
        np.concatenate([raw["serial"], raw["decision"]], axis=3)
        != raw["change"][..., None, :]
    )
    columns = []
    for a in (1, 4, 0):
        original = (panel[a] == target).sum((0, -1))
        exchanged = (panel[a, ::-1] == target).sum((0, -1))
        columns.append(np.where(mismatch, exchanged, original).sum(-1))
    return mismatch.sum(-1), np.stack(columns, axis=-1)


def grade(raw, panel, labels, control):
    errors, hits = outcomes(raw, panel, labels)
    delta = (hits[..., 0:1, 0] - hits[..., 5:, 0]).mean(2)
    ix = np.random.default_rng(911005).integers(256, size=(4096, 256))
    weight = np.stack([np.bincount(row, minlength=256) for row in ix])
    samples = (weight @ delta.reshape(256, -1)).reshape(-1, 3, 7) / 256
    ci = np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=0), 0, -1)
    risk = integrate()
    expected = risk.sum(1) / 2
    cost = expected.astype(float) - control["expected"][:, 0:1]
    waits = np.array(
        [
            [(k + c - 1) // c + (8 - k + c - 1) // c for k in range(1, 8)]
            for c in (1, 2, 4, 7, 8)
        ]
    )
    passed = (
        cost[0, 6] <= 0.125
        and delta[:, 0, 6].mean() <= 3
        and ci[0, 6, 1] <= 3
        and waits[2, 6] <= 4
    )
    return {
        "errors": errors,
        "hits": hits,
        "loss": delta.mean(0),
        "ci": ci,
        "num": np.vectorize(lambda x: x.numerator)(risk),
        "den": np.vectorize(lambda x: x.denominator)(risk),
        "expected": expected.astype(float),
        "extra": cost,
        "waits": waits,
        "passed": np.array(passed),
    }


def report():
    from rtm_repair_memodaycheckcost_measure import read

    return {
        "run": 9110,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9075, 9078, 9104, 9109)],
        "seed": 911005,
        "layout": "Errors and hits in reference order (five R9094 controls, then widths 1..7), hits for internal, signed f and erased. Loss is internal adaptive minus internal waves. Exact risk numerators and denominators by change rate, regime, first width. Extra vs R9104. Waits by concurrency 1,2,4,7,8 and width. No network timing.",
    }, grade(
        data.read(9109),
        data.base.prev.read(9078)["pred"][0],
        data.base.prev.labels(),
        read(9104),
    )


if __name__ == "__main__":
    data.io.save(data.file(9110, "score"), *report())
