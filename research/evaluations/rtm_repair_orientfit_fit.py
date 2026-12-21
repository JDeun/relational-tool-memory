"""R7126. Learn orientation and request logits on the two older tool banks only."""

from itertools import combinations

import numpy as np
import rtm_repair_farbank_data as prev
from rtm_repair_reliant_kernel import _dot
from rtm_repair_tagbank_direct import _features

REG = "e6ace807474b0a66cf051308dcc3a0bcb8c5017f"
io, PINS = prev.io, prev.PINS
PAIRS = np.array(list(combinations(range(20), 2)), dtype=np.int64)
TRAIN = np.array([1, 1, -1, -1])
RIDGE = 0.005


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-orientfit-{label}.json"


DEST = file(7126, "fit")


def vote(x):
    return np.where(abs(x) <= 1e-12, 0.0, np.sign(x))


def responses(values, run):
    if values.shape != (8, 20) or len(set(values.flat)) != 160:
        raise ValueError("Expected distinct inputs within and across groups")
    out = np.array(
        [run(g, b, x) for g, group in enumerate(values) for x in group for b in (0, 1)]
    ).reshape(8, 20, 2)
    if (out[..., 0] == out[..., 1]).any():
        raise ValueError("Ambiguous endpoint")
    return out


def kernels(values, results):
    out = np.empty((8, 4, 40, 40))
    for g in range(8):
        rows = [
            _features(x, y)
            for x, answers in zip(values[g], results[g], strict=True)
            for y in answers
        ]
        for k, atoms in enumerate(zip(*rows, strict=True)):
            for i, left in enumerate(atoms):
                for j in range(i + 1):
                    out[g, k, i, j] = out[g, k, j, i] = _dot(left, atoms[j])
    return out


def separate(block):
    """Four support rows. Neither outcome of either input can be a query."""
    if block.shape != (4, 40, 40):
        raise ValueError("Incomplete input pairs")
    a = 2 * PAIRS
    support = np.column_stack([a, a + 1])
    keep = np.ones((190, 40), bool)
    keep[np.arange(190)[:, None], support] = False
    queries = np.nonzero(keep)[1].reshape(190, 36)
    gram = block[:, support[:, :, None], support[:, None, :]].transpose(1, 0, 2, 3)
    cross = block[:, queries[:, :, None], support[:, None, :]].transpose(1, 2, 0, 3)
    return gram, cross


def project(gram, cross, sign):
    weights = sign / abs(sign).sum()
    d = (gram * weights).sum(-1)
    center = (d * abs(weights)).sum(-1)
    denom = (d * weights).sum(-1)
    numer = (cross * weights).sum(-1) - center[:, None, :]
    return np.divide(
        numer,
        denom[:, None, :],
        out=np.zeros_like(numer),
        where=denom[:, None, :] > 1e-12,
    ).clip(-1, 1)


def orientation(gram):
    if gram.ndim != 4 or gram.shape[1:] != (4, 4, 4):
        raise ValueError("Expected four-channel paired histories")
    signs = np.array([[1, 0, -1, 0], [0, 1, 0, -1]])
    held = np.empty(gram.shape[:-1])
    for v in (0, 1):
        cols = np.array([1 - v, 3 - v])
        read = project(gram, gram[:, :, cols].transpose(0, 2, 1, 3), signs[v])
        held[:, :, cols] = read.transpose(0, 2, 1) * np.array([1, -1])
    diff = (gram[..., None, :] * signs).sum(-1)
    terms = np.einsum("bcij,ki->bckj", diff, signs)
    left, right = terms[..., 0, 0], terms[..., 1, 1]
    valid = (left > 4e-12) & (right > 4e-12)
    den = np.sqrt(np.where(valid, left * right, 1.0))
    cosine = np.where(valid, terms[..., 0, 1] / den, 0.0).clip(-1, 1)
    return np.concatenate([vote(held).mean(-1), held.mean(-1), cosine], axis=-1)


def design(gram, cross):
    signal = orientation(gram)
    x = project(gram, cross, TRAIN)
    return signal, np.concatenate(
        [x, vote(x), *(x * t[:, None, :] for t in np.split(signal, 3, axis=-1))],
        axis=-1,
    )


def encode(k):
    a, b = zip(*(design(*separate(block)) for block in k), strict=True)
    return np.stack(a), np.stack(b)


def solve(rows):
    """All rows already multiplied by their training label. No intercept."""
    z = rows.reshape(-1, rows.shape[-1])
    beta = np.zeros(z.shape[-1])
    for _ in range(40):
        p = 1 / (1 + np.exp(z @ beta))
        grad = RIDGE * beta - z.T @ p / len(z)
        if abs(grad).max() < 1e-12:
            return beta
        h = (z.T * (p * (1 - p))) @ z / len(z) + RIDGE * np.eye(z.shape[1])
        beta -= np.linalg.solve(h, grad)
    raise ValueError("Unconverged penalized fit")


def report():
    import rtm_repair_tagbank_tools as tools
    from rtm_repair_reliant_inputs import bank

    samples = np.stack([tools.bank(), bank()])
    outputs = np.stack([responses(x, tools.execute) for x in samples])
    tables = np.stack([kernels(x, y) for x, y in zip(samples, outputs, strict=True)])
    a, b = zip(*(encode(t) for t in tables), strict=True)
    alpha = solve(np.stack(a))
    beta = solve(np.stack(b) * np.tile([1, -1], 18)[:, None])
    return {
        "run": 7126,
        "registration": REG,
        "sources": [PINS[7096], PINS[7108]],
        "ridge": RIDGE,
        "layout": "Only R7096/R7108 operations. Every distinct support pair. Gram axes: bank, operation, channel, 40 outcomes (inputs alternating plus and minus). Learned alpha on [A,D,K], beta on [x,sign(x),xA,xD,xK]. All 36 other outputs queried separately. No learned intercept.",
    }, {
        "inputs": samples,
        "outputs": outputs,
        "gram": tables,
        "pair": PAIRS,
        "alpha": alpha,
        "beta": beta,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
