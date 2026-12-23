"""R9127. Recreate geometry, independent service path audit and explicit branch scores."""

import numpy as np
import rtm_repair_memodaywal_data as data
from rtm_repair_memodayreflect_fit import labels
from rtm_repair_memodaywal_audit import audit
from rtm_repair_memodaywal_bound import bounds


def check(obs, policy, previous, truth, result):
    eq = np.testing.assert_array_equal
    audit(obs | policy, previous)
    for w in range(8):
        gen = np.random.default_rng(9124000 + w)
        ranks = gen.permutation(32)
        windows = gen.permutation(np.arange(1, 32))
        orient = gen.integers(2, size=31)
        history = [(ranks >= k) != x for k, x in zip(windows, orient, strict=True)]
        eq(history, obs["history"][w])
        index = gen.integers(32, size=32)
        fresh = gen.permutation(32)
        for n in range(64):
            line = (ranks >= (n % 32) + 1) != (n // 32)
            exception = line.copy()
            exception[index[n % 32]] ^= True
            moved = (fresh >= (n % 32) + 1) != (n // 32)
            eq(obs["change"][w, :, n], [line, exception, moved])
    actual = obs["change"].astype(bool)[..., None, :]
    predicted = policy["decision"].astype(bool)
    errors = (predicted != actual).sum(-1)
    eq(result["errors"], errors)
    eq(result["restored"], (~predicted & ~actual).sum(-1))
    eq(result["current"], (predicted & actual).sum(-1))
    eq(errors + result["restored"] + result["current"], np.full(errors.shape, 32))
    # Explicit, vectorized tenant indexing within each policy. A change
    # swaps which measured branch to read, while the target flips with truth.
    correct = (previous["direction"][0, :, :, None] > 0) == truth
    for j, a in enumerate((0, 7, 1)):
        outcomes = np.zeros_like(errors)
        for i in range(32):
            part = slice(2 * i, 2 * i + 2)
            measured = previous["pred"][0, a, :, part]
            selected = np.where(
                predicted[..., i, None, None, None], measured[::-1], measured
            )
            target = correct[:, part] ^ actual[..., i, None, None, None]
            outcomes += np.count_nonzero(selected == target, axis=(-1, -2, -3))
        eq(result["hits"][..., j], outcomes)
    eq(result["hits"][..., 2], np.full(errors.shape, 256))
    theory = bounds()
    avg = errors[:, 0].mean((0, 1))
    eq(avg[[0, 1, 3]], [theory["three"], theory["two"], 16])
    eq(result["structural"], True)
    total = result["hits"][:, 0, :, :, 0].sum((0, 1))
    eq(result["useful"], all(total[0] >= total[j] + 8 * 512 for j in (2, 3)))
    return theory | {"reproduced": np.array(True), "useful": result["useful"]}


def report():
    return {
        "run": 9127,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9124, 9125, 9126)],
        "layout": "Reconstructed line history, query schedule and action branches. Exact uniform minimum errors, paths distinguishable in two waves, optimal first observation sites, and serial information bound under a single change point.",
    }, check(
        data.read(9124),
        data.read(9125),
        data.previous.read(9121),
        labels(),
        data.read(9126),
    )


if __name__ == "__main__":
    data.io.save(data.file(9127, "verify"), *report())
