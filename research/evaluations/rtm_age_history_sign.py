"""R1153–54. Symmetry limit for bits; learn sign frequencies using training only."""

import numpy as np
import rtm_age_history_match as check
import torch

audit, test = check.audit, check.test
PATH = test.root / "rtm-autoresearch-1154-choices.json.gz"
BINS = [1, 2, 4, 8, 16]


def ideal(p, n):
    r = max(p, 1 - p)
    return (sum(r**j for j in range(1, n + 1)) + (1 - r) * r ** (n - 1)) / n


def brute(p, n):
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    ones = bits.sum(1, keepdims=True) + 1 - 2 * bits
    return float((p**ones * (1 - p) ** (n - ones)).max(1).sum() / n)


def counts(z):
    table = np.ones((len(BINS) + 1, 2))
    i = np.searchsorted(BINS, abs(z), side="right")
    np.add.at(table, (i, (z > 0).astype(int)), 0.5 * (z != 0))
    return table


def learn():
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE
    rows = np.asarray(doc["train"]["x"])
    assert rows.shape == (128, 64, 16)
    change = test.prior.log_change(rows[:, -1])
    assert np.isfinite(change).all()
    return counts(change)


def ratio(table, x):
    z = np.log(x[..., 1]) - np.log(x[..., 0])
    idx = np.searchsorted(BINS, abs(z), side="right")
    sign = (z > 0).astype(int)
    return np.where(z == 0, 1, table[idx, 1 - sign] / table[idx, sign])


def policy(w, x, table):
    obs = check.cases(x)
    _, p, _ = check.decide(w, obs)
    m = ratio(table, obs)
    assert p.shape == (17, 17) and m.shape == (17, 16)
    out = {}
    for name, v in (
        ("combined", p[:, 1:] * m),
        ("path", p[:, 1:]),
        ("sign", m / 16),
        ("uniform", np.ones_like(m) / 16),
    ):
        intact = p[:, 0] if name in ("combined", "path") else np.ones(17)
        any_damage = v.sum(1) / (v.sum(1) + intact)
        choice = audit.ties(v / v.sum(1, keepdims=True))
        out[name] = {"prob": any_damage.tolist(), "choices": choice.tolist()}
    return out


def prepare():
    doc = audit.stream.verified(None, audit.stream.DIRECT)
    table = learn()
    rows = [policy(w, x, table) for _, _, w, x, _, _ in audit.blocks(doc)]
    results = []
    for p in (0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1):
        pred = ideal(p, 16)
        enum = brute(p, 16)
        assert abs(pred - enum) < 1e-12
        results.append({"p": p, "formula": pred, "exact": enum})
    return {
        "run": 1154,
        "inputs": test.direct.SOURCE,
        "source": audit.stream.DIRECT,
        "counts": table.tolist(),
        "bins": BINS,
        "symmetry": results,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc), doc["counts"])
