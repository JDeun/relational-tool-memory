"""R5377. Transfer frozen pooled trust and collect diagnostic quadratic coefficients."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_matched as matched
import torch

switch, gate, prior, f, blend = (
    matched.switch,
    matched.gate,
    matched.prior,
    matched.f,
    matched.blend,
)
REG = "82b352f7877c9a2095b2a59480a94f4b12d2c8aa"
LOCK = "91ab89f502383099ff6b0a8b3b9029b789d0710bda871e506538485907ad0efe"
OLD = "b4f98737c604f4628e0b814d352653158417c7645202a8e1712f560997985d34"
NAMES = (
    "pooled",
    *blend.NAMES[1:7],
    "pooledAlone",
    *("prev_" + k for k in matched.NAMES),
)
ARMS = ("internal", "direct", "other")
RAW = (0, 2, 4)
TABLE = (0, 2, 3)


def coefficients(ctx, z, o, y, use):
    keys, m = prior.features(ctx, torch.from_numpy(z))
    k = keys.numpy() + 24 * (~use)[None]
    u = m.numpy() - o
    d = z - m.numpy()
    r = y - o
    return k, np.stack([2 * r * u, u * u, 2 * r * d, 2 * u * d, d * d])


def reduce_terms(k, vals, weight):
    # One shared mixing rate per regime and one coefficient per trust cell.
    x = k.ravel()
    b = np.stack(
        [np.bincount(x, (v * weight).ravel(), minlength=48) for v in vals]
    ).reshape(5, 2, 24)
    return np.concatenate(
        [b[:2].sum(-1).T, b[2:].transpose(1, 0, 2).reshape(2, 72)], axis=1
    )


def value(rows, rates, mix=blend.FIXED):
    a = np.asarray(mix)[:, None]
    t = a * rates
    v = np.concatenate([a, -a * a, t, -a * t, -t * t], axis=1)
    return (rows * v).sum((-1, -2))


def restored(stats, rates):
    if rates.shape != (4, 24) or not ((rates >= 0) & (rates <= 1)).all():
        raise ValueError("Invalid frozen trust")
    gates = [prior.OrderTrust(np.asarray(s)) for s in stats]
    for g, r in zip(gates, rates, strict=True):
        g.rates.copy_(torch.from_numpy(r))
    return gates


class Study(matched.Study):
    def __init__(self, learned, selected, *args):
        super().__init__(learned, *args)
        self.new = restored(learned["moments"][1], np.array(selected["rates"]))
        self.terms = {}

    def measure(self, obs, raw, prev, one, y):
        h, _, q = obs[0]
        use = self.select[0]
        old = switch.predict(
            self.gates, obs, raw, prev, (np.ones_like(use), *self.select[1:])
        )
        ctx = prior.context(torch.from_numpy(obs[3]))
        base = matched.predicted(self.matched, ctx, raw, old)
        pred = matched.predicted(self.new, ctx, raw, old)
        a, ea = matched.paired(old, base, use, y[h, q])
        b, eb = blend.measure(pred, use, y[h, q])
        self.request_error = max(self.request_error, ea, eb)
        odds = old[:, switch.NAMES.index("odds")]
        self.current = [coefficients(ctx, raw[:, k], odds, y[h, q], use) for k in RAW]
        return np.concatenate([b[:, :7], b[:, [blend.NAMES.index("prior")]], a], 1)

    def projection(self, key, u, j, valid, mass, w, window):
        target = self.terms.setdefault(key, np.zeros((6, 2, 2, 3, 2, 74)))
        for l, (k, v) in enumerate(self.current):
            sub = k[:, valid]
            weighted = v[:, :, valid] * (mass * w / 5)
            for i, row in enumerate(window):
                if row.any():
                    target[i, u, j, l] += reduce_terms(sub, weighted, row)


def check(v, rows, selected, learned):
    odds = v[..., NAMES.index("prev_odds")]
    error = 0.0
    tables = [selected["rates"], learned["rates"][1], learned["rates"][0]]
    for l, u in enumerate(TABLE):
        names = (
            ("pooled", "prev_matched", "prev_old_blend")
            if l == 0
            else (ARMS[l], "prev_" + ARMS[l], "prev_old_" + ARMS[l])
        )
        for table, n in zip(tables, names, strict=True):
            expected = odds + value(rows[..., l, :, :], np.array(table[u]))
            error = max(error, float(abs(expected - v[..., NAMES.index(n)]).max()))
    for table, n in zip(
        tables, ("pooledAlone", "prev_matchedAlone", "prev_prior"), strict=True
    ):
        expected = odds + value(rows[..., 0, :, :], np.array(table[0]), (1.0, 1.0))
        error = max(error, float(abs(expected - v[..., NAMES.index(n)]).max()))
    return error


def report(path=f.ROOT / "rtm-autoresearch-5376-stream-shrinkage.json"):
    selected = matched.envelope.read(path, LOCK)
    learned = matched.envelope.read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", matched.LOCK
    )
    old = matched.envelope.read(
        f.ROOT / "rtm-autoresearch-5374-stream-matched.json", OLD
    )
    assert tuple(old["methods"]) == matched.NAMES
    study, ref, test, _ = gate.run_study(
        partial(Study, learned, selected),
        f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json",
    )
    assert (
        old["test"] == test
        and old["train"] == learned["train"] == ref["train"] == selected["train"]
    )
    assert old["hashes"] == study.reader.hashes
    error = study.request_error
    blocks, gains, terms = study.blocks, {}, {}
    for key, v in blocks.items():
        pop = study.population[key]
        g = study.windows[key] / pop[:, None, None, None]
        rows = study.terms[key] / pop[:, None, None, None, None, None]
        error = max(
            error, float(abs(v.mean(0) - g[0]).max()), check(g, rows, selected, learned)
        )
        for x, name in ((g, "gains"), (v, "blocks")):
            error = max(error, float(abs(x[..., 8:] - np.array(old[name][key])).max()))
        gains[key] = g
        terms[key] = rows
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 416
    comparison, losses = {}, {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), float(means[8]), old["comparison"][arm][2]]
        losses[arm] = sum(
            (v[1:, :, j, :] < -1e-12).sum((0, 1)) for v in gains.values()
        ).tolist()
    summary["pass"] = (
        summary["pass"]
        and all(v[0] == 0 for v in losses.values())
        and all(v[0] > v[2] for v in comparison.values())
    )
    lists = switch.past.allocation.lists
    return {
        "run": 5377,
        "registration": REG,
        "sources": [LOCK, matched.LOCK, OLD, switch.past.PACK],
        "test": test,
        "train": ref["train"],
        "hashes": study.reader.hashes,
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": switch.base.RATES,
        "windows": gate.direct.WINDOWS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "fixed": blend.FIXED,
        "blocks": lists(blocks),
        "gains": lists(gains),
        "comparison": comparison,
        "losses": losses,
        "error": error,
        "terms": lists(terms),
        "termArms": ARMS,
        "regimes": ["short", "other"],
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
