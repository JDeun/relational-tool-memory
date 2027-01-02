"""R1190–91. Transfer fixed audit allocation to unopened timing panels."""

import argparse

import numpy as np
import rtm_age_history_panel_score as panel
import rtm_link_allocation as audit
import torch

test, t, swap = audit.test, audit.trial, audit.swap
seal = panel.seal
I, J = swap.I, swap.J
DIRECT = test.root / "rtm-autoresearch-1190-allocation.json.gz"
INTERNAL = test.root / "rtm-autoresearch-1191-allocation.json.gz"


def scores(obs, u, v, f, code, base):
    q = 1 / (1 + (1 - f) / f * np.exp(-obs))
    p = u + (v - u) * q
    is_unique = (obs[:, :, None] == obs[:, None, :]).sum(2) == 1
    diff = (q[:, I] - q[:, J]) ** 2
    left = diff * (v - u)[I] ** 2
    right = diff * (v - u)[J] ** 2
    a = left + is_unique[:, J] * right
    b = right + is_unique[:, I] * left
    sel = {}

    def add(name, w, scale=1.0):
        z = (w * a) @ t.LEFT + (w * b) @ t.RIGHT
        sel[name] = (z.max(1) * scale, swap.audit.ties(z))

    if base:
        add("no_bit", 1 / 120, 0.5)
    z = swap.encode(obs)
    for n, (bits, table) in code.items():
        ratio = (
            table[bits[I], z[:, J]]
            * table[bits[J], z[:, I]]
            / (table[bits[I], z[:, I]] * table[bits[J], z[:, J]])
        )
        add(n + "_value", ratio / (120 + ratio.sum(1, keepdims=True)))
    return p, sel


def corrected(log, actions):
    # Truth is used only for the outcome of a scheduled original lookup.
    single = (log[:, None] == log[None, :]).sum(1) == 1
    choice = actions[1:]
    idx = np.arange(120)
    x = choice[idx, I]
    y = choice[idx, J]
    return (x + y * single[J])[:, None] * t.LEFT + (y + x * single[I])[
        :, None
    ] * t.RIGHT


def allocate(groups, logs):
    pred = np.stack([p for p, _ in groups])
    raw = t.old.moments(pred)
    delta = raw[:, :, :1] - raw[:, :, 1:]
    result = {}
    proof = {}
    for n in groups[0][1]:
        values, actions = map(np.stack, zip(*(g[1][n] for g in groups), strict=True))
        sel = audit.lottery(values, audit.MASS)
        fix = np.stack([corrected(l, a) for l, a in zip(logs, actions, strict=True)])
        keep = (raw * audit.MASS[:, None]).sum(2)
        full = (delta * fix).mean(2) / 2
        targeted = (delta * fix * sel[:, 1:, None]).mean(2) / 2
        result[n] = np.stack([keep, keep + full, keep + full / 4, keep + targeted])
        proof[n] = [t.old.study.sha(a) for a in (values, actions, sel)]
    return result, proof


def generate(internal=False):
    obs, _, x, base = seal.inputs()
    src = test.b.fresh.read(panel.prep.DIRECT)
    assert test.digest(src) == panel.DIRECT and src["observations"] == test.digest(obs)
    data = test.b.fresh.read(test.data.PATH)
    assert test.digest(data) == test.direct.SOURCE
    train = test.prior.log_change(np.array(data["train"]["x"])[:, 32:]).reshape(128, 32)
    stored, key = t.codes(None, False)
    training = {k: b for k, (b, _) in stored.items()}
    x = x.reshape(256, 64, 16)
    log = test.prior.log_change(x).reshape(256, 64)
    sign = (log[:, 31] > 0).astype(int)
    if internal:
        _, models, main = seal.load()
        assert all(row["valid"] for row in models.values())
        signals = panel.prep.signals(x.reshape(8, 32, 64, 16), base, True)
        bits = {m: panel.prep.bit.bits(log, s) for m, s in signals.items()}
        training = {m: training["off"] for m in bits}
    else:
        main = None
        meta = test.b.fresh.read(t.old.trial.study.PATH)["rows"]
        bits = {
            "off": sign,
            "threshold": (log[:, 31] > meta["threshold"]["fit"]["cut"]).astype(int),
            "codebook": np.array(meta["codebook"]["fit"]["code"])[
                swap.encode(log[:, 31])
            ],
        }
    z = 2 * x[:, 32:].reshape(256, 32, 2, 4, 2)
    f = z[0, :, 0, 1:].sum((1, 2))
    assert np.all((0 < f) & (f < 1))
    np.testing.assert_allclose(z[:, :, 0, 1:].sum((2, 3)) - f, 0, atol=1e-12, rtol=0)
    u = z[:, :, 0, 0, 1] / (1 - f)
    v = z[:, :, 0, 1:, 1].sum(2) / f
    rows = {}
    for condition, prior in src["panels"].items():
        ids = np.array(prior["indices"])
        np.testing.assert_array_equal(sign[ids], prior["bits"]["off"])
        series = []
        for first, second in zip(
            prior["blocks"][::2], prior["blocks"][1::2], strict=True
        ):
            assert first["seed"] == second["seed"]
            order = np.array([p[k] for p in (first, second) for k in ("past", "after")])
            np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(64))
            slots = ids[order]
            predictions = []
            checks = []
            repeats = 0
            for i in range(32):
                tables = {
                    n: t.lookup(tr, swap.encode(train[:, i]))
                    for n, tr in training.items()
                }
                groups = []
                logs = log[slots, 32 + i]
                for b, l in zip(slots, logs, strict=True):
                    repeats += 16 - len(np.unique(l))
                    code = {n: (links[b], tables[n]) for n, links in bits.items()}
                    g = scores(
                        np.vstack([l, l[swap.INDEX]]),
                        u[b, i],
                        v[b, i],
                        f[i],
                        code,
                        not internal,
                    )
                    np.testing.assert_allclose(
                        g[0][0], base.reshape(256, 64)[b, 32 + i], atol=1e-10, rtol=0
                    )
                    groups.append(g)
                out, record = allocate(groups, logs)
                predictions.append(out)
                checks.append(record)
            values = {
                n: np.stack([p[n] for p in predictions]).tolist()
                for n in predictions[0]
            }
            series.append(
                {
                    "seed": first["seed"],
                    "slots": slots.tolist(),
                    "duplicates": repeats,
                    "audit": checks,
                    "moments": values,
                }
            )
        assert len(series) == 32
        rows[condition] = series
    return {
        "run": 1191 if internal else 1190,
        "direct": key,
        "panel": panel.DIRECT,
        "main": main,
        "bits": {k: b.tolist() for k, b in bits.items()},
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--internal", action="store_true")
    flag = parser.parse_args().internal
    path = INTERNAL if flag else DIRECT
    assert not path.exists() and not any(
        seal.target(v).exists() for v in seal.panel.VERSIONS
    )
    doc = generate(flag)
    test.b.fresh.write(path, doc)
    assert doc == test.b.fresh.read(path)
    print(path, test.digest(doc))
