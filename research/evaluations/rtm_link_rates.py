"""R1188–89. Vary the true corruption frequency while holding all scores fixed."""

import argparse
import json

import numpy as np
import rtm_link_allocation as a
import torch

test, t = a.test, a.trial
GRID = np.linspace(0.0, 1.0, 4)
INV = np.linalg.inv(np.vander(GRID, 4, increasing=True))


def path(m):
    return test.root / (
        "rtm-autoresearch-1189-" + m + "-rates.json.gz"
        if m
        else "rtm-autoresearch-1188-rates.json.gz"
    )


def conditional(groups):
    forecasts, checks = a.allocate(groups)
    pred = np.stack([p for p, _ in groups])
    raw = t.old.moments(pred)
    delta = raw[:, :, :1] - raw[:, :, 1:]
    outputs = {}
    for name in forecasts:
        values, actions = map(np.stack, zip(*(g[1][name] for g in groups), strict=True))
        hit = (actions[:, 1:] * a.swap.MASK).sum(2)
        values_by_rate = []
        for r in GRID:
            prob = a.lottery(values, np.r_[1 - r, np.full(120, r / 120)])
            values_by_rate.append((delta * (hit * prob[:, 1:])[..., None]).mean(2))
        coeff = np.tensordot(INV, np.stack(values_by_rate), axes=1)
        keep, full, _, chosen = forecasts[name]
        at_half = 0.5 * np.tensordot(0.5 ** np.arange(4), coeff, axes=1)
        np.testing.assert_allclose(at_half, chosen - keep, atol=1e-12, rtol=0)
        outputs[name] = np.concatenate([(2 * (full - keep))[None], coeff])
    return outputs, forecasts, checks


def stream(m):
    prior = json.loads(
        (
            test.root
            / (
                f"rtm-autoresearch-1187-{m}.json"
                if m
                else "rtm-autoresearch-1186-direct.json"
            )
        ).read_bytes()
    )
    locked = test.b.fresh.read(a.path(m))
    key = prior["choices" if m else "direct"]
    assert test.digest(locked) == key
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE and set(doc["held"]) == {"x"}
    codes, source = t.codes(m, False)
    train = test.prior.log_change(np.array(doc["train"]["x"])[:, 32:]).reshape(128, 32)
    x = np.array(doc["held"]["x"])[:, 32:]
    logs = test.prior.log_change(x).reshape(192, 32)
    z = 2 * x.reshape(192, 32, 2, 4, 2)
    f = z[0, :, 0, 1:].sum((1, 2))
    u = z[:, :, 0, 0, 1] / (1 - f)
    v = z[:, :, 0, 1:, 1].sum(2) / f
    for meta in locked["blocks"]:
        assert meta["source"] == source
        slots = np.asarray(meta["ids"])
        seq = []
        for i in range(32):
            tab = {
                n: t.lookup(tr, a.swap.encode(train[:, i]))
                for n, (tr, _) in codes.items()
            }
            groups = []
            for ids in slots:
                links = {n: (bits[ids], tab[n]) for n, (_, bits) in codes.items()}
                l = logs[ids, i]
                groups.append(
                    a.scores(
                        np.vstack([l, l[a.swap.INDEX]]),
                        u[ids, i],
                        v[ids, i],
                        f[i],
                        links,
                        not m,
                    )
                )
            seq.append(conditional(groups))

        def stack(j, seq=seq):
            return {n: np.stack([row[j][n] for row in seq]) for n in seq[0][j]}

        def hashes(data):
            return {n: t.old.study.sha(v) for n, v in data.items()}

        assert (
            hashes(stack(1)) == meta["predictions"]
            and hashes(stack(2)) == meta["allocation"]
        )
        coeff = stack(0)
        yield (
            {
                "source": key,
                "seed": meta["seed"],
                "ids": meta["ids"],
                "coefficients": hashes(coeff),
            },
            coeff,
        )


def generate(m):
    rows = [meta for meta, _ in stream(m)]
    assert len(rows) == 64
    return {"run": 1189 if m else 1188, "model": m, "blocks": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    m = parser.parse_args().model
    assert not path(m).exists()
    doc = generate(m)
    test.b.fresh.write(path(m), doc)
    print(m, test.digest(doc))
