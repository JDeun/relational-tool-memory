"""R1193–94. One stored bit can affect group or within-group selection separately."""

import argparse
import json

import numpy as np
import rtm_link_allocation as a
import torch

t, test = a.trial, a.test


def archive(m):
    tag = "1194-" + m if m else "1193"
    return test.root / f"rtm-autoresearch-{tag}-split.json.gz"


def cross(groups):
    raw = t.old.moments(np.stack([p for p, _ in groups]))
    keep = (raw * a.MASS[:, None]).sum(2)
    delta = raw[:, :, :1] - raw[:, :, 1:]
    chance = {}
    hits = {}
    for n in groups[0][1]:
        value, action = map(np.stack, zip(*(g[1][n] for g in groups), strict=True))
        chance[n] = a.lottery(value, a.MASS)[:, 1:]
        hits[n] = (action[:, 1:] * a.swap.MASK).sum(2)

    def choose(g, h):
        return keep + (delta * (hits[h] * chance[g])[..., None]).mean(2) / 2

    out = {"keep": keep, "no_bit": choose("no_bit", "no_bit")}
    for n in chance:
        if n != "no_bit":
            bit = n.removesuffix("_value")
            out[bit + "_A"] = choose(n, "no_bit")
            out[bit + "_B"] = choose("no_bit", n)
            out[bit + "_AB"] = choose(n, n)
    return out


def source(m):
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
    doc = test.b.fresh.read(a.path(m))
    assert test.digest(doc) == prior["choices" if m else "direct"]
    return doc


def stream(m):
    ref = source(m)
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE and set(doc["held"]) == {"x"}
    codes, key = t.codes(m, False)
    train = test.prior.log_change(np.array(doc["train"]["x"])[:, 32:]).reshape(128, 32)
    x = np.array(doc["held"]["x"])[:, 32:]
    logs = test.prior.log_change(x).reshape(192, 32)
    z = 2 * x.reshape(192, 32, 2, 4, 2)
    f = z[0, :, 0, 1:].sum((1, 2))
    u = z[:, :, 0, 0, 1] / (1 - f)
    v = z[:, :, 0, 1:, 1].sum(2) / f
    for row in ref["blocks"]:
        assert row["source"] == key
        index = np.array(row["ids"])
        cache = []
        original = []
        for i in range(32):
            tables = {
                k: t.lookup(tr, a.swap.encode(train[:, i]))
                for k, (tr, _) in codes.items()
            }
            groups = []
            for ids in index:
                links = {n: (bit[ids], tables[n]) for n, (_, bit) in codes.items()}
                l = logs[ids, i]
                obs = np.vstack([l, l[a.swap.INDEX]])
                groups.append(a.scores(obs, u[ids, i], v[ids, i], f[i], links, True))
            actual = cross(groups)
            old, _ = a.allocate(groups)
            for n, p in old.items():
                tag = n.removesuffix("_value") + "_AB" if n != "no_bit" else n
                np.testing.assert_array_equal(actual[tag], p[-1])
                np.testing.assert_array_equal(actual["keep"], p[0])
            original.append(old)
            cache.append(actual)
        for n, digest in row["predictions"].items():
            assert t.old.study.sha(np.stack([v[n] for v in original])) == digest
        out = {n: np.stack([v[n] for v in cache]) for n in cache[0]}
        assert all(
            v.shape == (32, 2, 4, 16) and (v[:, 1] >= v[:, 0] ** 2 - 1e-12).all()
            for v in out.values()
        )
        yield (
            {
                "seed": row["seed"],
                "ids": row["ids"],
                "predictions": {n: t.old.study.sha(p) for n, p in out.items()},
            },
            out,
        )


def prepare(m):
    rows = [r for r, _ in stream(m)]
    assert len(rows) == 64
    return {
        "model": m,
        "run": 1194 if m else 1193,
        "prior": test.digest(source(m)),
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    m = parser.parse_args().model
    assert not archive(m).exists()
    doc = prepare(m)
    test.b.fresh.write(archive(m), doc)
    print(m, test.digest(doc))
