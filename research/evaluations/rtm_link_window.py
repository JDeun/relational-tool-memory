"""R1183–85. Retain one bit, audit at query time, allow duplicate records."""

import argparse
import json

import numpy as np
import rtm_link_internal as internal
import rtm_link_recall as old
import torch

test, swap = old.test, old.swap
I, J = swap.I, swap.J
LEFT, RIGHT = np.eye(16)[I], np.eye(16)[J]


def path(model, trained=False):
    tag = ("1185-" if trained else "1184-") + model if model else "1183"
    return test.root / f"rtm-autoresearch-{tag}-window.json.gz"


def codes(model, trained):
    source = test.b.fresh.read(old.trial.study.PATH)
    assert test.digest(source) == old.trial.score.LOCK
    rows = source["rows"]
    if trained:
        assert model
        data = internal.study.source()
        proof = test.b.fresh.read(internal.raw(model))
        flags, _ = internal.verify(model, data, proof)
        return {model: (flags[:128], flags[128:])}, test.b.decoder.sha256_file(
            internal.raw(model)
        )
    if not model:
        return {
            n: (np.asarray(rows[n]["train"]), np.asarray(rows[n]["bits"]))
            for n in ("off", "codebook", "threshold")
        }, old.trial.score.LOCK
    # R1159 uses the unadjusted training sign table for every transferred bit.
    key = json.loads((test.root / f"rtm-autoresearch-1159-{model}.json").read_bytes())[
        "forecast"
    ]
    bits = old.trial.study.data.previous.read(model, key)[model]["bits"]
    return {model: (np.asarray(rows["off"]["train"]), np.asarray(bits))}, key


def lookup(tr, cat):
    tab = np.ones((2, 12))
    np.add.at(tab, (tr, cat), 0.5)
    return tab


def choose(obs, u, v, f, code, include_base):
    # No episode ID and no truth or matching key besides the stored bit.
    q = 1 / (1 + (1 - f) / f * np.exp(-obs))
    p = u + (v - u) * q
    diff = (q[:, I] - q[:, J]) ** 2
    left = diff * (v - u)[I] ** 2
    right = diff * (v - u)[J] ** 2
    unique = (obs[:, :, None] == obs[:, None, :]).sum(-1) == 1
    score_i = left + unique[:, J] * right
    score_j = right + unique[:, I] * left

    def select(w):
        return swap.audit.ties((w * score_i) @ LEFT + (w * score_j) @ RIGHT)

    actions = {}
    if include_base:
        actions.update(no_bit=select(1 / 120), uniform=np.full_like(p, 1 / 16))
    z = swap.encode(obs)
    for k, (bits, table) in code.items():
        a = table[bits[I], z[:, J]] * table[bits[J], z[:, I]]
        b = table[bits[I], z[:, I]] * table[bits[J], z[:, J]]
        w = a / b
        w /= 120 + w.sum(1, keepdims=True)
        actions[k + "_hit"] = swap.audit.ties(w @ swap.MASK)
        actions[k + "_value"] = select(w)
    return p, actions


def block(log, u, v, f, code, include_base):
    obs = log[swap.INDEX]
    p, actions = choose(obs, u, v, f, code, include_base)
    clean = u + (v - u) / (1 + (1 - f) / f * np.exp(-log))
    # Exact response to one raw-record check, integrated over the random ties.
    r = np.arange(120)
    unique = (log[:, None] == log[None, :]).sum(1) == 1
    base = old.moments(p)
    ref = old.moments(clean)
    delta = ref[:, None] - base
    out = {}
    if include_base:
        out["keep"] = base.mean(1)
        out["ignore"] = old.moments(u + (v - u) * f)
    for name, a in actions.items():
        l = a[r, I]
        h = a[r, J]
        pi = l + h * unique[J]
        pj = h + l * unique[I]
        out[name] = (
            base.mean(1)
            + ((delta[:, r, I] * pi) @ LEFT + (delta[:, r, J] * pj) @ RIGHT) / 120
        )
    return out, actions, ref, int((~unique).sum())


def stream(model=None, trained=False):
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE and set(doc["held"]) == {"x"}
    plans = test.b.fresh.read(old.study.archive(None))
    assert test.digest(plans) == swap.audit.stream.DIRECT
    link, key = codes(model, trained)
    train = test.prior.log_change(np.array(doc["train"]["x"])[:, 32:]).reshape(128, 32)
    x = np.array(doc["held"]["x"])[:, 32:]
    logs = test.prior.log_change(x).reshape(192, 32)
    z = 2 * x.reshape(192, 32, 2, 4, 2)
    f = z[0, :, 0, 1:].sum((1, 2))
    assert np.all((0 < f) & (f < 1))
    np.testing.assert_allclose(z[:, :, 0, 1:].sum((2, 3)) - f, 0, rtol=0, atol=1e-12)
    u = z[:, :, 0, 0, 1] / (1 - f)
    v = z[:, :, 0, 1:, 1].sum(2) / f
    truth = z[:, :, 1, :, 1].sum(2)
    tables = [
        {n: lookup(tr, swap.encode(train[:, t])) for n, (tr, _) in link.items()}
        for t in range(32)
    ]
    for plan in plans["plans"]:
        order = np.array(plan["layouts"]["blocked"]["order"])
        for ids in np.array(plan["take"])[order].reshape(8, 16):
            results = []
            choices = []
            refs = []
            repeated = []
            for t, table in enumerate(tables):
                code = {n: (bits[ids], table[n]) for n, (_, bits) in link.items()}
                out, act, ref, count = block(
                    logs[ids, t], u[ids, t], v[ids, t], f[t], code, not model
                )
                results.append(out)
                choices.append(act)
                refs.append(ref)
                repeated.append(count)
            p = {n: np.stack([row[n] for row in results]) for n in results[0]}
            a = {n: np.stack([row[n] for row in choices]) for n in choices[0]}
            ref = np.stack(refs)
            drift = float(abs(ref[:, 0] - truth[ids].T).max())
            assert drift <= 1e-10
            assert all((y[:, 1] - y[:, 0] ** 2).min() >= -1e-12 for y in p.values())
            assert repeated[-1] == 0
            meta = {
                "seed": plan["seed"],
                "ids": ids.tolist(),
                "drift": drift,
                "repeated": repeated,
                "source": key,
                "audit": {n: old.study.sha(y) for n, y in a.items()},
                "moments": {n: old.study.sha(y) for n, y in p.items()},
                "reference": old.study.sha(ref),
            }
            yield meta, p, ref


def generate(model=None, trained=False):
    blocks = [meta for meta, _, _ in stream(model, trained)]
    assert len(blocks) == 256
    return {
        "run": 1185 if trained else 1184 if model else 1183,
        "model": model,
        "blocks": blocks,
        "source": test.direct.SOURCE,
        "plans": swap.audit.stream.DIRECT,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    parser.add_argument("--trained", action="store_true")
    a = parser.parse_args()
    dest = path(a.model, a.trained)
    assert not dest.exists()
    doc = generate(a.model, a.trained)
    test.b.fresh.write(dest, doc)
    print(a.model, test.digest(doc))
