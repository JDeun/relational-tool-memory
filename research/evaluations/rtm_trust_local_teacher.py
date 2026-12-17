"""R1378–79. Learn trust from the verified source only during training."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_local_interaction_score as previous
import torch

run, fit, b = previous.run, previous.fit, previous.b
data, digest = fit.data, fit.digest
PATH = data.root / "rtm-autoresearch-1379-teacher.json.gz"
INPUT = data.root / "rtm-autoresearch-1378-teacher.json.gz"


def teacher(a, c, matched):
    assert matched.dtype == bool and a.shape == c.shape == (*matched.shape, 64)
    assert min(a.min(), c.min()) >= 0 and max(a.max(), c.max()) <= 1
    y = np.where(matched[..., None], a, c)
    q = np.random.default_rng(137801).random(a.shape)
    np.testing.assert_allclose(
        (q * a + (1 - q) * c - y) ** 2,
        (a - c) ** 2 * (q - matched[..., None]) ** 2,
        atol=1e-14,
        rtol=0,
    )
    return y


def prepare():
    obs = b.fresh.read(data.blind.tx.trial.PATH)
    assert digest(obs) == data.blind.LOCK
    flags = []
    for i, item in enumerate(obs["entries"]):
        with data.blind.trial.fresh.active(item["version"]):
            _, _, match = data.plan.panel.source.plan.paths.audit.assignment(i, item)
            np.testing.assert_array_equal(match, item["matched"])
            flags.append(match)
    flags = np.asarray(flags, bool)
    assert flags.shape == (8, 32) and (flags.reshape(-1, 16).sum(1) == 8).all()
    blind = b.fresh.read(data.blind.PATH)
    assert digest(blind) == data.TRAIN
    a, c = (np.array(blind["predictions"][k]) for k in ("force", "ignore"))
    target = teacher(a, c, flags)
    np.testing.assert_allclose(
        target,
        [e["predictions"]["age_both"] for e in obs["entries"]],
        atol=1e-10,
        rtol=0,
    )
    return {
        "run": 1378,
        "inputs": fit.LOCK,
        "source": data.blind.LOCK,
        "flags": flags.tolist(),
        "y": target.ravel().tolist(),
    }


def replace(doc, answers):
    assert len(answers["y"]) == len(doc["train"]["x"])
    return {
        "train": {
            "x": doc["train"]["x"],
            "odds": doc["train"]["odds"],
            "y": answers["y"],
        },
        "held": doc["held"],
        "order": doc["order"],
    }


def learn(doc, fn):
    x, odds = fit.make(doc["train"])
    y = torch.as_tensor(doc["train"]["y"], dtype=torch.float32)
    assert y.shape == odds.shape and ((y >= 0) & (y <= 1)).all()
    order = torch.tensor(doc["order"], dtype=torch.long)
    assert order.shape == (256, fit.BATCH)
    for epoch in order.reshape(2, -1):
        assert torch.equal(epoch.sort().values, torch.arange(16384))
    w = torch.zeros((8, 8), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    loss = []
    start = perf_counter()
    for i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        z = fn(x[idx], w)
        if i == 0:
            assert z.abs().max() <= 1e-6
        p = fit.predict(x[idx], odds[idx], z)
        err = (p - y[idx]).square().mean()
        err.backward()
        assert w.grad.isfinite().all()
        opt.step()
        loss.append(float(err.detach()))
    assert w.isfinite().all() and w.norm() > 0
    return w.detach(), loss, perf_counter() - start


def arm_fit(doc, fn):
    w, loss, seconds = learn(doc, fn)
    x, odds = fit.make(doc["held"])
    p, s, read = fit.infer(x, odds, fn, w)
    print("train/read", seconds, read, flush=True)
    return {
        "matrix": w.tolist(),
        "loss": loss,
        "pred": p.tolist(),
        "s": s.tolist(),
        "seconds": [seconds, read],
    }, w


def network(doc, path):
    net = fit.qwen.Frozen(path)
    norms = net.ordinary()
    main, u, d, first = run.build(net, False)
    perm, _, _, second = run.build(net, True)
    arm, w = arm_fit(doc, main)
    scrambled, _ = arm_fit(doc, perm)
    x, s = fit.make(doc["held"])
    a = torch.tensor(arm["pred"])
    approx, raw, _ = fit.infer(x, s, lambda z, v: fit.direct("bilinear", z, v), w)
    off, empty, _ = fit.infer(x, s, main, torch.zeros_like(w))
    withdrawn = fit.predict(x, torch.full_like(s, -torch.inf), empty)
    restored, _, _ = fit.infer(x, s, main, w)
    test = {
        "off": float((off - fit.predict(x, s, torch.zeros_like(s))).abs().max()),
        "withdraw": float((withdrawn - (x[:, 3] + 1) / 2).abs().max()),
        "restore": float((restored - a).abs().max()),
        "empty": float(empty.abs().max()),
    }
    print("invariants", test, flush=True)
    valid = max(test.values()) <= 1e-6
    test["hook"] = run.hook(net, u, d, x, w, s, a)
    after = net.ordinary()
    test["ordinary"] = float((after - norms).abs().max())
    test["shape"] = list(norms.shape)
    assert all(not z.requires_grad and z.grad is None for z in net.model.parameters())
    valid = (
        valid
        and test["ordinary"] == 0
        and max(r["error"] for r in test["hook"]) <= 1e-5
    )
    return {
        "run": 1379,
        "source": fit.LOCK,
        "model": fit.qwen.checkpoint.MODEL,
        "revision": fit.qwen.checkpoint.REVISION,
        "basis": first,
        "scrambledBasis": second,
        "valid": valid,
        "checks": test,
        "outputs": {run.PRIMARY: arm, "rolled": scrambled},
        "controls": {
            "quadratic": approx.tolist(),
            "off": off.tolist(),
            "withdrawn": withdrawn.tolist(),
            "restored": restored.tolist(),
        },
        "quadraticSignal": raw.tolist(),
    }


def train(path):
    answers = prepare()
    if not INPUT.exists():
        b.fresh.write(INPUT, answers)
    assert b.fresh.read(INPUT) == answers
    print("targets", digest(answers), flush=True)
    doc = replace(fit.inputs(), answers)
    direct = {
        k: arm_fit(doc, lambda x, w, kind=k: fit.direct(kind, x, w))[0]
        for k in fit.KINDS
    }
    net = network(doc, path)
    old = b.fresh.read(run.PATH)
    assert digest(old) == previous.LOCK
    for k in ("basis", "scrambledBasis"):
        np.testing.assert_array_equal(net[k]["basis"], old[k]["basis"])
        np.testing.assert_array_equal(net[k]["eigenvalues"], old[k]["eigenvalues"])
    net["run"] = 1379
    net["teacher"] = digest(answers)
    return {
        "run": 1379,
        "teacher": digest(answers),
        "inputs": fit.LOCK,
        "network": net,
        "arithmetic": direct,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = train(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(
        digest(doc),
        doc["network"]["valid"],
        max(v["error"] for v in doc["network"]["checks"]["hook"]),
    )
