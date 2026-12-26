"""R1468–83. Build the 25 policies without opening a single test receipt."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_one_receipt as plan
import rtm_trust_receipt_panel as data
import torch

fit, trial, b, digest = plan.fit, plan.trial, plan.b, plan.digest
PATH = trial.root / "rtm-autoresearch-1468-choice.json.gz"


def load():
    source = b.fresh.read(data.DATA)
    orig = b.fresh.read(data.OBS)
    assert digest(orig) == source["observations"]
    assert data.validate(orig["entries"], source["entries"]) == orig["checks"]
    old = b.fresh.read(fit.PATH)
    assert (
        digest(old) == plan.LOCK and old["revision"] == fit.fit.qwen.checkpoint.REVISION
    )
    return orig, source, old


def freeze(state, signals):
    w, p = state["mass"], state["forecast"]
    assert set(signals) == set(plan.KINDS)
    base, sides, values = plan.split(w, p)
    np.testing.assert_allclose(sides, state["conditional"], atol=1e-9, rtol=0)
    scores = {"off": values}
    prior = torch.tensor(w)
    for k, s in signals.items():
        assert np.asarray(s).shape == (256, 64, 2) and np.isfinite(s).all()
        mass = fit.update(prior, torch.tensor(s))
        scores[k] = plan.split(mass.numpy(), p)[2]
    return {
        "policies": plan.freeze(scores, base, sides),
        "direct": base.tolist(),
        "conditional": sides.tolist(),
    }


@torch.no_grad()
def read(net, cache, inp, old):
    x, w, p = inp
    primary = torch.tensor(old["learned"][plan.PRIMARY]["matrix"])
    signals = {}
    times = {}
    for k in plan.KINDS:
        mat = torch.tensor(old["learned"][k]["matrix"]) if k in fit.READ else primary
        start = perf_counter()
        s = torch.cat(
            [
                fit.read(net, cache, x, idx, mat, (fit.READ | fit.ABLATE)[k])
                for idx in torch.arange(fit.N).split(128)
            ]
        )
        times[k] = perf_counter() - start
        print(k, times[k], flush=True)
        signals[k] = s.double().reshape(256, 64, 2).tolist()
    s = torch.tensor(signals[plan.PRIMARY], dtype=torch.float64).reshape(-1, 2)
    hooks, test = fit.checks(net, cache, inp, primary, s, fit.predict(w, p, s))
    return {"signals": signals, "seconds": times, "hooks": hooks, "test": test}


def verify(source, old, doc):
    assert (
        doc["run"] == 1468
        and doc["inputs"] == digest(source)
        and doc["model"] == plan.LOCK
    )
    state = data.flatten(source["entries"])
    assert (
        doc["primary"] == plan.PRIMARY
        and doc["ordinary"] == 0
        and doc["shape"] == [6, 248320]
    )
    assert (
        set(doc["test"]) == {"off", "withdraw", "empty", "restore", "swap"}
        and max(doc["test"].values()) <= 1e-6
    )
    assert all(doc[k] == v for k, v in freeze(state, doc["signals"]).items())
    x, w, p = fit.features(state)
    for k in ("pair_linear", "pair_bilinear", "pair_tanh"):
        mat = torch.tensor(old["learned"][k]["matrix"])
        direct = fit.fit.direct(fit.READ[k], x, mat)
        actual = torch.stack(direct.chunk(2), 1).reshape(256, 64, 2)
        np.testing.assert_allclose(actual.numpy(), doc["signals"][k], atol=1e-6, rtol=0)
    assert len(doc["hooks"]) == 2
    signals = torch.tensor(doc["signals"][plan.PRIMARY], dtype=torch.float64).reshape(
        -1, 2
    )
    pred = fit.predict(w, p, signals)
    for side, h in enumerate(doc["hooks"]):
        assert (
            h["sites"] == fit.parent.prev.sites(x.chunk(2)[side]) and h["error"] <= 1e-5
        )
        np.testing.assert_allclose(
            pred[h["sites"]].numpy(), h["full"], rtol=0, atol=1e-5
        )


def run(path):
    _, source, old = load()
    state = data.flatten(source["entries"])
    inp = fit.features(state)
    net = fit.query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = fit.query.prepare(net, inp[0])
    result = read(net, cache, inp, old)
    assert torch.equal(before, net.net.ordinary())
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    out = {
        "run": 1468,
        "primary": plan.PRIMARY,
        "inputs": digest(source),
        "model": plan.LOCK,
        "ordinary": 0,
        "shape": list(before.shape),
        "reference": prep,
        **result,
        **freeze(state, result["signals"]),
    }
    verify(source, old, out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    result = run(args.checkpoint)
    b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(digest(result), result["test"], [h["error"] for h in result["hooks"]])
