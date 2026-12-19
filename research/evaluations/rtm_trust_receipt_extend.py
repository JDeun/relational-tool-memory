"""R1485. Freeze horizon-based decisions alongside, without changing, the R1468 choices."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_horizon as learner
import rtm_trust_receipt_model as main
import torch

fit, plan, b, digest = learner.fit, learner.plan, learner.b, learner.digest
PATH = plan.trial.root / "rtm-autoresearch-1485-choice.json.gz"
PRIMARY = learner.PRIMARY


def decisions(raw, signals):
    base, sides, v = plan.split(raw["mass"], raw["forecast"])
    val = torch.tensor(v)
    zero = learner.actions(val, torch.zeros_like(val))
    np.testing.assert_array_equal(learner.choose(zero.numpy()), plan.choose(v))
    policies = {}
    assert set(signals) == set(learner.READ | learner.ABLATE)
    for k, s in signals.items():
        sig = torch.tensor(s, dtype=torch.float64)
        assert sig.shape == val.shape
        z = learner.actions(val, sig)
        a = learner.choose(z.numpy())
        policies[k] = {
            "actions": a.tolist(),
            "branches": digest(plan.paths(base, sides, a).tolist()),
        }
    return policies


def weights():
    doc = b.fresh.read(learner.PATH)
    assert (
        digest(doc)
        == "c92069c08d4d491f553a9c9c8640f351f32affdc6d891912f4658826b1fe87ed"
    )
    assert (
        doc["run"] == 1484
        and doc["inputs"] == fit.LOCK
        and doc["responses"] == fit.fit.LOCK
    )
    assert (
        doc["primary"] == PRIMARY
        and doc["revision"] == fit.fit.qwen.checkpoint.REVISION
    )
    assert set(doc["learned"]) == set(learner.READ)
    assert doc["shape"] == [6, 248320] and doc["ordinary"] == 0
    for v in doc["learned"].values():
        a = np.array(v["matrix"])
        assert a.shape == (8, 8) and np.isfinite(a).all() and np.linalg.norm(a) > 0
        assert len(v["trace"]) == 256 and np.isfinite(v["trace"]).all()
    return doc


@torch.no_grad()
def read(net, x, cache, learned):
    main_mat = torch.tensor(learned[PRIMARY]["matrix"])
    signals, times = {}, {}
    for k, kind in (learner.READ | learner.ABLATE).items():
        mat = torch.tensor(learned[k]["matrix"]) if k in learned else main_mat
        start = perf_counter()
        s = torch.cat(
            [
                fit.read(net, cache, x, idx, mat, kind)
                for idx in torch.arange(fit.N).split(128)
            ]
        )
        times[k] = perf_counter() - start
        print(k, times[k], flush=True)
        signals[k] = s.double().reshape(256, 64, 2).tolist()
    hooks = []
    for side, xx in enumerate(x.chunk(2)):
        sites = fit.parent.prev.sites(xx)
        idx = torch.tensor(sites) + side * fit.N
        q, ref, _, scale = (v[idx] for v in cache[fit.query.PRIMARY])
        m = fit.query.write.writes(x[idx], main_mat)
        empty = net.full(q, torch.zeros_like(m))
        s = (net.full(q, m) - empty) / scale
        err = float(
            np.max(
                np.abs(
                    s.numpy() - np.asarray(signals[PRIMARY]).reshape(-1, 2)[sites, side]
                )
            )
        )
        assert err <= 1e-5 and (empty - ref).abs().max() <= 1e-8
        hooks.append({"sites": sites, "error": err, "full": s.tolist()})
    return {"signals": signals, "seconds": times, "hooks": hooks}


def verify(doc, old, source):
    assert (
        doc["run"] == 1485
        and doc["inputs"] == digest(source)
        and doc["model"] == digest(old)
    )
    assert (
        doc["primary"] == PRIMARY
        and doc["ordinary"] == 0
        and doc["shape"] == [6, 248320]
    )
    raw = main.data.flatten(source["entries"])
    assert doc["policies"] == decisions(raw, doc["signals"])
    x = fit.features(raw)[0]
    for k in fit.fit.KINDS:
        key = "horizon_" + k
        mat = torch.tensor(old["learned"][key]["matrix"])
        calc = fit.fit.direct(k, x, mat)
        np.testing.assert_allclose(
            torch.stack(calc.chunk(2), 1).numpy(),
            np.asarray(doc["signals"][key]).reshape(-1, 2),
            rtol=0,
            atol=1e-6,
        )
    assert len(doc["hooks"]) == 2
    for side, h in enumerate(doc["hooks"]):
        assert (
            h["sites"] == fit.parent.prev.sites(x.chunk(2)[side]) and h["error"] <= 1e-5
        )
        np.testing.assert_allclose(
            h["full"],
            np.asarray(doc["signals"][PRIMARY]).reshape(-1, 2)[h["sites"], side],
            rtol=0,
            atol=1e-5,
        )


def run(path):
    _, source, _ = main.load()
    old = weights()
    raw = main.data.flatten(source["entries"])
    x = fit.features(raw)[0]
    net = fit.query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = fit.query.prepare(net, x)
    result = read(net, x, cache, old["learned"])
    assert torch.equal(before, net.net.ordinary())
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    out = {
        "run": 1485,
        "primary": PRIMARY,
        "model": digest(old),
        "inputs": digest(source),
        "shape": list(before.shape),
        "ordinary": 0,
        "reference": prep,
        **result,
        "policies": decisions(raw, result["signals"]),
    }
    verify(out, old, source)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), [r["error"] for r in doc["hooks"]])
