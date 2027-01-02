"""R1381–96. Replay all frozen local trust heads without target responses."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_local_teacher_score as parent
import rtm_trust_unique_panel as panel
import torch

fit, b, digest = parent.fit, parent.b, parent.digest
interaction, prior = parent.learn.run, parent.prior
PATH = panel.root / "rtm-autoresearch-1381-models.json.gz"
PRIMARY = "interaction"


def frozen():
    paths = {
        "basic": (fit.PATH, prior.MODEL),
        "direct": (fit.DIRECT, prior.DIRECT),
        "cross": (interaction.PATH, parent.prev.LOCK),
        "teacher": (parent.learn.PATH, parent.LOCK),
    }
    docs = {}
    for k, (p, key) in paths.items():
        docs[k] = b.fresh.read(p)
        assert digest(docs[k]) == key
    return docs


def matrices(docs):
    table = {}
    for key in ("basic", "direct", "cross"):
        table.update(docs[key]["outputs"])
    teacher = docs["teacher"]
    table.update(
        {
            "teacher_" + k: v
            for k, v in (teacher["arithmetic"] | teacher["network"]["outputs"]).items()
        }
    )
    out = {k: torch.tensor(v["matrix"]) for k, v in table.items()}
    assert len(out) == 12 and all(
        w.shape == (8, 8) and w.isfinite().all() for w in out.values()
    )
    return out


def input_table(entries):
    data = {k: np.stack([e[k] for e in entries]) for k in ("x", "odds")}
    assert data["x"].shape == (16, 16, 64, 8) and data["odds"].shape == (16, 16, 64)
    x, s = fit.make(
        {"x": data["x"].reshape(-1, 8).tolist(), "odds": data["odds"].ravel().tolist()}
    )
    expected = np.stack([e["predictions"]["posterior"] for e in entries]).ravel()
    np.testing.assert_allclose(
        fit.predict(x, s, torch.zeros_like(s)).numpy(), expected, atol=1e-6, rtol=0
    )
    return x, s


@torch.no_grad()
def verify_hooks(net, x, s, matrices, u, d, preds):
    # For each fixed cohort choose the observation with the most disagreement,
    # independent of which record is linked and of the target response.
    idx = 1024 * torch.arange(16) + x[:, 5].reshape(16, 1024).argmax(1)
    results = []
    for indices in idx.split(4):
        z = x[indices]
        basic = net.full(z @ matrices["internal"]) - net.full(torch.zeros_like(z))
        saved = net.bases[False]
        net.bases[False] = u
        try:
            after = net.full(z)
            before = net.full(torch.zeros_like(z))
            signals = {"internal": basic}
            for k in (PRIMARY, "teacher_interaction"):
                w = z @ matrices[k] * d
                signals[k] = (
                    (net.full(z + w) - after) - (net.full(w) - before)
                ) / 8**0.5
        finally:
            net.bases[False] = saved
        for k, signal in signals.items():
            a = fit.predict(z, s[indices], signal)
            results.append(
                {
                    "ids": indices.tolist(),
                    "model": k,
                    "full": a.tolist(),
                    "error": float((a - preds[k][indices]).abs().max()),
                }
            )
    return results


def run(path, doc):
    x, s = input_table(doc["entries"])
    source = frozen()
    w = matrices(source)
    net = fit.qwen.Frozen(path)
    ordinary = net.ordinary()
    for swap in (False, True):
        np.testing.assert_array_equal(
            net.bases[swap].numpy(), source["basic"]["bases"][str(swap)]
        )
    main, u, d, first = interaction.build(net, False)
    shuffled, _, _, second = interaction.build(net, True)
    for k, res in (("basis", first), ("scrambledBasis", second)):
        assert (
            res["basis"]
            == source["cross"][k]["basis"]
            == source["teacher"]["network"][k]["basis"]
        )

    def single(z, m, swap=False):
        return net.contrast(z @ m, swap)

    calls = {
        "internal": single,
        "permuted": lambda z, m: single(z, m, True),
        "interaction": main,
        "rolled": shuffled,
        "teacher_interaction": main,
        "teacher_rolled": shuffled,
    }
    for prefix in ("", "teacher_"):
        for kind in fit.KINDS:
            calls[prefix + kind] = lambda z, m, k=kind: fit.direct(k, z, m)
    assert set(calls) == set(w)
    for label, model, kind in (
        ("tangent", "internal", "linear"),
        ("quadratic", "interaction", "bilinear"),
        ("teacher_quadratic", "teacher_interaction", "bilinear"),
    ):
        w[label] = w[model]
        calls[label] = calls[kind]
    preds, seconds, checks = {}, {}, {}
    for k, fn in calls.items():
        preds[k], _, seconds[k] = fit.infer(x, s, fn, w[k])
        print(k, seconds[k], flush=True)
    off = fit.predict(x, s, torch.zeros_like(s))
    preds["off"] = off
    preds["withdrawn"] = (x[:, 3] + 1) / 2
    for k in ("internal", PRIMARY, "teacher_interaction"):
        zero, empty, _ = fit.infer(x, s, calls[k], torch.zeros_like(w[k]))
        cleared = fit.predict(x, torch.full_like(s, -torch.inf), empty)
        restored, _, _ = fit.infer(x, s, calls[k], w[k])
        checks[k] = {
            "off": float((zero - off).abs().max()),
            "empty": float(empty.abs().max()),
            "withdraw": float((cleared - preds["withdrawn"]).abs().max()),
            "restore": float((restored - preds[k]).abs().max()),
        }
    hooks = verify_hooks(net, x, s, w, u, d, preds)
    after = net.ordinary()
    ordinary_delta = float((ordinary - after).abs().max())
    assert all(not a.requires_grad and a.grad is None for a in net.model.parameters())
    valid = (
        ordinary_delta == 0
        and max(r["error"] for r in hooks) <= 1e-5
        and max(max(q.values()) for q in checks.values()) <= 1e-6
    )
    assert len(preds) == 17
    return {
        "run": 1381,
        "inputs": digest(doc),
        "parents": {k: digest(v) for k, v in source.items()},
        "primary": PRIMARY,
        "revision": fit.qwen.checkpoint.REVISION,
        "checks": checks,
        "hooks": hooks,
        "seconds": seconds,
        "ordinary": ordinary_delta,
        "shape": list(ordinary.shape),
        "valid": valid,
        "predictions": {k: v.reshape(16, 16, 64).tolist() for k, v in preds.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    bundle = b.fresh.read(panel.DIRECT)
    start = perf_counter()
    out = run(args.checkpoint, bundle)
    b.fresh.write(PATH, out)
    assert b.fresh.read(PATH) == out
    print(digest(out), out["valid"], perf_counter() - start, flush=True)
