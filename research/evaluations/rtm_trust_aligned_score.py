"""R1216. Compare a single aligned memory read with matched and alternative policies."""

import argparse
import json

import numpy as np
import rtm_trust_aligned_paths as trial
import rtm_trust_prefix_score as earlier
import torch

root, plan, b = trial.root, trial.plan, trial.b
digest = trial.digest


def link(model, key):
    doc = b.fresh.read(trial.path(model))
    assert (
        digest(doc) == key
        and doc["model"] == model
        and doc["source"] == trial.gpu.DIGEST
    )
    if model:
        proof = b.fresh.read(root / f"rtm-autoresearch-1215-{model}.json.gz")
        original, _ = trial.internal.load_model(model)
        values, meta = trial.proof(
            model, proof, original, root / f"rtm-autoresearch-1041-{model}.json.gz"
        )
    else:
        data = b.fresh.read(trial.data.PATH)
        assert digest(data) == trial.gpu.DIGEST
        values, meta = trial.direct(data["held"]["x"])
    assert meta == doc["meta"] and doc["signals"] == {
        k: s.tolist() for k, s in values.items()
    }
    return doc


def analyze(metric, cut, arms, old, controls, y, phase):
    first = [v[metric] for v in old["paths"]]
    z = np.array([v["joint"] for v in first])
    p = z[:, :, :, 1].sum(2)
    c, f = z[:, :, 1:3].sum(3).transpose(2, 0, 1)
    r = np.divide(c, c + f, out=np.full_like(c, 0.5), where=c + f > 0)
    a, base = earlier.measures(p, r, y, phase)
    np.testing.assert_array_equal(a, controls[metric])
    scored = {}
    losses = {}
    direct = set()
    for doc in arms:
        paths = doc["paths"][f"{metric}_{cut}"]
        for k, signal in doc["signals"].items():
            if doc["model"] is None:
                direct.add(k)
            s = np.asarray(signal)[:, trial.data.ORDER.index((metric, cut))]
            changed = 0
            differences = 0
            for i, (x, ref) in enumerate(zip(paths, first, strict=True)):
                row = x[k]
                assert (
                    row["B"]["steps"] == row["D"]["steps"]
                    and row["C"]["steps"] == ref["steps"]
                )
                lookup = dict(
                    zip(
                        old["paths"][i]["all"]["steps"],
                        old["paths"][i]["all"]["replies"],
                        strict=True,
                    )
                )
                for v in row.values():
                    assert len(set(v["steps"])) == len(v["steps"]) == 8
                    assert [t for t in v["steps"] if t < cut] == [
                        t for t in ref["steps"] if t < cut
                    ]
                    assert [lookup[t] for t in v["steps"]] == v["replies"]
                n = len(set(ref["steps"]) - set(row["D"]["steps"]))
                changed += int(n > 0)
                differences += n
            scored[k] = {
                "changed": changed,
                "replaced": differences,
                "nonzero": int(np.count_nonzero(s)),
            }
            for mode in "BCD":
                q = p.copy()
                w = r.copy()
                q[:, cut:] = [x[k][mode]["p"] for x in paths]
                w[:, cut:] = [x[k][mode]["r"] for x in paths]
                loss, stats = earlier.measures(q, w, y, phase)
                del stats["late"]
                stats["suffix"] = float(loss[:, cut:].mean())
                losses[k + "_" + mode] = loss
                scored[k][mode] = stats
            scored[k]["effects"] = earlier.split(
                a, *(losses[k + "_" + m] for m in "BCD")
            )
    for k, row in scored.items():
        refs = controls | {
            j + "_" + m: losses[j + "_" + m]
            for j in sorted(direct)
            for m in "BCD"
            if (j, m) != (k, "D")
        }
        primary = losses[k + "_D"]
        best = min(refs, key=lambda j: refs[j].mean())
        vs = {j: earlier.prev.study.compare(t - primary, True) for j, t in refs.items()}
        row["best"] = best
        row["vs"] = vs
        row["vsZero"] = {
            j: base[j] - row["D"][j] for j in ("tool", "cause", "fault", "returned")
        }
        row["pass"] = all(v["pass"] for v in vs.values()) and all(
            v >= 0 for v in row["vsZero"].values()
        )
    del base["late"]
    return {"base": base, "arms": scored}


def report(direct, model=None, internal=None):
    docs = [link(None, direct)]
    if model:
        docs.append(link(model, internal))
    old = b.fresh.read(plan.PATH)
    more = b.fresh.read(earlier.prior.PATH)
    ref = json.loads((root / "rtm-autoresearch-1209-predictive.json").read_bytes())
    assert digest(old) == earlier.prev.LOCK and digest(more) == ref["forecasts"]
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    controls = {}
    for name, rec in ref["arms"].items():
        data = more if name in earlier.prior.NAMES else old
        x = np.array([v[name]["joint"] for v in data["paths"]])
        loss = (x[:, :, :, 1].sum(2) - y) ** 2
        assert abs(loss.mean() - rec["tool"]) < 1e-12
        controls[name] = loss
    results = {
        f"{k}_{cut}": analyze(k, cut, docs, old, controls, y, phase)
        for k, cut in trial.data.ORDER[2:]
    }
    return {
        "run": 1216,
        "direct": direct,
        "model": model,
        "internal": internal,
        "newTargets": 0,
        "pairs": 64,
        "results": results,
        "primary": model == "olmo-1b",
        "pass": results["active_32"]["arms"][model]["pass"] if model else None,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", required=True)
    parser.add_argument("--model", choices=trial.internal.MODELS)
    parser.add_argument("--internal")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.internal)
    b.decoder.print_report(report(args.direct, args.model, args.internal))
