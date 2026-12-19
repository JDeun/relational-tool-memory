"""R1183–85. Query-level attribution under intact and corrupt retrieval."""

import argparse
import json

import numpy as np
import rtm_link_window as trial
import torch

test = trial.test


def collect(model, trained, digest):
    doc = test.b.fresh.read(trial.path(model, trained))
    assert test.digest(doc) == digest and doc["source"] == test.direct.SOURCE
    assert doc["model"] == model and doc["plans"] == trial.swap.audit.stream.DIRECT
    rows = list(trial.stream(model, trained))
    assert len(rows) == 256 and doc["blocks"] == [v[0] for v in rows]
    return rows


def metrics(pred, ref, y, ignore):
    a, b = pred[:, 0], pred[:, 1]
    clean = ref[:, 0]
    loss = (b - 2 * y * a + y * y).mean(1)
    target = (clean - y) ** 2
    normal = loss if ignore else target.mean(1)
    dist = (b - 2 * clean * a + clean**2).mean(1)
    assert min(loss.min(), dist.min()) >= -1e-12
    return np.stack([normal, loss, (normal + loss) / 2, dist])


def compare(rows, primary, controls):
    def ordered(k):
        return np.array(rows[k]["orders"])

    contrasts = {}
    for name in sorted(controls):
        x = ordered(name) - ordered(primary)
        contrasts[name] = {"gain": float(x.mean()), "wins": int((x > 1e-12).sum())}
    harm = rows[primary]["mean"]["clean"] - rows["keep"]["mean"]["clean"]
    good = abs(harm) <= 1e-10 and all(
        v["gain"] >= 0.0005 and v["wins"] >= 24 for v in contrasts.values()
    )
    return {"primary": primary, "pass": good, "cleanHarm": harm, "contrasts": contrasts}


def evaluate(base, inputs, model=None, trained=False, extra=None):
    direct = set(base[0][1])
    ps = {"pairs": [], "mixed": []}
    repeated = 0
    drift = 0.0
    for i, (meta, pred, ref) in enumerate(base):
        idx = np.array(meta["ids"])
        repeated += sum(meta["repeated"])
        drift = max(drift, meta["drift"])
        if model:
            b, more, truth = extra[i]
            assert all(
                meta[k] == b[k] for k in ("seed", "ids", "reference", "repeated")
            )
            np.testing.assert_array_equal(ref, truth)
            pred = pred | more
        y = inputs[idx].T
        ps["pairs" if idx[0] < 128 else "mixed"].append(
            {k: metrics(v, ref, y, k == "ignore") for k, v in pred.items()}
        )
    previous = json.loads(
        (test.root / "rtm-autoresearch-1176-direct.json").read_bytes()
    )
    if model and not trained:
        prior = json.loads(
            (test.root / f"rtm-autoresearch-1178-{model}.json").read_bytes()
        )
    results = {}
    fields = ["clean", "swap", "equal", "drift"]
    for k, blocks in ps.items():
        out = {}
        assert len(blocks) == 128
        for name in blocks[0]:
            arr = np.stack([b[name] for b in blocks])
            avg = arr.mean(0)
            if name in direct or not trained:
                old = (previous if name in direct else prior)[k]["policies"][name][
                    "mean"
                ]
                np.testing.assert_allclose(
                    avg[:, -1],
                    [old[x] for x in fields[:3] + ["driftSwap"]],
                    rtol=0,
                    atol=1e-12,
                )
            out[name] = {
                "mean": dict(zip(fields, avg.mean(1).tolist(), strict=True)),
                "byStep": dict(zip(fields, avg.tolist(), strict=True)),
                "orders": arr[:, 2].reshape(32, 4, 32).mean((1, 2)).tolist(),
            }
        main = (model or "codebook") + "_value"
        controls = (
            (direct | {model + "_hit"}) if model else {"keep", "no_bit", "codebook_hit"}
        )
        results[k] = {"rows": out, **compare(out, main, controls)}
    return {
        "run": 1185 if trained else 1184 if model else 1183,
        "model": model,
        "newTargets": 0,
        "repeatedSlots": repeated,
        "totalSlots": 256 * 32 * 16,
        "restoreError": drift,
        "pass": all(a["pass"] for a in results.values()),
        **results,
    }


def labels():
    data = test.data.score.controls()
    return np.concatenate(
        [data[k][1].reshape(-1, 64)[:, 32:] for k in ("pairs", "mixed")]
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", required=True)
    parser.add_argument("--model", choices=test.prior.MODELS)
    parser.add_argument("--digest")
    parser.add_argument("--trained", action="store_true")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.digest) and (args.model or not args.trained)
    base = collect(None, False, args.direct)
    extra = collect(args.model, args.trained, args.digest) if args.model else None
    doc = evaluate(base, labels(), args.model, args.trained, extra)
    test.b.decoder.print_report(doc | {"direct": args.direct, "choices": args.digest})
