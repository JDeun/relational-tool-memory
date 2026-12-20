"""R5646. Replace the training teacher with the least-favorable mixture."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_minimax as minimax
import rtm_carry_online_budget_confirmation_source_retune as old

check, ref, prev = old.check, old.ref, old.prev
REG = "7290246bd45a9ed1659eb0a27e4fa0dd15afa754"
LOCK = "7ec5cdc0c39c53e4f4d8b2959276f1e55caa67545951fb58ab78640505c53c02"
DEST = check.ROOT / "rtm-autoresearch-5646-confirmation-source-protected.json"
RAW = DEST.with_suffix(".npz")
ARMS = old.ARMS


def compare(scores, base):
    if scores.shape != base.shape or not np.isfinite(base).all():
        raise ValueError("Need matched prior scores")
    flags = old.gates(scores)
    losses = scores[:, :2, :, :2]
    gains = losses[:, :, [ARMS.index("ignore")], :] - losses
    worst = losses.max(1)
    improved = base[:, :2, :, :2].max(1) - worst
    safe = (gains >= 0.0001).all((1, 3))
    better = safe & (improved > 0).all(-1)
    unique = better[:, 0] & (flags["advantages"][:, 2] > 0).all((1, 2))
    return {
        "safe": safe,
        "better": better,
        "unique": unique,
        "gains": gains,
        "worst": worst,
        "worstDelta": improved,
        "meanDelta": base[:, 2, :, :2] - scores[:, 2, :, :2],
        "advantages": flags["advantages"],
    }


def summarize(scores, base, replay):
    d, _ = old.summarize(scores, replay)
    metrics = compare(scores, base)
    for k in ("transfer", "unique", "transferCount", "uniqueCount"):
        del d[k]
    for k in ("safe", "better"):
        d[k + "Count"] = metrics[k].sum(0).tolist()
        d[k] = bool(metrics[k][:, 0].all())
    d["uniqueCount"] = int(metrics["unique"].sum())
    d["unique"] = d["uniqueCount"] == 3
    for k in ("worst", "worstDelta", "meanDelta"):
        d[k] = metrics[k].mean(0).tolist()
    return d, metrics


def train_targets(grid, rates):
    values = [minimax.prior(old.train.prior(grid, q)) for q in rates]
    return tuple(map(np.stack, zip(*values, strict=True)))


def report():
    prev.verify(old.DEST, LOCK)
    prev.verify(old.old.DEST, old.LOCK)
    prev.verify(ref.DEST, old.old.LOCK)
    _, data = check.load(0)
    price = float(data["cost"])
    doc = {
        "run": 5646,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "controls": old.CONTROLS,
        "laws": old.old.score.LAWS,
        "fields": old.old.score.FIELDS,
        "checkCost": price,
        "replay": old.REPLAY,
        "axes": {
            "scores": "seed law arm field",
            "mean": "law arm field",
            "theta": "seed firstSevenArms coefficient",
            "predictions": "seed arm row",
            "replay": "seed event id",
            "gains": "seed lawAB arm loss vs ignore",
            "worst": "seed arm loss, maximum over A and B",
            "worstDelta": "old worst minus new worst, seed arm loss",
            "meanDelta": "old minus new equal-law average, seed arm loss",
            "safe": "seed arm",
            "better": "seed arm",
            "unique": "seed",
            "advantages": "seed law control loss",
            "conditional": "seed trainingGroup",
            "counts": "seed row",
            "teacher": "seed row",
            "safeCount": "arm",
            "betterCount": "arm",
        },
    }
    with np.load(old.RAW) as f, np.load(ref.RAW) as base:
        grid, rates, counts = f["grid"], f["rates"], f["counts"]
        np.testing.assert_array_equal(rates, base["q"][1:])
        np.testing.assert_array_equal(counts, old.training(grid, rates)[0])
        alpha, target, conditional = train_targets(grid, rates)
        raw = {
            "grid": grid,
            "rates": rates,
            "alpha": alpha,
            "teacher": target,
            "counts": counts,
            "conditional": conditional,
        }
        doc.update(alpha=alpha.tolist(), conditional=conditional.tolist())
        truth = np.stack(
            [ref.reduce(law, ref.merged(base["rows"])) for law in base["truth"]]
        )
        for j, name in enumerate(check.MODELS):
            record, v = old.old.read(j)
            meta, weights = old.old.comparison.read(j)
            old.old.audit(record, v, meta, weights)
            np.testing.assert_array_equal(v["grid"], grid)
            fits = [old.fit_seed(v, i, counts[i], target[i]) for i in range(3)]
            coeff, p, replay = map(np.stack, zip(*fits, strict=True))
            fixed = f[name + "_predictions"][:, ARMS.index("reference") :]
            preds = np.concatenate([p, target[:, None, :], fixed], axis=1)
            panel = np.stack(
                [
                    old.evaluate(truth, preds[i], rates[i], data["q"], price)
                    for i in range(3)
                ]
            )
            baseline = f[name + "_scores"]
            np.testing.assert_allclose(
                panel[:, :, ARMS.index("reference") :],
                baseline[:, :, ARMS.index("reference") :],
                atol=1e-12,
                rtol=0,
            )
            doc[name], flags = summarize(panel, baseline, replay)
            arrays = {
                "theta": coeff,
                "predictions": preds,
                "replay": replay,
                "scores": panel,
                **flags,
            }
            raw.update({name + "_" + k: v for k, v in arrays.items()})
    for arm in ("direct", "off", "counts", "teacher", "reference", "ignore"):
        k = ARMS.index(arm)
        np.testing.assert_allclose(
            raw["qwen_scores"][:, :, k],
            raw["gemma_scores"][:, :, k],
            atol=1e-12,
            rtol=0,
        )
    for k in ("safe", "better", "unique"):
        doc[k] = all(doc[n][k] for n in check.MODELS)
    return doc, raw


def save(doc, raw):
    prev.old.check_arrays(
        RAW,
        {
            **{
                k: doc[k]
                for k in (
                    "run",
                    "registration",
                    "arms",
                    "laws",
                    "fields",
                    "controls",
                    "replay",
                )
            },
            **raw,
        },
    )
    doc["raw"] = check.sha(RAW)
    buf = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(buf)
    if DEST.read_text() != buf:
        raise ValueError("Different replay")
    print(check.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
