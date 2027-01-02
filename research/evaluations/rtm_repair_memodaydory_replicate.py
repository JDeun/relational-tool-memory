"""Two sequential independent panels using identical 64-row Dory fits."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_repeat import summarize
from rtm_repair_memodaydory_sentinelscore import endpoints

REG = "b11c3dd9195a42166ad513331d3a65668d3d158e"
CONFIG = (
    (
        "mistake",
        "weights",
        (0, 9, 10, 11),
        976902,
        "cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227",
    ),
    (
        "boundwrite",
        "frozen",
        (0, 1, 2, 3),
        977101,
        "ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31",
    ),
)
NAMES = ("base", "directX", "directZ", "rtm")


def compare(weights, frozen):
    for i, kind in enumerate(NAMES[1:], 1):
        for name in ("w", "v"):
            a = weights[f"margin_{kind}{name.upper()}"]
            b = frozen[f"{name}{i}"]
            if a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("Expected finite FP32 parameters")
            np.testing.assert_array_equal(a, b, strict=True)
    return True


def totals(good, layout):
    if (
        good.shape != (4, 8, 4, 2)
        or good.dtype != np.bool_
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Expected four full paths and 32 assigned questions")
    batch = good.sum((2, 3))
    contexts = (
        good.reshape(4, 32, 2)[:, np.argsort(layout.ravel())].reshape(4, 8, 8).sum(2)
    )
    for i in range(8):
        np.testing.assert_array_equal(
            contexts[:, i], good[:, layout // 4 == i].sum((1, 2))
        )
    np.testing.assert_array_equal(contexts.sum(1), batch.sum(1))
    return contexts, batch


def resources(ns, peak, baseline, hits):
    if (
        any(
            a.shape != (4, 8) or a.dtype != np.int64 for a in (ns, peak, baseline, hits)
        )
        or (ns <= 0).any()
        or (baseline <= 0).any()
        or (peak < baseline).any()
        or (hits < 0).any()
        or (hits > 8).any()
    ):
        raise ValueError("Invalid paired measurements")
    ratios = []
    for j in (1, 2):

        def ratio(omit, direct=j):
            use = np.arange(8) != omit
            a, b = (int(hits[i, use].sum()) for i in (3, direct))
            if min(a, b) == 0:
                return None
            return int(ns[3, use].sum()) * b / (int(ns[direct, use].sum()) * a)

        values = [ratio(k) for k in range(8)]
        valid = [v for v in values if v is not None]
        ratios.append(
            {
                "full": ratio(-1),
                "values": values,
                "range": [min(valid), max(valid)] if valid else None,
            }
        )
    return {
        "peakMiB": (peak.max(1) / 2**20).tolist(),
        "extraMiB": ((peak - baseline).max(1) / 2**20).tolist(),
        "p95Seconds": (np.quantile(ns, 0.95, axis=1) / 1e9).tolist(),
        "ratios": ratios,
    }


def panel(folder, digest, index):
    from rtm_repair_memodaydory_mistake_prepare import design

    stem, _, arms, seed, _ = CONFIG[index]
    names, scores, yes, _ = endpoints(folder, digest)
    if (
        len(names) != (14, 17)[index]
        or tuple(names[j].split("_")[-1] for j in arms) != NAMES
    ):
        raise ValueError("Unexpected shared readers")
    raw = io.load(folder / (stem + ".json"), digest)
    ids = list(arms)
    ctx, batch = totals((scores[ids] > 0) == yes, design(seed)[1])
    res = resources(raw["ns"][ids], raw["peak"][ids], raw["baseline"][ids], batch)
    primary = json.loads((folder / "scores.json").read_text())
    np.testing.assert_array_equal(np.array(primary["hits"])[ids], ctx.sum(1))
    for key in ("p95Seconds", "peakMiB", "extraMiB"):
        np.testing.assert_allclose(
            np.array(primary[key])[ids], res[key], atol=1e-10, rtol=0
        )
    for j, d in enumerate((1, 2)):
        a, b = (primary["perCorrect"][arms[k]] for k in (3, d))
        if a is not None and b is not None:
            np.testing.assert_allclose(a / b, res["ratios"][j]["full"], rtol=1e-12)
    return {
        "panel": stem,
        "source": digest,
        "indices": ids,
        "context": ctx.tolist(),
        "batch": batch.tolist(),
        "resource": res,
    }


def report(inputs):
    if len(inputs) not in (1, 2):
        raise ValueError("One or two ordered panels required")
    for (_, name, _, _, digest), (folder, _) in zip(
        CONFIG[: len(inputs)], inputs, strict=True
    ):
        if io.sha(folder / (name + ".npz")) != digest:
            raise ValueError("Different coefficient capture")
    records = [panel(folder, sha, index) for index, (folder, sha) in enumerate(inputs)]
    if len(inputs) == 2:
        a, b = [p for p, _ in inputs]
        with np.load(a / "weights.npz") as old, np.load(b / "frozen.npz") as new:
            compare(old, new)
        with (
            np.load(a / "questions.npz") as older,
            np.load(b / "questions.npz") as newer,
        ):
            if np.intersect1d(older["text"], newer["text"]).size:
                raise ValueError("Repeated question or report")
    counts = np.asarray([p["context"] for p in records])
    return {
        "registration": REG,
        "arms": list(NAMES),
        "panels": records,
        "available": len(records) * 64,
        "commonHits": counts.sum((0, 2)).tolist(),
        "primary": "rtm minus directX",
        "stats": {NAMES[d]: summarize(counts[:, 3] - counts[:, d]) for d in (1, 2)},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("digest")
    p.add_argument("--second", nargs=2)
    a = p.parse_args()
    studies = [(a.folder, a.digest)]
    if a.second:
        studies.append((Path(a.second[0]), a.second[1]))
    print(json.dumps(report(studies), sort_keys=True, allow_nan=False))
