"""R8986. Independently recount the end-to-end service measurements."""

from math import fsum

import numpy as np
import rtm_repair_memodayservice_data as data

SOURCES = (8980, 8982, 8983, 8984, 8985)
eq = np.testing.assert_array_equal


def _validate(x, name, shape, kind, *, binary=False):
    if x.shape != shape or x.dtype.kind not in kind or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name} panel")
    if (x < 0).any() or (binary and (x > 1).any()):
        raise ValueError(f"Invalid {name} values")


def _path(row, arm, answers, target):
    hits = sum(int(a == b) for a, b in zip(answers.flat, target.flat, strict=True))
    if not hits:
        raise ValueError("Zero correct answers preclude energy comparison")
    energy = 0
    for start, end in row["mJ"][arm].tolist():
        if start >= end:
            raise ValueError("Nonincreasing device energy counter")
        energy += end - start
    wall = fsum(row["wallMs"][arm])
    first = sorted(row["firstMs"][arm].tolist())
    # The 16 block latencies have linear percentile indices 7.5 and 14.25.
    return {
        "hits": hits,
        "wallMs": wall,
        "p95": (3 * first[14] + first[15]) / 4,
        "first": (first[7] + first[8]) / 2,
        "observe": fsum(row["observeMs"][arm]) / 16,
        "route": fsum(row["routeMs"][arm]) / 16,
        "cpuMs": fsum(row["cpuMs"][arm]),
        "peak": max(row["peakExtra"][arm].tolist()),
        "tokens": sum(row["tokens"][arm].ravel().tolist()),
        "early": sum(row["early"][arm].ravel().tolist()),
        "goodput": 1000 * hits / wall,
        "joulesPerCorrect": energy / (1000 * hits),
    }


def _efficient(ours, control):
    return (
        ours["hits"] >= control["hits"]
        and ours["goodput"] > control["goodput"]
        and all(ours[k] <= control[k] for k in ("p95", "peak", "joulesPerCorrect"))
    )


def check(raw, lock, truth, expected):
    if len(raw) != 2:
        raise ValueError("Expected two device captures")
    pred = lock["pred"]
    target = truth["target"] if isinstance(truth, dict) else truth
    _validate(pred, "pred", (2, 4, 16, 32), "biu", binary=True)
    _validate(target, "target", (16, 32), "biu", binary=True)
    models = []
    for i, row in enumerate(raw):
        for key in ("wallMs", "firstMs", "observeMs", "routeMs", "cpuMs"):
            _validate(row[key], key, (4, 16), "fiu")
        for key in ("firstMs", "observeMs", "routeMs"):
            if np.any(row[key] > row["wallMs"]):
                raise ValueError(f"{key} exceeds block duration")
        _validate(row["peakExtra"], "peakExtra", (4, 16), "iu")
        _validate(row["tokens"], "tokens", (4, 16, 32), "iu")
        _validate(row["early"], "early", (4, 16, 32), "biu", binary=True)
        _validate(row["mJ"], "mJ", (4, 16, 2), "iu")
        if (
            not row["wallMs"].all()
            or not row["firstMs"].all()
            or not row["tokens"].all()
        ):
            raise ValueError(
                "Expected positive duration, first response and token count"
            )
        models.append([_path(row, k, pred[i, k], target) for k in range(4)])
    metrics = {
        key: np.array([[path[key] for path in paths] for paths in models])
        for key in models[0][0]
    }
    metrics["efficient"] = np.array(
        [all(_efficient(paths[1], paths[k]) for k in (2, 3)) for paths in models]
    )
    if metrics.keys() != expected.keys():
        raise ValueError("Missing or unexpected service metric")
    for key, value in metrics.items():
        eq(expected[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                expected[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(expected[key], value, err_msg=key)
    return {"verified": np.asarray(len(metrics)), "efficient": metrics["efficient"]}


def report():
    obs, qwen, gemma, lock, score = map(data.read, SOURCES)
    target = data.labels(obs["seeds"])["target"]
    return {
        "run": 8986,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in SOURCES],
        "layout": (
            "Recount of locked decisions, block timers, first-response quantiles, "
            "device energy and efficiency against both direct controls."
        ),
    }, check([qwen, gemma], lock, target, score)


if __name__ == "__main__":
    data.io.save(data.file(8986, "verify"), *report())
