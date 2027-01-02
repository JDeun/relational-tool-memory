"""R8552. Recount outputs, paired batch costs and SQL reads independently."""

from math import fsum

import numpy as np
import rtm_repair_memodaykeys_data as keys
import rtm_repair_memodayprofile_data as data

SETTINGS = ("full1", "full8", "cached1", "cached8")
SEED = 855104


def _percentile(x, fraction):
    ordered = np.sort(x, axis=0)
    location = fraction * (len(ordered) - 1)
    i = int(location)
    return ordered[i] + (location - i) * (ordered[i + 1] - ordered[i])


def _changes(total):
    reference = total[..., [0, 0, 0, 3]]
    return 100 * (total[..., [1, 2, 3, 2]] - reference) / reference


def _times(x, batch, rng):
    n = 128 if batch == 1 else 32
    if (
        x.shape != (n, 4, 4)
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x[..., 0] == 0).any()
        or (x[..., 2] > x[..., 3]).any()
        or (x[..., 2:] != np.floor(x[..., 2:])).any()
    ):
        raise ValueError("Malformed timing or CUDA allocator record")
    wall = x[:, :, 0]
    total = np.array([fsum(arm) for arm in wall.T])
    # Multiplicities reconstruct the paired sums without expanding all
    # measured batches into the full four-arm resampling tensor.
    draws = rng.integers(0, n, (4096, n))
    copies = np.stack([np.bincount(row, minlength=n) for row in draws])
    draws_pct = _changes(copies @ wall)
    return {
        "wallSum": total,
        "p50": _percentile(wall, 0.5),
        "p95": _percentile(wall, 0.95),
        "rps": (n * batch) / (total / 1000),
        "cpuMs": np.array([fsum(arm) for arm in x[:, :, 1].T]) / (n * batch),
        "peakMiB": np.max(x[:, :, 3], axis=0) / 1048576,
        "incrementMiB": np.max(x[:, :, 2], axis=0) / 1048576,
        "change": _changes(total),
        "interval": np.column_stack(
            (_percentile(draws_pct, 0.025), _percentile(draws_pct, 0.975))
        ),
    }


def _integers(value, shape, stop):
    x = np.asarray(value)
    if (
        x.shape != shape
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or (x >= stop).any()
    ):
        raise ValueError("Invalid integer field, dimensions or range")
    return x


def _stack(records):
    return {k: np.stack([record[k] for record in records]) for k in records[0]}


def verify(raw, reference, target, marked):
    """Audit one backbone using its four selected seed-zero reference arms."""
    reference = _integers(reference, (4, 256, 32), 8)
    target = _integers(target, (256, 32), 8)
    first = np.unique(marked, return_index=True)[1]
    if np.shape(marked) != (256,) or first.size != 128:
        raise ValueError("Expected 128 distinct normalized notices")
    expected = {}
    panel = np.random.default_rng(854601)
    for batch, n, notices in ((1, 128, first), (8, 32, np.arange(256))):
        p = _integers(raw[f"p{batch}"], (n, batch), 256)
        o = _integers(raw[f"o{batch}"], (n, batch), 32)
        # Sorting by tokenizer lengths may reorder requests within the panel.
        # Every notice must still be coupled to its original order.
        intended = panel.permutation(notices)
        assigned = panel.permutation(np.arange(n * batch) % 32)
        np.testing.assert_array_equal(
            np.sort((32 * p.astype(np.int64) + o).ravel()),
            np.sort(32 * intended + assigned),
        )
        expected[batch] = reference[:, p, o].transpose(1, 0, 2)

    rng = np.random.default_rng(SEED)
    records = []
    for setting in SETTINGS:
        batch = int(setting[-1])
        days = _integers(raw[setting + "Pred"], expected[batch].shape, 8)
        n = len(days)
        calls = _integers(raw[setting + "Calls"], (), 2**31)
        needed = 2 * (n + 4) * 4 * batch if setting.startswith("full") else 0
        if int(calls) != needed:
            raise AssertionError(f"Wrong SQL count for {setting}")
        matches = (days == expected[batch]).sum(axis=(0, 2))
        rate = (
            days.transpose(1, 0, 2) == target[raw[f"p{batch}"], raw[f"o{batch}"]]
        ).mean(axis=(1, 2))
        result = _times(raw[setting], batch, rng)
        records.append(
            {
                **result,
                "correctPerSecond": rate * result["rps"],
                "calls": calls,
                "matches": matches,
                "valid": matches * 1000 >= 999 * n * batch,
            }
        )
    hits = (reference == target).sum(axis=(1, 2))
    return {
        **_stack(records),
        "cacheMatches": np.stack(
            [
                (raw[f"full{b}Pred"] == raw[f"cached{b}Pred"]).sum(axis=(0, 2))
                for b in (1, 8)
            ]
        ),
        "hits": hits,
        "accuracy": hits / 8192,
    }


def report():
    marked = keys.read(8539)["marked"]
    ref = _integers(keys.read(8543)["prediction"], (2, 3, 23, 256, 32), 8)
    target = keys.read(8544)["target"]
    out = _stack(
        [
            verify(data.read(8548 + j), ref[j, 0, [best, 0, 13, 15]], target, marked)
            for j, best in enumerate((3, 8))
        ]
    )
    score = data.read(8551)
    for k in (
        "p50",
        "p95",
        "rps",
        "cpuMs",
        "peakMiB",
        "incrementMiB",
        "change",
        "interval",
        "accuracy",
        "correctPerSecond",
    ):
        np.testing.assert_allclose(out[k], score[k], rtol=1e-12, atol=1e-10, err_msg=k)
    for k in ("matches", "valid"):
        np.testing.assert_array_equal(out[k], score[k], strict=True, err_msg=k)
    return {
        "run": 8552,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8539, 8543, 8544, 8548, 8549, 8551)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "settings": SETTINGS,
        "bootstrap": SEED,
        "layout": (
            "Model, setting, reader. Wall sums and batch percentiles use ms, CPU "
            "ms per request, CUDA allocator peaks MiB and throughput requests/s. "
            "Paired percent changes compare scalar, attention and headDirect with "
            "bestDirect, then attention with headDirect. SQL counts include four "
            "warmup batches. Matches count agreement with R8543 over 128 or 256 "
            "requests. Valid requires at least 99.9 percent. CacheMatches compares "
            "full and cached choices directly by model, batch size 1 or 8 and reader. "
            "Hits and accuracy use all 8192 original rows of the first training seed."
        ),
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8552, "verify"), *report())
