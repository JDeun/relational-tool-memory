"""Rebuild selected observations and ranking hit sets without model or scoring imports."""

import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from rtm_qos_examples import samples

POLICIES = ("past", "fixed", "direct", "learned")
REPAIRS = ("bad", "audited", "restored")
METRICS = ("first", "second", "both")


def _require(ok):
    if not ok:
        raise ValueError("QoS ledger or aggregate mismatch")


def _pick(p, n):
    _require(p.shape == (n, 2) and p.dtype.kind in "iu")
    _require(((p >= 0) & (p < 8)).all() and (p[:, 0] < p[:, 1]).all())


def _finite(a, shape):
    _require(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all())


def _ledger(data, raw, repeat):
    n = len(data["targets"])
    candidates = data["candidates"]
    _require(candidates.shape == (n, 8))
    rows = np.arange(n)
    _pick(raw["outside_pick"], n)
    for policy in POLICIES:
        idx = raw[policy + "_pick"]
        _pick(idx, n)
        obs = raw[policy + "_obs"]
        _require(obs.shape == (n, 2) and obs.dtype.kind == "f")
        if policy in ("fixed", "past"):
            _require((idx == [0, 1]).all())
        if policy == "past":
            _require(np.isnan(obs).all())
        else:
            for j in (0, 1):
                expected = candidates[rows, idx[:, j]]
                _require(np.array_equal(expected, obs[:, j], equal_nan=True))
    for key in ("trust", "drift"):
        _finite(raw[key], (n,))
    for key in ("hit", "switch", "restored_all"):
        _require(raw[key].shape == (n,) and raw[key].dtype.kind == "b")
    _require(raw["restored_all"].all())
    _require(np.array_equal(raw["learned_inside"], raw["restored"]))
    # Rebuild which target was most conspicuous from the clean history.
    hist = data["h"][:, :, :4]
    rng = np.random.default_rng(506103001 + repeat)
    damaged = rng.integers(4, size=n)
    sign = rng.choice([-1, 1], size=n)
    present = np.isfinite(hist)
    _require((present.sum(1) >= 9).all())
    ages = np.arange(12)[None, :, None]
    final = np.max(np.where(present, ages, -1), axis=1)
    prior = np.where(ages < final[:, None, :], hist, np.nan)
    median = np.nanmedian(prior, axis=1)
    scale = np.nanmedian(np.abs(prior - median[:, None, :]), axis=1)
    current = hist[rows[:, None], final, np.arange(4)[None, :]]
    current[rows, damaged] += sign * np.log(8.0)
    suspect = (np.abs(current - median) / np.maximum(scale, 0.03)).argmax(axis=1)
    hit = suspect == damaged
    _require(np.array_equal(raw["hit"], hit))
    _require(np.array_equal(raw["audited"][hit], raw["restored"][hit]))
    _require(np.array_equal(raw["audited"][~hit], raw["bad"][~hit]))


def _valid(targets):
    return {
        i
        for i, (a, b, c, d) in enumerate(targets)
        if np.isfinite(targets[i]).all() and min(a, b, c, d) > 0 and a != b and c != d
    }


def _hits(targets, predictions, eligible):
    _finite(predictions, targets.shape)
    a, b = (
        {
            i
            for i in eligible
            if (targets[i, j] < targets[i, j + 1])
            == (predictions[i, j] <= predictions[i, j + 1])
        }
        for j in (0, 2)
    )
    return {"first": a, "second": b, "both": a & b}


def _clusters(index, eligible):
    by_key = defaultdict(set)
    for i in eligible:
        by_key[index[i]].add(i)
    return list(by_key.values())


def _difference(left, right, sites, times):
    wins = left - right
    losses = right - left

    def minimum(groups):
        return min(len(wins - group) - len(losses - group) for group in groups)

    return {
        "gap": len(wins) - len(losses),
        "gain": len(wins),
        "loss": len(losses),
        "leave_site_min": minimum(sites),
        "leave_time_min": minimum(times),
    }


def _verify(data, raw, report):
    truth = data["targets"]
    n = len(truth)
    _require(truth.shape == (n, 4) and n == report["n"])
    eligible = _valid(truth)
    _require(bool(eligible) and len(eligible) == report["eligible"])
    _ledger(data, raw, report["repeat"])
    sites = _clusters(data["site"], eligible)
    times = _clusters(data["time"] // 4, eligible)
    paths = set(REPAIRS)
    for k in raw:
        if k.startswith(("coef_", "loss_")):
            _require(np.isfinite(raw[k]).all())
        elif k.startswith(tuple(p + "_" for p in POLICIES)) and not k.endswith(
            ("_pick", "_obs")
        ):
            paths.add(k)
    _require(
        set(REPAIRS) | {"learned_inside", "direct_inside"} <= report["scores"].keys()
    )
    _require(report["scores"].keys() <= paths)
    results = {}
    for name in paths:
        hits = _hits(truth, raw[name], eligible)
        results[name] = hits
        if name in report["scores"]:
            for metric, ids in hits.items():
                _require(report["scores"][name][metric] == len(ids))
    _require(bool(report["comparisons"]))
    for comparison in report["comparisons"].values():
        for metric in METRICS:
            left = results[comparison["left"]][metric]
            right = results[comparison["right"]][metric]
            for k, v in _difference(left, right, sites, times).items():
                _require(comparison[metric][k] == v)


def audit(response_path, raw_path, report):
    repeat = report["repeat"]
    _require(type(repeat) is int and repeat in (0, 1))
    with Path(raw_path).open("rb") as f:
        _require(hashlib.file_digest(f, "sha256").hexdigest() == report["raw_sha256"])
        f.seek(0)
        panel = np.load(response_path, mmap_mode="r", allow_pickle=False)
        _require(panel.shape == (142, 64, 4500) and panel.dtype == np.float64)
        data = samples(panel, repeat, False)
        with np.load(f, allow_pickle=False) as raw:
            _require(len(set(raw.files)) == len(raw.files))
            counts = raw["counts"]
            _require(counts.shape == (2,) and counts.dtype.kind in "iu")
            _require(
                counts[0] == 506102001 + repeat
                and 0 < counts[1] <= 47 * 20 * 8
                and counts[1] % 8 == 0
            )
            _verify(data, raw, report)


def main(panel, folder, summary):
    reports = json.loads(Path(summary).read_bytes())
    _require(len(reports) == 2)
    for i, report in enumerate(reports):
        _require(report["repeat"] == i)
        audit(panel, Path(folder) / ("ab"[i] + ".npz"), report)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (
        ValueError,
        TypeError,
        LookupError,
        OSError,
        ArithmeticError,
        RuntimeError,
        EOFError,
        zipfile.BadZipFile,
    ):
        raise SystemExit("Independent QoS verification failed") from None
    print("Independent QoS verification passed")
