"""Independent index-based replay and scoring for active-read trial B."""

import csv
import io
import json
import lzma
import math
import sys
from bisect import bisect_left
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = "67f1717e40fca99f4dea6aa88c3de6ce47256c352635c66e3fe111da065407e9"
RAW = "bf5b21b22b2df4357e823c56577572723c9253b39eff60bfff05a306519a9a61"
PREDICTIONS = Path("research/results/rtm-active-read-497/delayed.json.xz")
METHODS = ("last", "global", "long", "short", "mix", "static", "adaptive")
MILLION = 1_000_000
LENGTH, WARMUP = 45_312, 384
HALF = WARMUP + (LENGTH - WARMUP) // 2


def verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected SHA256 for {path}")
    return data


def labels(path):
    with ZipFile(io.BytesIO(verified(path, ARCHIVE))) as source:
        if source.namelist().count("electricity.csv") != 1:
            raise ValueError("missing or duplicate electricity.csv")
        member = source.read("electricity.csv")
    if len(member) != 3_091_689:
        raise ValueError("unexpected member size")
    reader = csv.reader(io.StringIO(member.decode("utf-8"), newline=""), strict=True)
    header = next(reader)
    if header.count("class") != 1:
        raise ValueError("missing or duplicate target")
    col = header.index("class")
    coding = {s: 1 for s in ("up", "1", "1.0", "true")}
    coding.update({s: 0 for s in ("down", "0", "0.0", "false")})
    y = bytes(coding[r[col].strip().lower()] for r in reader if r)
    if len(y) != LENGTH or set(y) != {0, 1}:
        raise ValueError("unexpected binary sequence")
    return y


def frequencies(y, delay):
    """Index target positions by the context available at their prediction time."""
    buckets = {}
    forecasts = []
    for t, bit in enumerate(y):
        # Half-open intervals end just after the most recently released target.
        end = max(0, t + 1 - delay)
        start = max(0, end - WARMUP)
        long, short = [], []
        for order in (0, 1, 4):
            if order > end:
                long.append(0.5)
                short.append(0.5)
                continue
            key = y[end - order : end]
            indices = buckets.setdefault(key, ([], []))
            # Indices strictly below end have already been revealed. Whether
            # earlier labels were pending is determined by this bound alone.
            a, b = (bisect_left(i, end) for i in indices)
            u, v = (bisect_left(i, start) for i in indices)
            long.append((2 * b + 1) / (2 * (a + b + 1)))
            short.append((2 * (b - v) + 1) / (2 * (a - u + b - v + 1)))
            indices[bit].append(t)
        forecasts.append(long + short)
    return forecasts


def normalize(values):
    total = math.fsum(values)
    return [x / total for x in values]


def audit(y, delay, run):
    """Check all seven millionth-rounded probabilities at every timestamp."""
    if set(run) != set(METHODS) or any(len(r) != LENGTH for r in run.values()):
        raise ValueError("unexpected prediction shape")
    panel = frequencies(y, delay)
    fixed, shared = [1 / 6] * 6, [1 / 6] * 6
    evidence = [0.0] * 6
    for t, probs in enumerate(panel):
        released = t - delay
        last = 0.5
        if released >= 0:
            bit = y[released]
            last = 0.99 if bit else 0.01
            likelihood = [p if bit else 1 - p for p in panel[released]]
            for j, value in enumerate(likelihood):
                evidence[j] += math.log(value)
            offset = max(evidence)
            evidence = [v - offset for v in evidence]
            fixed = normalize([math.exp(v) for v in evidence])
            posterior = normalize([shared[j] * likelihood[j] for j in range(6)])
            shared = [(383 / 384) * p + 1 / (384 * 6) for p in posterior]
        expected = (
            last,
            probs[0],
            probs[2],
            probs[5],
            math.fsum(probs) / 6,
            math.fsum(fixed[j] * probs[j] for j in range(6)),
            math.fsum(shared[j] * probs[j] for j in range(6)),
        )
        for name, value in zip(METHODS, expected, strict=True):
            stored = run[name][t]
            if type(stored) is not int or stored != round(MILLION * value):
                raise ValueError(f"forecast mismatch at {delay=} {t=} {name=}")


def score(y, run, indices):
    n = len(indices)
    if not n:
        raise ValueError("empty stratum")
    stats, losses, correct = {}, {}, {}
    for name in METHODS:
        series = run[name]
        hits = {t for t in indices if (series[t] >= MILLION // 2) == y[t]}
        loss = (
            math.fsum(
                -math.log((series[t] if y[t] else MILLION - series[t]) / MILLION)
                for t in indices
            )
            / n
        )
        losses[name], correct[name] = loss, hits
        stats[name] = {
            "hits": len(hits),
            "accuracy": round(len(hits) / n, 9),
            "log_loss": round(loss, 9),
        }
    comparisons = {}
    for name in METHODS[:-1]:
        gain = losses[name] - losses["adaptive"]
        wins = len(correct["adaptive"] - correct[name])
        losses_count = len(correct[name] - correct["adaptive"])
        comparisons[name] = {
            "wins": wins,
            "losses": losses_count,
            "log_gain": round(gain, 9),
            "pass": gain > 0 and wins >= losses_count,
        }
    return {
        "n": n,
        "methods": stats,
        "adaptive_vs_static": comparisons.pop("static"),
        "adaptive_vs_others": comparisons,
    }


def evaluate(y, delay, run):
    audit(y, delay, run)
    result = {}
    for phase, lo, hi in (
        ("first", WARMUP, HALF),
        ("second", HALF, LENGTH),
        ("total", WARMUP, LENGTH),
    ):
        indices = range(lo, hi)
        result[phase] = {
            "all": score(y, run, indices),
            "flip": score(y, run, [t for t in indices if y[t] != y[t - 1]]),
            "stay": score(y, run, [t for t in indices if y[t] == y[t - 1]]),
        }
        if delay > 1:
            result[phase]["changed_since_release"] = score(
                y, run, [t for t in indices if y[t] != y[t - delay]]
            )
            result[phase]["same_since_release"] = score(
                y, run, [t for t in indices if y[t] == y[t - delay]]
            )
    result["pass"] = all(
        result[phase]["all"]["adaptive_vs_static"]["pass"]
        for phase in ("first", "second")
    )
    return result


def main(path):
    y = labels(path)
    data = json.loads(lzma.decompress(verified(PREDICTIONS, RAW)))
    if data["sha256"] != ARCHIVE or set(data["runs"]) != {"1", "8"}:
        raise ValueError("unexpected forecast provenance or horizons")
    runs = {d: evaluate(y, int(d), run) for d, run in data["runs"].items()}
    gains = {
        d: r["total"]["all"]["adaptive_vs_static"]["log_gain"] for d, r in runs.items()
    }
    return {
        "archive_sha256": ARCHIVE,
        "predictions_sha256": RAW,
        "verified_predictions": len(METHODS) * LENGTH * len(runs),
        "phase_boundaries": [WARMUP, HALF, LENGTH],
        "runs": runs,
        "adopt": all(r["pass"] for r in runs.values()),
        "larger_log_gain_at_8": gains["8"] > gains["1"],
    }


if __name__ == "__main__":
    _, filename = sys.argv
    print(
        json.dumps(
            main(Path(filename)), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
