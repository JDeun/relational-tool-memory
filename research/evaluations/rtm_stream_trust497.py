"""Delayed, prequential binary forecasting with a fixed panel of six KT experts."""

import csv
import hashlib
import io
import json
import math
import sys
from collections import deque
from pathlib import Path
from zipfile import ZipFile

WINDOW = 384
ORDERS = (0, 1, 4)
N = 2 * len(ORDERS)
SHARE = 1 / WINDOW


def _observe(table, contexts, label, delta):
    for key in contexts:
        if key is not None:
            ones, total = table.get(key, (0, 0))
            table[key] = (ones + delta * label, total + delta)


def _kt(table, key):
    if key is None:
        return 0.5
    ones, total = table.get(key, (0, 0))
    return (ones + 0.5) / (total + 1)


def _normalize(weights):
    total = math.fsum(weights)
    return [w / total for w in weights]


def replay(y: list[int], delay: int) -> dict[str, list[int]]:
    """Emit millionths of P(y[t]=1). Only read y[i] at time i + delay."""
    if type(delay) is not int or delay < 1:
        raise ValueError("delay must be a positive integer")
    results = {
        k: [] for k in ("last", "global", "long", "short", "mix", "static", "adaptive")
    }
    expanding, sliding = {}, {}
    tail = ()
    pending = deque()
    recent = deque()
    log_static = [0.0] * N
    static = adaptive = [1 / N] * N
    for t in range(len(y)):
        if t >= delay:
            label = y[t - delay]
            if label not in (0, 1):
                raise ValueError("expected binary observations")
            # Update with the context and unrounded forecasts saved when i was
            # predicted. Today's history is later than that context for d > 1.
            keys, saved = pending.popleft()
            likelihood = [p if label else 1 - p for p in saved]
            log_static = [
                w + math.log(lik) for w, lik in zip(log_static, likelihood, strict=True)
            ]
            peak = max(log_static)
            log_static = [w - peak for w in log_static]
            static = _normalize([math.exp(w) for w in log_static])
            posterior = _normalize(
                [w * lik for w, lik in zip(adaptive, likelihood, strict=True)]
            )
            adaptive = [(1 - SHARE) * w + SHARE / N for w in posterior]

            _observe(expanding, keys, label, 1)
            _observe(sliding, keys, label, 1)
            recent.append((keys, label))
            if len(recent) > WINDOW:
                expired, old = recent.popleft()
                _observe(sliding, expired, old, -1)
            tail = (*tail, label)[-4:]

        # Order zero uses the empty tuple, even before the first label.
        contexts = tuple(
            tail[len(tail) - k :] if len(tail) >= k else None for k in ORDERS
        )
        probs = tuple(
            _kt(table, key) for table in (expanding, sliding) for key in contexts
        )
        pending.append((contexts, probs))
        forecasts = (
            (0.99 if tail[-1] else 0.01) if tail else 0.5,
            probs[0],
            probs[2],
            probs[5],
            math.fsum(probs) / N,
            math.fsum(w * p for w, p in zip(static, probs, strict=True)),
            math.fsum(w * p for w, p in zip(adaptive, probs, strict=True)),
        )
        for values, probability in zip(results.values(), forecasts, strict=True):
            values.append(round(probability * 1_000_000))
    return results


def _binary(value):
    normalized = (value or "").strip().casefold()
    if normalized in {"1", "1.0", "true", "up"}:
        return 1
    if normalized in {"0", "0.0", "false", "down"}:
        return 0
    raise ValueError("unknown class")


def run(path: Path, expected_sha256: str) -> dict:
    archive = path.read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError("archive SHA256 mismatch")
    with ZipFile(io.BytesIO(archive)) as source:
        members = [m for m in source.infolist() if m.filename == "electricity.csv"]
        if len(members) != 1 or members[0].file_size != 3_091_689:
            raise ValueError("unexpected electricity.csv member or size")
        with (
            source.open(members[0]) as raw,
            io.TextIOWrapper(raw, encoding="utf-8", newline="") as text,
        ):
            rows = csv.DictReader(text, strict=True)
            if not rows.fieldnames or rows.fieldnames.count("class") != 1:
                raise ValueError("expected one class column")
            y = [_binary(row["class"]) for row in rows]
    if len(y) != 45_312:
        raise ValueError("unexpected row count")
    return {"sha256": digest, "runs": {str(d): replay(y, d) for d in (1, 8)}}


if __name__ == "__main__":
    _, filename, expected = sys.argv
    json.dump(
        run(Path(filename), expected), sys.stdout, separators=(",", ":"), sort_keys=True
    )
    print()
