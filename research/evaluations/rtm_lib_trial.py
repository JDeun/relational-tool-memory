"""Causal graph prefixes. Only the evaluator has a handle to the following frame."""

import base64
import hashlib
import json
import sys
from collections import deque

import numpy as np
import rtm_lib_net as net
import rtm_lib_rank as rank
from rtm_lib_source import projects
from rtm_lib_tasks import partitions, transitions

DIRECT = (
    "bank",
    "popular",
    "introduced",
    "neighbors",
    "transition",
    "common",
    "window",
)
TRAIN = (*net.MODES, "current")
CONTROL = (*DIRECT, "linear", "removed", "late", "current")
METHODS = (*CONTROL, "inside", "erase", "reverse", "bad")


class Reader:
    def __init__(self, state):
        self.state = state
        n = len(rank.names(state))
        self.history = deque(maxlen=3)
        self.memo = np.zeros((n, 3, 12))
        self.available = np.ones(n, bool)

    def add(self, frame):
        changed = not self.history or self.history[-1] != frame
        self.history.append(frame)
        x, rel, d = rank.query(self.state, list(self.history))
        if changed:
            self.memo[:, :2] = self.memo[:, 1:].copy()
            self.memo[:, 2] = rel
            for uid in frame:
                if uid in self.state.index:
                    self.available[self.state.index[uid]] = False
        return x, self.memo.copy(), self.available.copy(), d


def samples(groups, cohort):
    batch = []
    for ref, series in partitions(groups, cohort, True):
        state = rank.fit(ref)
        reader = Reader(state)
        for t, _, fresh in transitions(series):
            x, r, valid, _ = reader.add(series[t])
            idx = [state.index[d] for d in fresh if d in state.index]
            if idx:
                assert valid[idx].all()
                target = np.zeros(len(valid))
                target[idx] = 1 / len(idx)
                batch.append((x, r, valid, target))
    size = max(len(v[2]) for v in batch)

    def padded(i):
        out = np.zeros(
            (len(batch), size, *batch[0][i].shape[1:]), dtype=batch[0][i].dtype
        )
        for j, row in enumerate(batch):
            a = row[i]
            out[j, : len(a)] = a
        return out

    return [padded(i) for i in range(4)]


def current(r):
    return np.repeat(r[:, :, -1:], 3, axis=2)


def train(groups, cohort):
    x, r, valid, labels = samples(groups, cohort)
    fitted = {}
    record = {}
    for key in TRAIN:
        w, loss = net.fit(
            x,
            current(r) if key == "current" else r,
            valid,
            labels,
            510101001 + int(cohort == "B"),
            "inside" if key == "current" else key,
        )
        fitted[key] = w
        record[key] = {
            "loss": loss,
            "weights": hashlib.sha256(b"".join(a.tobytes() for a in w)).hexdigest(),
            "size": sum(a.size for a in w),
        }
    return fitted, record


def swap_history(r, direction):
    r[:, :, :2] = np.roll(r[:, :, :2], direction, axis=1)


def raw_scores(fitted, x, r, check):
    s = {}
    for key in TRAIN:
        s[key] = net.predict(
            fitted[key],
            x,
            current(r) if key == "current" else r,
            "inside" if key == "current" else key,
        )
    w = fitted["inside"]
    for key, sign in (("erase", 0), ("reverse", -1)):
        s[key] = net.predict(w, x, r, "inside", sign)
    noisy = r.copy()
    swap_history(noisy, 1)
    s["bad"] = net.predict(w, x, noisy, "inside")
    err = 0.0
    if check:
        saved = noisy.tobytes()
        for direction, target, expected in (
            (-1, r.tobytes(), "inside"),
            (1, saved, "bad"),
            (-1, r.tobytes(), "inside"),
        ):
            swap_history(noisy, direction)
            assert noisy.tobytes() == target
            scores = net.predict(w, x, noisy, "inside")
            assert s[expected].tobytes() == scores.tobytes()
        external = net.reference(w, x, r)
        err = float(np.max(abs(external - s["inside"])))
        if err > 1e-8:
            raise ValueError("external arithmetic mismatch")
        for a, b in zip(s["inside"], external, strict=True):
            if not np.array_equal(groups_of(a), groups_of(b)):
                raise ValueError("external ordering mismatch")
    return s, err


def groups_of(a):
    return np.unique(np.round(a, 8), return_inverse=True)[1].astype("<u2")


def forecast(fitted, state, prefix, check):
    # Produce one ranking for every tick, before the evaluator sees any labels.
    reader = Reader(state)
    max_error = 0.0
    for start in range(0, len(prefix), 48):
        block = [reader.add(v) for v in prefix[start : start + 48]]
        x, r, valid = [np.stack([row[j] for row in block]) for j in range(3)]
        scores, err = raw_scores(fitted, x, r, check)
        max_error = max(err, max_error)
        for i, row in enumerate(block):
            flt = valid[i]
            by_key = {
                **row[3],
                **{k: v[i] for k, v in scores.items()},
                "bank": np.zeros(len(flt)),
            }
            assert len(by_key) == len(METHODS)
            dist = {k: np.round(by_key[k][flt], 8) for k in METHODS}
            gaps = {}
            for k, v in dist.items():
                if len(v) < 2 or not np.isfinite(v).all():
                    raise ValueError("no alternatives")
                best, top = np.partition(v, -2)[-2:]
                gaps[k] = float(np.round(top - best, 8))
            yield flt, dist, gaps, max_error


def calibrate(groups, cohort, fitted):
    examples = []
    for ref, series in partitions(groups, cohort, True):
        state = rank.fit(ref)
        for _, _, gaps, _ in forecast(fitted, state, series[:-1], False):
            examples.append(gaps)
    return {
        k: float(np.quantile([d[k] for d in examples], 0.9, method="higher"))
        for k in METHODS
    }


def evaluate(fitted, state, series, limits):
    alarm = {k: [] for k in METHODS}
    events = []
    false = {k: 0 for k in METHODS}
    predictions = forecast(fitted, state, series[:-1], True)
    err = 0.0
    for (available, scores, gap, err), (t, past, fresh) in zip(
        predictions, transitions(series), strict=True
    ):
        for k in METHODS:
            hit = gap[k] > limits[k]
            alarm[k].append("1" if hit else "0")
            false[k] += int(hit and not fresh)
        if fresh:
            choices = [d for i, d in enumerate(rank.names(state)) if available[i]]
            assert choices == sorted(set(rank.names(state)) - past)
            pos = [i for i, d in enumerate(choices) if d in fresh]
            ordered = {
                k: base64.b64encode(groups_of(v).tobytes()).decode("ascii")
                for k, v in scores.items()
            }
            events.append({"t": t, "n": len(fresh), "pos": pos, "ranks": ordered})
    alerts = {k: seq.count("1") for k, seq in alarm.items()}
    return {
        "ticks": len(series) - 1,
        "events": events,
        "alarm": {k: "".join(seq) for k, seq in alarm.items()},
        "alerts": alerts,
        "false": false,
        "delta": err,
    }


def run(root, cohort):
    groups, _ = projects(root)
    fitted, loss = train(groups, cohort)
    limits = calibrate(groups, cohort, fitted)
    state = rank.fit(groups["train" + cohort])
    data = [
        evaluate(fitted, state, series, limits)
        for _, series in partitions(groups, cohort, False)
    ]
    return {
        "cohort": cohort,
        "methods": list(METHODS),
        "controls": list(CONTROL),
        "projects": data,
        "training": loss,
        "thresholds": limits,
        "external": max(row["delta"] for row in data),
        "restored": True,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            run(sys.argv[1], sys.argv[2]),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
