"""R5728. Build strictly as-of features for public CI latency replay."""

import json
from collections import Counter
from datetime import datetime

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_capture as capture
import rtm_carry_online_budget_confirmation_source_order_elapsed as previous

source, check = previous.source, previous.check
REG = "823e60e275131eacad4b2b210dd6c0485c912043"
LOCK = "721841240a8c756c0768f0a092d3745fc42419af92a352a3ba064b2232217904"
RUNS = check.ROOT / "rtm-autoresearch-5728-confirmation-source-ci_train_runs.json"
DIGEST = "4a2c829eafc571dd1e52698bfe63de5ae7879cb72a41d89b025a2b629207974e"
DEST = check.ROOT / "rtm-autoresearch-5728-confirmation-source-ci_train.json"
RAW = DEST.with_suffix(".npz")
PAST = {
    223: "6628953addea321ec5e5110ddfbaa47b2d0149a3ba52de5f404fc85813526895",
    225: "5744657a8d7762f858375269e0fb8bdb223be349e070e78ce9eb1bec422a3858",
    238: "ebdb2cebf7815f0a0b45d5d14436212ee99ae22d3e49fd9b0bcee1bf07692eff",
    291: "39b398b8c218b950f37f5aa25b45fd1aee71a72b77bf1b405052c7527604b589",
    420: "d1755ccd43389bc7cac06b82cb3c45b4dfac2ce99da936766d0f40e691d28953",
}
KEYS = ("run", "registration", "source", "metadata", "window", "featureNames", "price")
FEATURES = (
    "duration1",
    "duration2",
    "duration3",
    "duration4",
    "age1",
    "age2",
    "age3",
    "age4",
    "startGap1",
    "startGap2",
    "startGap3",
    "starts15min",
    "pr",
    "pastPR",
    "daySin",
    "dayCos",
)
PRICE = 0.02


def old_heads():
    seen = set()
    for k, h in PAST.items():
        path = check.ROOT / f"rtm-autoresearch-{k}-evidence.json"
        if check.sha(path) != h:
            raise ValueError("Old cohort modified")
        seen.update(r["head"] for r in json.loads(path.read_text())["cases"])
    return seen


def read(name, path, digest):
    if check.sha(path) != digest:
        raise ValueError("Unrecognized run metadata")
    return capture.validate(name, json.loads(path.read_text()))


def seconds(t):
    return int(datetime.fromisoformat(t).timestamp())


def reason(r):
    if r["run_attempt"] != 1:
        return "retry"
    if r["status"] != "completed" or r["conclusion"] not in ("success", "failure"):
        return "status"
    if r["updated_at"] <= r["created_at"]:
        return "nonpositive"
    return None


def construct(rows, earlier, excluded, cut):
    # Keep status and outcome out of current features. The cohort definition
    # (first attempts, completed by cutoff) is retrospective and reported.
    combined = earlier + rows
    if len({r["id"] for r in combined}) != len(combined):
        raise ValueError("Nonunique run ID")
    start = np.array([seconds(r["created_at"]) for r in combined])
    end = np.array([seconds(r["updated_at"]) for r in combined])
    if (np.diff(start) < 0).any():
        raise ValueError("Runs out of chronological order")
    ids = np.array([r["id"] for r in combined])
    head = np.array([r["head_sha"] for r in combined])
    pr = np.array([r["event"] == "pull_request" for r in combined])
    done = np.array([reason(r) is None for r in combined])
    seen = set(excluded) | set(head[: len(earlier)])
    omitted = Counter()
    keep = []
    observations = []
    origins = []
    requests = []
    for i in range(len(earlier), len(combined)):
        r = combined[i]
        duplicate = head[i] in seen
        seen.add(head[i])
        why = reason(r)
        if why:
            omitted[why] += 1
            continue
        if end[i] > cut:
            omitted["afterCutoff"] += 1
            continue
        if duplicate:
            omitted["duplicate"] += 1
            continue
        t = start[i]
        eligible = np.flatnonzero(done & (end < t) & (head != head[i]))
        previous = []
        used = set()
        for j in eligible[np.lexsort((ids[eligible], end[eligible]))[::-1]]:
            if head[j] in used:
                continue
            previous.append(int(j))
            used.add(head[j])
            if len(previous) == 4:
                break
        past = np.flatnonzero(start < t)
        if len(previous) != 4 or len(past) < 3:
            omitted["insufficientHistory"] += 1
            continue
        recent = past[-3:][::-1]
        day = 2 * np.pi * (t % 86400) / 86400
        raw = np.r_[
            end[previous] - start[previous],
            t - end[previous],
            t - start[recent],
            np.sum(start[past] >= t - 900),
            2.0 * pr[i] - 1,
            2.0 * pr[previous].mean() - 1,
            np.sin(day),
            np.cos(day),
        ]
        keep.append(i)
        origins.append(previous)
        requests.append(recent)
        observations.append(raw)
    if not keep:
        raise ValueError("No eligible rows")
    if len(keep) + sum(omitted.values()) != len(rows):
        raise ValueError("Unreconciled cohort")
    past = np.array(origins)
    lags = np.array(requests)
    if not (
        (end[past] < start[keep, None]).all()
        and (start[lags] < start[keep, None]).all()
    ):
        raise ArithmeticError("Future data in features")
    return {
        "ids": ids[keep],
        "head": head[keep],
        "pr": pr[keep],
        "start": start[keep],
        "duration": end[keep] - start[keep],
        "observations": np.array(observations),
        "origin": ids[past],
        "requests": ids[lags],
    }, dict(omitted)


def scale(x, location, spread):
    if (
        x.ndim != 2
        or x.shape[1] != 16
        or not np.isfinite(x).all()
        or (x[:, :12] < 0).any()
    ):
        raise ValueError("Bad observations")
    scaled = x.astype(float, copy=True)
    scaled[:, :12] = (np.log1p(x[:, :12]) - location) / (3 * spread)
    return np.clip(scaled, -1, 1).reshape(-1, 2, 8)


def encode(duration, limits):
    return np.searchsorted(limits, duration, side="left")


def materialize(name, rows, earlier, training=None):
    cut = seconds(capture.WINDOWS[name][1])
    v, removed = construct(rows, earlier, old_heads(), cut)
    x = v["observations"]
    if name == "train":
        if earlier or training is not None:
            raise ValueError("Cannot refit")
        transformed = np.log1p(x[:, :12])
        loc, sd = transformed.mean(0), transformed.std(0)
        sd = np.where(sd == 0, 1, sd)
        limits = np.floor(np.quantile(v["duration"], [0.25, 0.5])).astype(int)
        if limits[1] <= limits[0]:
            raise ValueError("Tied horizons")
    else:
        if training is None:
            raise ValueError("Frozen preprocessing required")
        loc, sd, limits = (training[k] for k in ("location", "spread", "limits"))
    v.update(
        location=loc,
        spread=sd,
        limits=limits,
        x=scale(x, loc, sd),
        y=encode(v["duration"], limits),
        recent=encode(x[:, :4], limits),
    )
    stats = {
        "total": len(rows),
        "included": len(x),
        "excluded": removed,
        "pr": int(v["pr"].sum()),
        "hours": len(np.unique(v["start"] // 3600)),
        "limitsSec": limits.tolist(),
        "classes": np.bincount(v["y"], minlength=3).tolist(),
    }
    return v, stats


def report():
    source.prev.verify(previous.DEST, LOCK)
    data, stats = materialize("train", read("train", RUNS, DIGEST), [])
    doc = {
        "run": 5728,
        "registration": REG,
        "source": LOCK,
        "metadata": DIGEST,
        "window": capture.WINDOWS["train"],
        "featureNames": FEATURES,
        "price": PRICE,
        "stats": stats,
        "earlier": PAST,
        "axes": {
            "ids/head/pr/start/duration": "eligible runs in creation order",
            "origin": "run IDs by reverse completion order",
            "requests": "three previous creation IDs",
            "observations": "unscaled time/count and coded flags, calendar position",
            "x": "sample, history/context, 8 scaled features",
            "y": "0 at most Q25, 1 at most median, 2 above median",
            "recent": "classes for four historical durations",
            "location/spread": "training log1p mean and scale",
        },
    }
    return doc, data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(*report(), DEST, KEYS)
