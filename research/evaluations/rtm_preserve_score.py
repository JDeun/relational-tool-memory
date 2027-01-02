"""Audit sealed trajectories with a separate environment replay and scalar readout."""

import hashlib
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rtm_preserve_verify import check

METHODS = [
    "select",
    "plain",
    "all",
    "shuffle",
    "soft",
    "conflict",
    "ridge",
    "refit",
    "frozen",
    "kernel",
]
TARGETS = np.array([1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0])
ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-preserve-504"


def audit(model, history, width):
    # Rebuild the row maps, avoiding all model, policy and solver imports.
    ids = np.array([4 * i + row[:4].index(1) for i, row in enumerate(history)])
    fit = np.r_[ids, ids + 32, 128:136]
    test = np.r_[ids + 64, ids + 96, 136:152]
    f = np.asarray(model["features"])[:, :width]
    b = np.asarray(model["base"])
    x = f[fit]
    q = f[test]

    def predict(w):
        return (b[test] + q @ w >= 0).astype(int)

    def required(y):
        return np.r_[np.tile(4.0 * np.asarray(y) - 2, 2) - b[fit[:16]], np.zeros(8)]

    def refit(y):
        return np.linalg.lstsq(x, required(y), rcond=None)[0]

    def project(w, old, new):
        movable = np.tile(np.asarray(new) != old, 2)
        r = x[~np.r_[movable, np.zeros(8, bool)]]
        rank = int(np.linalg.matrix_rank(r))
        # Null space from the *right* vectors, rather than deflating the edit.
        if not movable.any() or rank == width:
            return w, rank, r
        free = np.linalg.svd(r, full_matrices=True)[2][rank:].T
        a = x[:16][movable]
        e = required(new)[:16][movable] - a @ w
        return w + free @ np.linalg.lstsq(a @ free, e, rcond=None)[0], rank, r

    return x, predict, required, refit, project


def encode(a):
    return "".join(map(str, a.tolist()))


def stamp(w, p):
    return [hashlib.sha256(w.astype("<f8").tobytes()).hexdigest(), encode(p)]


def metrics(p, prev, frozen, truth, anchor, peer):
    ids = np.array([anchor, peer])
    other = np.ones(8, dtype=bool)
    other[ids] = False
    now = p[:16].reshape(2, 8) == truth
    before = prev[:16].reshape(2, 8) == truth
    both = now[:, ids].all()
    general = p[16:] == TARGETS
    old_general = frozen[16:] == TARGETS
    return Counter(
        {
            k: int(v)
            for k, v in {
                "anchor": now[:, anchor].all(),
                "peer": now[:, peer].all(),
                "joint": both,
                "en": now[0, ids].sum(),
                "ko": now[1, ids].sum(),
                "other": now[:, other].sum(),
                "lost": (before[:, other] & ~now[:, other]).sum(),
                "gained": (~before[:, other] & now[:, other]).sum(),
                "overall": now.sum(),
                "untouched_correct": before[:, other].sum(),
                "general": general.sum(),
                "general_flips": (p[16:] != frozen[16:]).sum(),
                "general_lost": (old_general & ~general).sum(),
                "general_gained": (~old_general & general).sum(),
                "fixed": both and not before[:, ids].all(),
                "broke": not both and before[:, ids].all(),
            }.items()
        }
    )


def audit_track(model, trial, expected, d):
    track = trial["tracks"][str(d)]
    hist = trial["history"]
    old = [row[-1] for row in hist]
    x, predict, required, refit, project = audit(model, hist, d)
    first = np.asarray(track["first"])
    assert first.shape == (d,)
    np.testing.assert_allclose(first, refit(old), rtol=1e-7, atol=1e-7)
    base = predict(np.zeros(d))
    start = predict(first)
    prior = {k: start for k in METHODS}
    prior.update(base=base, table=np.r_[old, old, base[16:]])
    w = first
    sums = defaultdict(Counter)
    by_event = defaultdict(Counter)
    worst = Counter()
    totals = Counter()
    minima = {"rank": int(np.linalg.matrix_rank(x)), "protected_rank": d}
    assert len(track["waves"]) == len(expected) == 4
    for wave, event, truth in zip(
        track["waves"], trial["events"], expected, strict=True
    ):
        anchor, peer = truth["anchor"], truth["peer"]
        proposal = old.copy()
        proposal[anchor] = event["reported"]
        new = event["observation"]["belief"]
        dirty = np.asarray(wave["provisional"])
        intended, rank, r = project(w, old, new)
        actual = {k: np.array(v) for k, v in wave["states"].items()}
        assert set(actual) == set(wave["predictions"]) == set(METHODS)
        assert all(v.shape == (d,) and np.isfinite(v).all() for v in actual.values())
        after = actual["select"]
        for a, b in [
            (intended, after),
            (project(w, old, proposal)[0], dirty),
            (refit(new), actual["refit"]),
        ]:
            np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7)
        out = {k: predict(v) for k, v in actual.items()}
        assert {k: encode(p) for k, p in out.items()} == wave["predictions"]
        jp = stamp(w, prior["select"])
        jd = stamp(dirty, predict(dirty))
        ja = stamp(after, out["select"])
        assert wave["journal"] == [jp, jd, jp, ja, jp, ja]
        event_counts = Counter(
            events=1, calls=truth["calls"], identified=int(truth["matched"])
        )
        minima["protected_rank"] = min(minima["protected_rank"], rank)
        count = 24 - len(r)
        totals.update(event_counts)
        totals.update(
            writes=int(count > 0),
            edit_rows=count,
            guard_rows=len(r) if count else 0,
            actual_changes=int(not np.array_equal(w, after)),
            rollbacks=1,
            training_hits=int(
                (
                    (
                        x[:16] @ after
                        + np.tile(4.0 * np.array(new) - 2, 2)
                        - required(new)[:16]
                        >= 0
                    )
                    == np.tile(new, 2)
                ).sum()
            ),
        )
        for name, diff in {
            "protected": r @ (after - w),
            "fit": x @ after - required(new),
            "refit_weight": after - actual["refit"],
            "dual_weight": after - actual["kernel"],
            "all_frozen": actual["all"] - first,
            "shuffle_frozen": actual["shuffle"] - first,
            "step_l2": np.linalg.norm(after - w),
        }.items():
            worst[name] = max(worst[name], float(np.max(np.abs(diff))))
        out.update(base=base, table=np.r_[new, new, base[16:]])
        for key in ("refit", "kernel", "frozen"):
            totals[key + "_different"] += int((out[key] != out["select"]).sum())
        for k, p in out.items():
            result = metrics(p, prior[k], base, truth["truth"], anchor, peer)
            sums[k].update(result)
            if k in ("select", "table", "plain", "refit"):
                z = by_event[truth["mode"] + "_" + k]
                z.update(event_counts)
                z.update(result)
        pre = predict(dirty)
        before = metrics(pre, prior["select"], base, truth["truth"], anchor, peer)
        clean = metrics(out["select"], pre, base, truth["truth"], anchor, peer)
        totals.update(
            provisional_joint=before["joint"],
            provisional_corrected=clean["fixed"],
            provisional_lost=clean["broke"],
        )
        old = new
        prior = out
        w = after
    return sums, totals, worst, minima, by_event


def merge(rows):
    assert len(rows) == 48
    scores = defaultdict(Counter)
    waves = defaultdict(Counter)
    sums = Counter()
    peaks = Counter()
    lows = {}
    for summary, counts, worst, minima, by_event in rows:
        sums.update(counts)
        for k, v in summary.items():
            scores[k].update(v)
        for k, v in by_event.items():
            waves[k].update(v)
        for k, v in worst.items():
            peaks[k] = max(peaks[k], v)
        for k, v in minima.items():
            lows[k] = min(lows.get(k, v), v)
    gaps = {}
    for k in scores:
        if k == "select":
            continue
        gaps[k] = {}
        for metric in ("anchor", "peer", "joint", "lost"):
            delta = [r[0]["select"][metric] - r[0][k][metric] for r in rows]
            gaps[k][metric] = [
                sum(delta),
                sum(delta) - max(delta),
                sum(delta) - min(delta),
            ]
    return {
        "scores": dict(scores),
        "by_event": dict(waves),
        "total": sums,
        "maximum": peaks,
        "minimum": lows,
        "difference_and_excluding_one": gaps,
    }


def score(tag):
    raw = (ROOT / f"q{tag}.json.xz").read_bytes()
    data = json.loads(lzma.decompress(raw))
    model = data["model"]
    assert (
        model["tag"] == tag
        and len(model["tokens"]) == 152
        and model["dense_error"] < 1.0e-8
    )
    assert np.shape(model["base"]) == (152,) and np.shape(model["features"]) == (
        152,
        48,
    )
    trials = data["trials"]
    assert len(trials) == 192
    groups = defaultdict(list)
    for i, trial in enumerate(trials):
        batch, j = divmod(i, 96)
        seed = 504101001 + batch * 1000 + j // 2
        budget = 1 + j % 2
        family = "linked" if j < 48 else "noisy"
        assert (trial["seed"], trial["budget"], trial["family"]) == (
            seed,
            budget,
            family,
        )
        expected = check(seed, family, budget, trial["history"], trial["events"])
        for d in (16, 48):
            groups[f"{batch + 1}-{budget}-{d}"].append(
                audit_track(model, trial, expected, d)
            )
    costs = {}
    h, o = model["shape"]
    for d in (16, 48):
        costs[str(d)] = {
            "coefficient_bytes": 8 * d,
            "one_backup_bytes": 8 * d,
            "basis_and_direction_bytes": 8 * (h * d + o),
            "old_features_and_offset_bytes": 8 * 24 * (d + 1),
            "uncached_factor_multiply_count": h * d + d + o,
            "cached_inner_product_width": d,
        }
    return {
        "tag": tag,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "weights": model["weights"],
        "shape": model["shape"],
        "tokens": sum(model["tokens"]),
        "costs": costs,
        "dense_max": model["dense_error"],
        "groups": {k: merge(rows) for k, rows in groups.items()},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [score(t) for t in ("06", "17")], sort_keys=True, allow_nan=False, indent=2
        )
    )
