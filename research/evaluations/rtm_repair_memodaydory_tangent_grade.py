"""Count per-row exits and grade paired decisions without peer transfer."""

import numpy as np


def _validate(signals, allowed, truth):
    if (
        type(signals) is not np.ndarray
        or signals.dtype != np.float64
        or signals.ndim != 4
        or signals.shape[2:] != (2, 3)
        or not signals.size
        or not np.isfinite(signals).all()
    ):
        raise ValueError("Expected finite FP64 scores [arms,pairs,2,3]")
    if (
        type(allowed) is not np.ndarray
        or allowed.dtype != np.bool_
        or allowed.shape != signals.shape[:3]
        or type(truth) is not np.ndarray
        or truth.dtype != np.bool_
        or truth.shape != signals.shape[1:3]
    ):
        raise ValueError("Expected boolean allowed [arms,pairs,2] and truth [pairs,2]")
    if (allowed[..., 0] != allowed[..., 1]).any() or (
        allowed & (np.abs(signals[..., 0]) >= 0.25)
    ).any():
        raise ValueError("Intervention requires two weak endpoints")


def _split(mask, right):
    return [int((mask & right).sum()), int((mask & ~right).sum())]


def summarize(signals, allowed, truth):
    """Return one JSON-ready dictionary per arm, in input order.

    A positive score predicts True. The first confident exit at 42 or 46
    wins; 51 is mandatory otherwise. All counts are rows except 'both'
    (pairs with two hits) and 'work' (row-layers after 42).

    hits, exits [42,46,51] and earlyHits [42,46] describe the selected exits.
    eligible, eligibleHits, eligible46 and eligibleWrong46 restrict row,
    hit, exit-at-46 and error-at-46 counts to the arm's allowed mask.

    fixed/lost compare selected hits to arm 0. fixedAt46/lostAt46 count the
    subset exiting at 46 in this arm. fixed46/lost46 require both arms to
    exit at 46. readoutRows46, readoutHits46, readoutFixed46, readoutLost46
    and changedSign46 compare the 46 scores alone, even if weak, on rows
    reaching 46 in both arms. new46, sameSignNew46 and changedSignNew46
    count [right, wrong] on 51-to-46 transitions, partitioned by whether
    the sign at 46 (score > 0) agrees with arm 0.
    """
    _validate(signals, allowed, truth)
    at42 = np.abs(signals[..., 0]) >= 0.25
    at46 = ~at42 & (np.abs(signals[..., 1]) >= 0.25)
    at51 = ~(at42 | at46)
    correct = (signals > 0) == truth[..., None]
    hit = np.where(
        at42, correct[..., 0], np.where(at46, correct[..., 1], correct[..., 2])
    )
    report = []
    for i, right in enumerate(hit):
        exits = [int(mask[i].sum()) for mask in (at42, at46, at51)]
        fixed = right & ~hit[0]
        lost = ~right & hit[0]
        overlap = at46[i] & at46[0]
        reached = ~at42[i] & ~at42[0]
        readout = correct[i, ..., 1]
        plain = correct[0, ..., 1]
        changed = (signals[i, ..., 1] > 0) != (signals[0, ..., 1] > 0)
        new = at46[i] & at51[0]
        report.append(
            {
                "hits": int(right.sum()),
                "both": int(right.all(axis=1).sum()),
                "exits": exits,
                "earlyHits": [int((right & mask[i]).sum()) for mask in (at42, at46)],
                "work": 4 * exits[1] + 9 * exits[2],
                "eligible": int(allowed[i].sum()),
                "eligibleHits": int((allowed[i] & right).sum()),
                "eligible46": int((allowed[i] & at46[i]).sum()),
                "eligibleWrong46": int((allowed[i] & at46[i] & ~right).sum()),
                "fixed": int(fixed.sum()),
                "lost": int(lost.sum()),
                "fixedAt46": int((fixed & at46[i]).sum()),
                "lostAt46": int((lost & at46[i]).sum()),
                "fixed46": int((fixed & overlap).sum()),
                "lost46": int((lost & overlap).sum()),
                "readoutRows46": int(reached.sum()),
                "readoutHits46": int((reached & readout).sum()),
                "readoutFixed46": int((reached & readout & ~plain).sum()),
                "readoutLost46": int((reached & ~readout & plain).sum()),
                "changedSign46": int((reached & changed).sum()),
                "new46": _split(new, right),
                "sameSignNew46": _split(new & ~changed, right),
                "changedSignNew46": _split(new & changed, right),
            }
        )
    return report


def _exit(row):
    for j, value in enumerate(row):
        if j == 2 or abs(float(value)) >= 0.25:
            return j, float(value) > 0


def verify(signals, allowed, truth, report):
    """Recompute every key by scalar endpoint decisions, raising on mismatch."""
    _validate(signals, allowed, truth)
    if type(report) is not list or len(report) != len(signals):
        raise ValueError("Expected a list with one summary per arm")
    for i, arm in enumerate(signals):
        counts = dict.fromkeys(
            (
                "hits",
                "both",
                "work",
                "eligible",
                "eligibleHits",
                "eligible46",
                "eligibleWrong46",
                "fixed",
                "lost",
                "fixedAt46",
                "lostAt46",
                "fixed46",
                "lost46",
                "readoutRows46",
                "readoutHits46",
                "readoutFixed46",
                "readoutLost46",
                "changedSign46",
            ),
            0,
        )
        counts["exits"] = [0, 0, 0]
        for key in ("earlyHits", "new46", "sameSignNew46", "changedSignNew46"):
            counts[key] = [0, 0]
        for pair, rows in enumerate(arm):
            both = True
            for side, row in enumerate(rows):
                target = bool(truth[pair, side])
                base = signals[0, pair, side]
                j, answer = _exit(row)
                k, previous = _exit(base)
                right = answer == target
                both &= right
                counts["hits"] += right
                counts["exits"][j] += 1
                counts["work"] += (42, 46, 51)[j] - 42
                if j < 2:
                    counts["earlyHits"][j] += right
                if allowed[i, pair, side]:
                    counts["eligible"] += 1
                    counts["eligibleHits"] += right
                    if j == 1:
                        counts["eligible46"] += 1
                        counts["eligibleWrong46"] += not right
                if answer != previous:
                    key = "fixed" if right else "lost"
                    counts[key] += 1
                    if j == 1:
                        counts[key + "At46"] += 1
                        if k == 1:
                            counts[key + "46"] += 1
                if j != 0 and k != 0:
                    now = float(row[1]) > 0
                    before = float(base[1]) > 0
                    counts["readoutRows46"] += 1
                    counts["readoutHits46"] += now == target
                    if now != before:
                        counts["changedSign46"] += 1
                        key = "readoutFixed46" if now == target else "readoutLost46"
                        counts[key] += 1
                    if j == 1 and k == 2:
                        key = "sameSignNew46" if now == before else "changedSignNew46"
                        counts["new46"][int(not right)] += 1
                        counts[key][int(not right)] += 1
            counts["both"] += both
        entry = report[i]
        if type(entry) is not dict or entry.keys() != counts.keys():
            raise ValueError(f"Invalid summary keys for arm {i}")
        for key, expected in counts.items():
            value = entry[key]
            if (
                type(value) is not type(expected)
                or (type(value) is list and any(type(x) is not int for x in value))
                or value != expected
            ):
                raise ValueError(f"Incorrect {key} in arm {i}")
    return True
