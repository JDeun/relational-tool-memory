"""Locked comparison with independent tree scores and paired contrasts."""

import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
from failure_score import score
from failure_world import Ledger, exam, response

SHA = {
    "a": "d57943b7c7274897ecfca00869cd1e11e2851e33ecc2c31bdb79ab4453ec35df",
    "b": "13404f33f65318ff87bcfd697eca45a0a8fafeb5dae9c42a5b4bb04aa55510dc",
}
ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-failure-491"
METRICS = ("path", "block", "both", "net")
SELECT = ("all", "omit0", "omit1", "omit2", "omit3")
BRANCHES = ("inside", "off", "negative", "late", "reverse_order", "expanded", "refit")


def paired(candidate, competitor, truth, n, costs):
    """World is the unit. The normal CI is exploratory and conditional on fitted models."""

    def outcome(entry):
        a = np.array(entry["trace"])
        ix = np.arange(len(a))
        y = a[ix, (a >= 3).sum(1)]
        success = (y == truth).astype(int)
        fees = np.sum(costs * np.stack([(a == k).any(1) for k in (3, 4)], 1), axis=1)
        return a, success, n * success - fees

    x, u, c = outcome(candidate)
    y, v, d = outcome(competitor)
    gap = c - d
    se = gap.std(ddof=1) / len(gap) ** 0.5
    return {
        "won": int((u > v).sum()),
        "lost": int((u < v).sum()),
        "first_changed": int((x[:, 0] != y[:, 0]).sum()),
        "answer_changed": int(
            (
                x[np.arange(len(x)), (x >= 3).sum(1)]
                != y[np.arange(len(y)), (y >= 3).sum(1)]
            ).sum()
        ),
        "cost_adjusted_mean": float(gap.mean()),
        "interval": [float(gap.mean() + z * se) for z in (-1.96, 1.96)],
    }


def compare(data, scores, arch):
    methods = data["methods"]
    base = arch + "_inside"
    compare_to = ["direct"] + [
        arch + "_" + s for s in ("off", "negative", "late", "reverse_order", "refit")
    ]
    extra = compare_to + ["boundary"]
    gaps = {}
    for k in extra:
        gaps[k] = paired(
            methods[base],
            methods[k],
            np.array(data["truth"]),
            np.array(data["n"]),
            np.array(data["costs"]),
        )
    margins = {
        part: {
            metric: scores[base][part][metric]
            - max(scores[alt][part][metric] for alt in compare_to)
            for metric in METRICS
        }
        for part in SELECT
    }
    adjusted = {
        part: {
            metric: scores[base][part][metric]
            - max(scores[alt][part][metric] for alt in extra)
            for metric in METRICS
        }
        for part in SELECT
    }
    x = methods[base]
    y = methods[arch + "_expanded"]
    group = np.array(data["group"])
    # Index 0..5 identifies the pair, irrespective of whether its cells were collapsed.
    attn = np.array(x["attention"]).reshape(len(group), 2, 6).sum(1)
    matches = attn.argmax(1) == np.array(data["pair"])
    hits = [int(matches[group == i].sum()) for i in range(3)]
    return {
        "margins": margins,
        "with_boundary": adjusted,
        "strict_with_boundary": all(
            v > 0 for row in adjusted.values() for v in row.values()
        ),
        "paired": gaps,
        "all_strict": all(v > 0 for row in margins.values() for v in row.values()),
        "pair_hits": hits,
        "trace_differences": int(
            (np.array(x["trace"]) != np.array(y["trace"])).any(1).sum()
        ),
        "expanded_error": float(
            np.max(np.abs(np.array(x["joint"]) - np.array(y["joint"])))
        ),
        "weight_replay": x["attention"] == x["undo"]["attention"]
        and x["edit"]["attention"] == x["redo"]["attention"],
    }


def verify(tag, boundary):
    raw = (ROOT / (tag + ".json.xz")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA[tag]
    data = json.loads(lzma.decompress(raw))
    assert data["split"] == tag
    truth = exam(tag)
    for k, z in {
        "group": truth.group,
        "truth": truth.cause,
        "replies": response(truth.cause, truth.error),
        "oracle": truth.oracle,
        "pair": truth.pair,
        "edited_slot": Ledger(truth.public).position,
        **vars(truth.public),
    }.items():
        assert np.array_equal(data[k], z)
    assert np.array_equal(np.bincount(truth.group), [128] * 4)
    assert ((truth.pair == -1) == (truth.group == 3)).all()
    assert set(truth.pair.tolist()) == {-1, 2, 3}
    assert set(data["methods"]) == {"direct", "oracle"} | {
        a + "_" + s for a in ("pool", "gru") for s in BRANCHES
    }
    assert data["methods"]["oracle"]["joint"] == data["oracle"]
    data["methods"]["boundary"] = boundary
    scores = score(data)
    for method, metrics in scores.items():
        a = metrics["all"]
        assert a["cases"] == a["n0"] + a["n1"] + a["n2"] == 512
        assert a["expected"] <= scores["oracle"]["all"]["expected"] + 1.0e-7
        if method != "oracle":
            assert {"edit", "undo", "redo"} <= data["methods"][method].keys()
            assert a["recovered"] <= a["edited_lost"]
    return {
        "speeds": data["speeds"],
        "scores": scores,
        "comparisons": {a: compare(data, scores, a) for a in ("pool", "gru")},
    }


if __name__ == "__main__":
    supplement = (ROOT / "boundary.json.xz").read_bytes()
    assert (
        hashlib.sha256(supplement).hexdigest()
        == "6b5e2ebbc4a2a8ad46e94de7c5a225ac7a6f098973b89dde3b7e4a35abf1b280"
    )
    aux = json.loads(lzma.decompress(supplement))
    print(
        json.dumps(
            {s: verify(s, aux[s]) for s in SHA},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
