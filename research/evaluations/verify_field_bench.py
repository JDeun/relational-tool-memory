"""Validate and aggregate interleaved CPU profiles independently."""

import json
from collections import defaultdict

import numpy as np
from verify_field import BASE, decide, read


def summarize(rows):
    result = {}
    for key in (
        "encode",
        "infer",
        "construct",
        "select",
        "probe",
        "publish",
        "request",
        "edit",
        "propagate",
        "read",
        "repair",
        "resident",
        "evidence",
    ):
        x = np.asarray([r[key] for r in rows])
        result[key] = [int(x.sum()), float(np.median(x)), float(np.percentile(x, 95))]
    return result


def main():
    rows = json.loads((BASE / "timing.json").read_bytes())
    assert len(rows) == 3 * 128 * 6
    facts = {}
    for tag in ("a", "b"):
        raw, _ = read(tag)
        for offset in (0, 256):
            for i in range(offset, offset + 32):
                facts[tag, i] = raw["cases"][i]
        del raw
    seen = set()
    checked = defaultdict(list)
    for r in rows:
        rep, tag, idx, m, b = [r[k] for k in ("rep", "tag", "idx", "method", "backend")]
        key = (rep, tag, idx, m, b)
        assert key not in seen and rep in range(3)
        seen.add(key)
        assert m in ("inside", "external", "mixed") and b in ("dense", "sparse")
        rec = facts[tag, idx]
        src = rec["outputs"][m]
        assert r["result"] == src["own"]["pick"]
        assert r["reply"] == src["own"]["reply"] and r["action"] == src["own"]["action"]
        assert r["after"] == decide(src["audit"][1]["q"])
        assert r["request"] == sum(
            r[k] for k in ("encode", "infer", "construct", "select", "probe", "publish")
        )
        assert r["repair"] == sum(r[k] for k in ("edit", "propagate", "read"))
        assert all(
            r[k] >= 0
            for k in (
                "encode",
                "infer",
                "construct",
                "select",
                "probe",
                "publish",
                "edit",
                "propagate",
                "read",
            )
        )
        r["correct"] = int(r["result"] == rec["truth"])
        for w in ("all", str(len(rec["public"]["bits"][0]))):
            checked[f"{w}-{m}-{b}-{rep}"].append(r)
            checked[f"{w}-{m}-{b}-pooled"].append(r)
    summary = {}
    for k, group in checked.items():
        n = sum(r["correct"] for r in group)
        summary[k] = {
            "rows": len(group),
            "correct": n,
            "ns_per_correct": sum(r["request"] for r in group) / n,
            **summarize(group),
        }
    print(json.dumps(summary, sort_keys=True, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
