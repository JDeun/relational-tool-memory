"""Check exact carry-over from the frozen wording test and quantify readout rescue."""

import hashlib
import json
import lzma

import numpy as np
from verify_switch import DIR, agreement, logged, scores

FORMS = ("original", "alternate", "other", "korean")
CONDITIONS = ("frozen", "remap", "wrong")


def audit(data, origin, s):
    src = origin[s]
    held = src["held"]
    _, gain, _, k = logged(held)
    truth = gain > 0
    old = np.array(held["previous"])
    result = {}
    for form in FORMS:
        rows = {}
        for key in CONDITIONS:
            item = data[form][key]["out"][s]
            margin = np.array(item["native"])
            assert margin.shape == truth.shape and np.isfinite(margin).all()
            report = scores(margin > 0, truth, gain, old, k)
            rows[key] = {
                "metrics": report,
                "replay_error": item["max_error"],
                "replay_flips": item["disagree"],
            }
        if form in ("original", "alternate"):
            reference = (
                src["results"]["inside"]["hook"]
                if form == "original"
                else src["ablation"]["unseen"]["hook"]
            )
            cmp = agreement(data[form]["frozen"]["out"][s]["native"], reference)
            assert cmp["flips"] == 0 and cmp["max_error"] < 0.001
            rows["cross_run"] = cmp
        if form == "original":
            origin_cmp = agreement(
                data[form]["frozen"]["out"][s]["native"],
                data[form]["remap"]["out"][s]["native"],
            )
            assert origin_cmp["max_error"] < 0.001 and not origin_cmp["flips"]
        hits = {key: rows[key]["metrics"]["all"]["both"] for key in CONDITIONS}
        result[form] = {"counts": hits, "items": rows}
    for form in FORMS[1:]:
        cnt = result[form]["counts"]
        diff = cnt["remap"] - cnt["frozen"]
        lost = result["original"]["counts"]["frozen"] - cnt["frozen"]
        result[form].update(
            change=diff,
            lost=lost,
            above_wrong=cnt["remap"] > cnt["wrong"],
            meets=(lost > 0 and 2 * diff >= lost and cnt["remap"] > cnt["wrong"]),
        )
    return result


def main():
    report = {}
    for tag in ("06", "17"):
        raw = (DIR / f"address{tag}.json.xz").read_bytes()
        loaded = json.loads(lzma.decompress(raw))
        ref = (DIR / f"slots{tag}.json.xz").read_bytes()
        assert (
            loaded["tag"] == tag and loaded["source"] == hashlib.sha256(ref).hexdigest()
        )
        original = json.loads(lzma.decompress(ref))
        info = {
            form: {key: loaded[form][key]["attention"] for key in CONDITIONS}
            for form in FORMS
        }
        report[tag] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "attention": info,
            "lengths": loaded["lengths"],
            **{s: audit(loaded, original, s) for s in ("a", "b")},
        }
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
