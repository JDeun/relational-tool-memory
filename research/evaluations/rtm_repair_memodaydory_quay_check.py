"""Public QUAY consistency checks. Never load, infer or regenerate labels.

Use only public binary streams, aggregate counts and seals. Accuracy needs
the separate on-device replay and is not independently established here.
"""

import re
import sys
from pathlib import Path

import rtm_repair_memodaydory_quay_calls as c
import rtm_repair_memodaydory_quay_grade as g
from rtm_repair_memodaydory_tide_grade import _bounds, _diff

N = 7168


def check(ok):
    if not ok:
        raise ValueError("QUAY public invariant failed")


def comparison(s, ref):
    check(s["correct"] + s["fixedByInternal"] == ref["correct"] + s["lostByInternal"])
    check(s["total"] == ref["total"] == s["deferred"] + s["nondeferred"])
    check(
        0 <= s["correct"] <= s["total"]
        and 0 <= s["nondeferredErrors"] <= s["nondeferred"]
    )


def score(s, ref, bits, internal):
    comparison(s, ref)
    check(s["total"] == N)
    check(s["deferred"] == bits["defer"].count("1"))
    check(s["languageDisagreements"] == _diff(bits["bits"][::2], bits["bits"][1::2]))
    d = _diff(bits["bits"], internal["bits"])
    check(
        d == s["bitDisagreementsInternal"] == s["fixedByInternal"] + s["lostByInternal"]
    )
    check(s["nuisanceBitChanges"] == g._nuisance(bits["bits"]))
    check(s["nuisanceDeferChanges"] == g._nuisance(bits["defer"]))
    check(s["deferDisagreementsInternal"] == _diff(bits["defer"], internal["defer"]))
    check(s["correct"] == 2 * s["pairedCorrect"] + s["languageDisagreements"])
    lo, hi = _bounds(s)
    check(s["brierRange"] == [lo, hi] and lo - 1e-12 <= s["brier"] <= hi + 1e-12)
    for k, group in s.items():
        if k.startswith("by"):
            for name, x in group.items():
                comparison(x, ref[k][name])
            for field in (
                "total",
                "deferred",
                "correct",
                "lostByInternal",
                "fixedByInternal",
                "nondeferredErrors",
            ):
                check(sum(x[field] for x in group.values()) == s[field])
    for name, a in s["byTool"].items():
        b = s["leaveOneToolOut"][name]
        comparison(b, ref["leaveOneToolOut"][name])
        for field in ("correct", "total", "deferred", "nondeferredErrors"):
            check(a[field] + b[field] == s[field])


def audit(root):
    for name in ("train", "targets"):
        check(not (root / (name + ".json")).exists())
        check(
            re.fullmatch(
                r"[0-9a-f]{64}  " + name + r"\.json\n",
                (root / (name + ".sha256")).read_text(),
            )
        )
    c.verify(root, "policy", "choices")
    c.verify(root, "forecast", "predictions")
    for stage in ("capture", "policy", "forecast"):
        extra = {
            "capture": [],
            "policy": ["choices.json"],
            "forecast": ["predictions.json"],
        }[stage]
        rows = (root / (stage + ".sha256")).read_text().splitlines()
        for line, file in zip(
            rows, [stage + ".npz", stage + ".json", *extra], strict=True
        ):
            check(re.fullmatch("[a-f0-9]{64}  " + re.escape(file), line))
    a = c.read(root, "choices")
    p = c.read(root, "predictions")
    visits = c.visits(a, 128)
    for q, b in zip(visits, c.read(root, "probes"), strict=True):
        check(set(b) == q)
    stats = c.read(root, "stats")
    result = c.read(root, "summary")
    check(result["rows"] == N and result["worlds"] == 128)
    check(set(result["seeds"]) == set(g.SEEDS) == set(a) == set(p) == set(stats))
    for seed, data in result["seeds"].items():
        g._validate(a[seed], p[seed], stats[seed], range(N))
        check(data["stats"] == stats[seed])
        scores = data["scores"]
        for name in g.ARMS:
            s = scores[name]
            score(s, scores["internal"], p[seed][name], p[seed]["internal"])
            check(s["brier"] == stats[seed]["brier"][name])
        for arm in g.CHOICE_ARMS:
            bits = a[seed][arm]
            y = data["choices"][arm]
            check(y["counts"] == [bits.count(k) for k in ("0", "1")])
            check(y["nuisanceChanges"] == g._nuisance(bits))
            check(y["disagreeInternal"] == _diff(bits, a[seed]["internal"]))
            check(y["explicitMatches"] == y["byRequest"]["explicit"])
        for arm, ref in (
            ("folded", "internal"),
            ("restored", "internal"),
            ("erased", "uniform"),
            ("withdrawn", "uniform"),
        ):
            check(
                (a[seed][arm] == a[seed][ref] and p[seed][arm] == p[seed][ref])
                or not data["criteria"][{"folded": "foldExact"}.get(arm, arm)]
            )
        for arm, comp in data["accuracyByControl"].items():
            d = scores["internal"]["correct"] - scores[arm]["correct"]
            margins = {
                name: x["correct"] - scores[arm]["leaveOneToolOut"][name]["correct"]
                for name, x in scores["internal"]["leaveOneToolOut"].items()
            }
            check(comp["correctGain"] == d and comp["leaveOneToolOut"] == margins)
            check(comp["strict"] == (min([d, *margins.values()]) > 0))
        check(
            data["strictAccuracy"]
            == all(q["strict"] for q in data["accuracyByControl"].values())
        )
        check(data["mechanism"] == all(data["criteria"].values()))
        for name in ("uniform", "upper", "upperAtInternal", "withdrawn", "erased"):
            check(
                abs(result["audit"][seed]["brier"][name] - scores[name]["brier"])
                < 1e-12
            )
        flips = list(result["audit"][seed]["internalVsBefore"].values())
        check(sum(x["total"] for x in flips) == N)
        check(sum(x["correctBefore"] for x in flips) == scores["before"]["correct"])
        check(sum(x["correctAfter"] for x in flips) == scores["internal"]["correct"])
        for x in flips:
            check(
                x["correctBefore"] + x["wrongToCorrect"]
                == x["correctAfter"] + x["correctToWrong"]
            )
        check(
            data["earlyCueAdvantage"]
            == all(
                data["choices"]["internal"]["byForm"][form]
                > data["choices"][arm]["byForm"][form]
                for form in ("negation", "correction")
                for arm in ("late", "direct")
            )
        )
        for field in ("strictAccuracy", "mechanism", "earlyCueAdvantage"):
            check(result[field] == all(x[field] for x in result["seeds"].values()))
    return len(g.SEEDS) * len(g.ARMS) * N


if __name__ == "__main__":
    print(audit(Path(sys.argv[1])))
