"""JETTY. Device-only scoring of matched presentations and real changes of convention."""

from math import isfinite

from rtm_repair_memodaydory_cove_grade import (
    _FIELDS,
    _bits,
    _hits,
    _keys,
    _majorities,
    _panel,
    _score,
)

SEEDS = ("993201", "993202")
CONTROLS = (
    "direct",
    "linear",
    "full",
    "joint",
    "constant",
    "fixed",
    "always",
    "erased",
    "independent",
    "majority",
    "plug",
    "plugLinear",
    "effects",
    "folded",
)
ARMS = (
    "internal",
    *CONTROLS,
    "reverse",
    "wrong",
    "shuffle",
    "edited",
    "withdrawn",
    "restored",
    "nuisance",
    "oracleNoise",
    "skip",
)


def panel_with_change(targets, history):
    _keys(targets, ("latent", "stale"))
    _bits(targets["stale"], 128)
    panel = _panel(targets["latent"], history)
    groups = panel[3]
    change = groups["byChange"] = {"changed": [], "stable": []}
    conflict = groups["byChangeConflict"] = {k: [] for k in ("stale", "noise", "agree")}
    position = groups["byEffective"] = {"first": [], "second": []}
    for i, (target, row, stale) in enumerate(
        zip(targets["latent"], history, targets["stale"], strict=True)
    ):
        # This retrospective partition is never visible to the reader.
        idx = range(48 * i, 48 * (i + 1))
        change["changed" if stale else "stable"].extend(idx)
        match = target[3] == _majorities(row)[3]
        conflict["agree" if match else ("stale" if stale else "noise")].extend(idx)
        for j in idx:
            active = (i // 16 % 2) ^ ((j % 6 // 2) % 2)
            position["second" if active else "first"].append(j)
    return panel


def _validate(actions, predictions, stats, n):
    _keys(actions, ARMS)
    _keys(predictions, ARMS)
    if type(stats) is not dict or type(stats.get("mechanism")) is not bool:
        raise ValueError("Missing private mechanism check")
    _keys(stats.get("brier"), ARMS)
    for arm in ARMS:
        s = actions[arm]
        if type(s) is not str or len(s) != n or set(s) - set("01234"):
            raise ValueError("Expected complete action stream")
        record = predictions[arm]
        _keys(record, _FIELDS)
        for stream in record.values():
            if type(stream) is not str or len(stream) != n or set(stream) - set("01"):
                raise ValueError("Expected complete binary stream")
        b = stats["brier"][arm]
        if type(b) is not float or not isfinite(b) or not 0 <= b <= 1:
            raise ValueError("Expected a finite Brier score in [0,1]")


def _seed(panel, actions, predictions, stats):
    _validate(actions, predictions, stats, len(panel[0]))
    reference = _hits(predictions["internal"]["bits"], panel[0])
    brier = stats["brier"]
    scores = {
        arm: _score(panel, reference, predictions[arm], actions[arm], brier[arm])
        for arm in ARMS
    }

    criteria = {
        "privateMechanism": stats["mechanism"],
        "wiringRoleStable": scores["internal"]["pairs"]["wiring"]["roleChanges"] == 0,
        "foldedDecisions": actions["folded"] == actions["internal"]
        and all(
            predictions["folded"][field] == predictions["internal"][field]
            for field in ("bits", "defer")
        ),
    }
    for arm in ("restored", "nuisance"):
        criteria[arm] = (
            predictions[arm] == predictions["internal"]
            and actions[arm] == actions["internal"]
            and brier[arm] == brier["internal"]
        )

    def roles(arm, form):
        return scores[arm]["byForm"][form]["roleCorrect"]

    early = all(
        roles("internal", "correction") > roles(other, "correction")
        for other in ("direct", "wrong")
    ) and roles("internal", "explicit") >= roles("direct", "explicit")
    improvement = {
        k: scores["internal"]["byChange"][k]["correct"]
        - scores["fixed"]["byChange"][k]["correct"]
        for k in ("changed", "stable")
    }
    accuracy = {}
    for arm in CONTROLS:
        gaps = {
            key: scores[arm][key]
            for key in ("internalGap", "minWorldOutGap", "minToolOutGap")
        }
        accuracy[arm] = {**gaps, "strict": min(gaps.values()) > 0}
    return {
        "scores": scores,
        "softMinusFixed": improvement,
        "criteria": criteria,
        "mechanism": all(criteria.values()),
        "strictAccuracy": all(row["strict"] for row in accuracy.values()),
        "earlyCueAdvantage": early,
        "accuracyByControl": accuracy,
    }


def grade(targets, history, choices, predictions, stats):
    """Return only aggregate numeric, boolean and null leaves for both seeds."""
    panel = panel_with_change(targets, history)
    for obj in (choices, predictions, stats):
        _keys(obj, SEEDS)
    seeds = {s: _seed(panel, choices[s], predictions[s], stats[s]) for s in SEEDS}
    return {
        "worlds": len(targets["latent"]),
        "rows": len(panel[0]),
        "seeds": seeds,
        **{
            field: all(seed[field] for seed in seeds.values())
            for field in ("mechanism", "strictAccuracy", "earlyCueAdvantage")
        },
    }
