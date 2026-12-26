"""REED private intervention audit. Only the predeclared flags are public."""

ARMS = ("embed", "layer0", "layer2", "layer4", "layer5", "lexical")
FIELDS = ("position", "front", "back", "merged", "chosen")
READS = ("merged", "chosen", "oracle")


def _bits(row, length):
    if len(row) != length or any(type(x) is not int or x not in (0, 1) for x in row):
        raise ValueError("Expected a binary row")


def _shared(row):
    _bits(row, 3)
    base, a, b = row
    if a == b:
        raise ValueError("Intervention does not isolate one cause")
    return base ^ a


def _validate(targets):
    roles = targets["roles"]
    if not roles or len(roles) % 16:
        raise ValueError("Incomplete tool")
    for i, (row, pair) in enumerate(zip(roles, targets["calls"], strict=True)):
        _bits(row, 4)
        if tuple(row) != tuple((i >> bit) & 1 for bit in (3, 2, 1, 0)):
            raise ValueError("Unexpected row order")
        if len(pair) != 2 or (_shared(pair[0]) ^ _shared(pair[1])) != row[0]:
            raise ValueError("Change announcement contradicts the interventions")
    return roles


def _score(roles, streams):
    n = len(roles)
    if set(streams) != set(FIELDS) or any(
        type(s) is not str or len(s) != n or set(s) - {"0", "1"}
        for s in streams.values()
    ):
        raise ValueError("Invalid prediction streams")
    values = {key: tuple(map(int, s)) for key, s in streams.items()}
    clauses = values["front"], values["back"]
    if any(
        values["chosen"][i] != clauses[p][i] for i, p in enumerate(values["position"])
    ):
        raise ValueError("Chosen prediction inconsistent with predicted position")
    # Only this scorer can select a clause using its true position.
    values["oracle"] = tuple(clauses[row[2]][i] for i, row in enumerate(roles))
    groups = ("byLanguage", "byTool", "byLanguageConflict")
    result = {k: {} for k in groups}
    for i, (notice, nuisance, position, lang) in enumerate(roles):
        # Front and back measure the respective clause contents.
        front, back = (nuisance, notice) if position else (notice, nuisance)
        counts = {
            "rows": 1,
            "position": int(values["position"][i] == position),
            "front": int(values["front"][i] == front),
            "back": int(values["back"][i] == back),
            **{k: int(values[k][i] == notice) for k in READS},
        }
        for better, baseline, label in (
            ("chosen", "merged", "chosenVsMerged"),
            ("oracle", "chosen", "oracleVsChosen"),
        ):
            counts[label + "Fixed"] = counts[better] * (1 - counts[baseline])
            counts[label + "Lost"] = counts[baseline] * (1 - counts[better])
        keys = (str(lang), str(i // 16), f"{lang}/{notice ^ nuisance}")
        pools = [result] + [
            result[g].setdefault(k, {}) for g, k in zip(groups, keys, strict=True)
        ]
        for pool in pools:
            for key, val in counts.items():
                pool[key] = pool.get(key, 0) + val
    # Each mask changes one factor within a tool. Count the lower end once.
    result["pairs"] = {
        name: {
            key: sum(
                (values[key][i] ^ values[key][i ^ mask]) == expected
                for i in range(n)
                if not (i & mask)
            )
            for key in READS
        }
        for name, mask, expected in (
            ("nuisanceInvariant", 4, 0),
            ("orderInvariant", 2, 0),
            ("noticeFlips", 8, 1),
        )
    }
    result["leaveOneToolMinGap"] = min(
        result["chosen"] - result["merged"] - cell["chosen"] + cell["merged"]
        for cell in result["byTool"].values()
    )
    return result


def grade(targets, predictions):
    """Return private aggregate counts, never row-level targets or decisions."""
    if len(targets["roles"]) != 64 or set(predictions) != set(ARMS):
        raise ValueError("Expected four tools and all six read paths")
    roles = _validate(targets)
    return {
        "rows": len(roles),
        "scores": {arm: _score(roles, predictions[arm]) for arm in ARMS},
    }


def _ninety(cell, metric):
    return cell["rows"] > 0 and 10 * cell[metric] >= 9 * cell["rows"]


def flags(summary):
    """Release Boolean diagnostics only. Each language must pass separately."""
    result = {}
    for name in ARMS:
        score = summary["scores"][name]
        result[name] = {
            "position90": _ninety(score, "position"),
            **{
                k + "Both90": all(
                    _ninety(score["byLanguage"][lang], k) for lang in ("0", "1")
                )
                for k in READS
            },
            "chosenBeatsMerged": score["chosen"] > score["merged"],
            "oracleBeatsChosen": score["oracle"] > score["chosen"],
            **{
                k: 2 * score["pairs"][k]["chosen"] == score["rows"]
                for k in ("nuisanceInvariant", "orderInvariant", "noticeFlips")
            },
            "strictLeaveOneTool": score["leaveOneToolMinGap"] > 0,
            "chosenConflictBoth90": all(
                _ninety(score["byLanguageConflict"][key], "chosen")
                for key in ("0/1", "1/1")
            ),
        }
    return result
