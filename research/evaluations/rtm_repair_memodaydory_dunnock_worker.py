"""DUNNOCK shares LUFF's sequential SHA-256 and storage protocol only."""

import os
import sys
from pathlib import Path

from rtm_repair_memodaydory_luff_worker import (
    DEVICE,
    PHASES,
    check_public,
    checked,
    equal,
    load,
    put,
    read,
    save,
)

REGISTER = "812f594991473470aeda722958214b79c9f06ed4"
PHASES = {
    k: [inputs + (["history.json"] if k in {"fit", "score"} else []), outputs]
    for k, (inputs, outputs) in PHASES.items()
}
STATE_FLAGS = {
    "sameTokenBags",
    "otherStates",
    "changedStates",
    "restoredStates",
    "reappliedStates",
    "liveBaseline",
    "commonIntact",
    "actualWrite",
    "liveWriteChanged",
    "liveStateChanged",
    "liveRestored",
    "liveReapplied",
}
TRACK = (
    "internal",
    "full",
    "hidden",
    "finish",
    "uncut",
    "midpoint",
    "robust",
    "fold",
    "intFold",
    "integrated",
    "tri",
    "adaptive0",
    "adaptive2",
    "adaptive4",
    "output",
    "adaptiveProduct",
    "frozen",
    "context",
    "endSwap",
    "hybrid",
)
COST_FIELDS = (
    "lexical",
    "heads",
    "rows",
    "commands",
    "cached",
    "before",
    "choiceOnly",
    "oneRead",
    "zeroRead",
    "perRequest",
)
EDIT_CLASSES = ("held", "switched")
EDIT_KINDS = ("fixed", "dependent", "only")
CANDIDATES = ("internal", "full")


def observed_work(pred, probes, raw):
    signals = probes["signal"] * 4
    report = {}
    for arm in TRACK:
        hist = [0] * 5
        lexical = heads = rows = 0
        order = []
        before = choice_only = one_read = zero_read = solo = 0
        pooled = {}
        for i, pair in enumerate(signals):
            for m, s in enumerate(pair):
                z = s[0]
                act = pred[arm]["action"][i][m][z]
                b = s[act] if act else 0
                read, depth, other, reason, index, initial, end_layers = map(
                    int, raw["chosen_" + arm][i][m][z][b]
                )
                if not (
                    0 <= initial <= read <= 2
                    and end_layers in (0, 5)
                    and 0 <= depth <= 7
                    and 0 <= other <= 2
                    and 0 <= reason < 5
                    and -1 <= index <= 1
                ):
                    raise ValueError("bad work accounting")
                hist[reason] += 1
                lexical += read
                heads += other
                rows += depth * int(raw["lengths"][i])
                order.append(index)
                before += initial
                choice_only += int(initial == 1 and read == 2)
                one_read += int(initial == read == 1)
                zero_read += int(initial == read == 0)
                if end_layers:
                    extra = end_layers * int(raw["isolatedLengths"][i])
                    idx = int(raw["isolatedIndex"][i])
                    if pooled.setdefault(idx, extra) != extra:
                        raise ValueError("bad ending cache")
                    solo += extra
        report[arm] = {
            "lexical": lexical,
            "rows": rows + solo,
            "perRequest": rows,
            "cached": rows + sum(pooled.values()),
            "before": before,
            "choiceOnly": choice_only,
            "oneRead": one_read,
            "zeroRead": zero_read,
            "heads": heads,
            "commands": lexical + heads,
            "counts": hist,
            "order": order,
        }
    return report


def work_flags(work):
    out = {}
    for candidate in CANDIDATES:
        own = work[candidate]
        for other in TRACK:
            if candidate == other:
                continue
            for metric in COST_FIELDS:
                label = candidate + "_" + metric + "_" + other
                out[label + "_less"] = own[metric] < work[other][metric]
                out[label + "_equal"] = own[metric] == work[other][metric]
        for j, name in enumerate(("zero", "one", "complete", "replace")):
            out[candidate + "_" + name] = own["counts"][j] > 0
    for arm in ("finish", "internal"):
        for field in ("choiceOnly", "oneRead", "zeroRead"):
            out[arm + "_any_" + field] = work[arm][field] > 0
        out[arm + "_endReuse"] = work[arm]["cached"] < work[arm]["rows"]
    return out


def edit_flags(stats, arm):
    out = {}
    for kind in EDIT_KINDS:
        effect = []
        for group in EDIT_CLASSES:
            row = stats[group]
            a, b = row[kind]
            out[f"{arm}_{group}_{kind}_correct"] = a > 0
            out[f"{arm}_{group}_{kind}_lost"] = b > 0
            effect.append((a - b, row["n"]))
        (a, n), (b, m) = effect
        if n <= 0 or m <= 0:
            raise ValueError("need both edit conditions")
        out[arm + "_" + kind + "_positive"] = a * m + b * n > 0
        out[arm + "_" + kind + "_equal"] = a * m + b * n == 0
    return out


def blank():
    return {g: {"n": 1, **{k: [0, 0] for k in EDIT_KINDS}} for g in EDIT_CLASSES}


READ_FLAGS = {
    "calibrated",
    "exactEarly",
    "otherRead",
    "scoresMove",
    "decisionsMove",
    "actionMove",
    "routeMove",
    "restoredRead",
    "reappliedRead",
    "foldAgreement",
    "foldIntegrated",
    "foldFeatures",
    "uncutAgreement",
}
OBSERVED_FLAGS = {
    "observedNonzero",
    *(
        x + "_" + arm
        for arm in ("internal", "full")
        for x in (
            "fixedActionMove",
            "writeDependentMove",
            "writeOnlyMove",
            "swapAndMove",
            "fixedCorrect",
            "fixedLost",
            "dependentCorrect",
            "dependentLost",
            "onlyCorrect",
            "onlyLost",
        )
    ),
    *work_flags(
        {
            name: dict.fromkeys(COST_FIELDS, 0) | {"counts": [0] * 5, "order": []}
            for name in TRACK
        }
    ),
    *(k for arm in CANDIDATES for k in edit_flags(blank(), arm)),
    "observedWriteSwapped",
    "observedWriteGate",
    "observedChanged",
    "observedUndo",
    "observedAgain",
    "observedRouteChanged",
    "observedActionChanged",
}


def selected(p, signals):
    out = []
    for i, pair in enumerate(signals):
        row = []
        for m, s in enumerate(pair):
            z = s[0]
            act = p["action"][i][m][z]
            value = s[act] if act else 0
            row.append(
                [
                    int(p["bits"][i][m][z][value]),
                    int(p["route"][i][m][z][value]),
                    int(act),
                ]
            )
        out.append(row)
    return out


def revision(pred, probes, raw, tools, targets, work=None):
    # Evaluate a new choice on the same device's potential reports, not by
    # handing it the report purchased by the original choice.
    signals = probes["signal"] * 4
    if len(signals) != len(tools) or tools[: len(signals) // 4] * 4 != tools:
        raise ValueError("Unmatched phrasing blocks")
    mask = raw["nonzero"]
    if hasattr(mask, "tolist"):
        mask = mask.tolist()
    if len(mask) != len(signals) or any(
        len(row) != 2 or any(type(bit) is not bool for bit in row) for row in mask
    ):
        raise ValueError("Expected two Boolean source flags per sentence")
    if work is None:
        work = observed_work(pred, probes, raw)
    before = selected(pred["internal"], signals)
    new, undo, again = [
        selected(
            {k: raw[name + "_" + k] for k in ("bits", "action", "route")},
            signals,
        )
        for name in ("editNew", "editUndo", "editAgain")
    ]

    def moves(key):
        return any(
            before[i][m][key] != new[i][m][key]
            for i in range(len(tools))
            for m in (0, 1)
        )

    directions = [
        (before[i][m][1], new[i][m][1]) for i in range(len(tools)) for m in (0, 1)
    ]
    paired = {}
    for arm in ("internal", "full"):

        def changed(label):
            prefix = "editNew_" if label == "internal" else "revised_" + label + "_"
            return selected(
                {k: raw[prefix + k] for k in ("bits", "action", "route")}, signals
            )

        first = selected(pred[arm], signals)
        second = changed(arm)
        control = "offNext" if arm == "internal" else "removed"
        off = selected(pred[control], signals)
        off2 = changed(control)
        stats = blank()
        for row in stats.values():
            row["n"] = 0
        detail = {
            k: False
            for k in (
                "fixedActionMove",
                "writeDependentMove",
                "writeOnlyMove",
                "swapAndMove",
                "fixedCorrect",
                "fixedLost",
                "dependentCorrect",
                "dependentLost",
                "onlyCorrect",
                "onlyLost",
            )
        }
        for cell in range(len(tools) * 2):
            i, m = divmod(cell, 2)
            group = EDIT_CLASSES[targets["switch"][i % len(targets["switch"])][m]]
            stats[group]["n"] += 1
            a, b, c, d = (items[i][m] for items in (first, second, off, off2))
            if a[2] != b[2] or a[0] == b[0]:
                continue
            if c[2] != a[2] or d[2] != b[2]:
                raise ValueError("unexpected inspection")
            truth = targets["actual"][i % len(targets["actual"])][m]
            sign = "Correct" if b[0] == truth else "Lost"
            stats[group]["fixed"][int(sign == "Lost")] += 1
            detail["fixedActionMove"] = detail["fixed" + sign] = True
            wrote = any(row[1] in (1, 2) and mask[i][row[1] - 1] for row in (a, b))
            if wrote and (a[0] != c[0] or b[0] != d[0]):
                stats[group]["dependent"][int(sign == "Lost")] += 1
                detail["writeDependentMove"] = detail["dependent" + sign] = True
                if c[0] == d[0]:
                    stats[group]["only"][int(sign == "Lost")] += 1
                    detail["writeOnlyMove"] = detail["only" + sign] = True
            if wrote and {a[1], b[1]} == {1, 2}:
                detail["swapAndMove"] = True
        paired.update(edit_flags(stats, arm))
        paired.update({k + "_" + arm: v for k, v in detail.items()})
    return {
        **paired,
        **work_flags(work),
        "observedNonzero": any(
            row[1] in (1, 2) and mask[i][row[1] - 1]
            for i, pair in enumerate(before)
            for row in pair
        ),
        "observedWriteSwapped": any({u, v} == {1, 2} for u, v in directions),
        "observedWriteGate": any((u in (1, 2)) != (v in (1, 2)) for u, v in directions),
        "observedChanged": moves(0),
        "observedRouteChanged": moves(1),
        "observedActionChanged": moves(2),
        "observedUndo": before == undo,
        "observedAgain": new == again,
    }


def measure_one(targets, probes, pred, raw, tools):
    from rtm_repair_memodaydory_dunnock_cross import FLAGS, cross
    from rtm_repair_memodaydory_dunnock_grade import grade

    result = grade(targets, probes, pred)
    result["cross"] = checked(cross(pred, probes, targets), FLAGS)
    result["work"] = observed_work(pred, probes, raw)
    result["readerBytes"] = {
        k: int(v.nbytes)
        for k, v in raw.items()
        if k.startswith(("basis_", "w_", "scale_", "vocab_", "anchors_", "calibration"))
    }
    result["edits"] = checked(
        revision(pred, probes, raw, tools, targets, result["work"]), OBSERVED_FLAGS
    )
    return result


def measure(targets, probes, pred, raw, tools):
    return {
        k: measure_one(targets, {"signal": probes[k]}, pred, raw, tools)
        for k in ("signal", "shared")
    }


def secondary(summary):
    from rtm_repair_memodaydory_dunnock_grade import flags

    allow = (
        "fixedReader",
        "bestDirect_all_",
        "afterBetter_",
        "afterEqual_",
        "fullAfterBetter_",
        "fullAfterEqual_",
        "usedSource",
        "fullUsedSource",
    )
    return {
        "shared_" + k: v
        for k, v in flags(summary).items()
        if k.startswith(allow) or k in ("mainPass", "fullPass")
    }


def device(stage, src, dest):
    from rtm_repair_memodaydory_dunnock_device import build

    seed = (src / "seed.bin").read_bytes()
    if stage == "prompts":
        train = build(seed, True, "visible")
        val = build(seed, False, "visible")
        if train[2] is not None or val[2] is not None:
            raise ValueError("Unexpected targets")
        put(dest, "prompts.json", train[0] + val[0])
        put(dest, "history.json", [train[1], val[1]])
        return
    training = stage == "train"
    which = 0 if training else 1
    prompts, history, targets = build(seed, training, stage)
    if (
        prompts != read(src, "prompts.json")[256 * which : 256 + 1024 * which]
        or history != read(src, "history.json")[which]
    ):
        raise ValueError("Rendering changed between stages")
    if training:
        put(dest, "training.json", targets)
    else:
        put(dest, stage + ".json", targets)


def fit(cache, train, histories):
    from rtm_repair_memodaydory_dunnock_fit import fit as learn
    from rtm_repair_memodaydory_dunnock_grade import _validate_predictions

    pred, arrays, proof = learn(cache, train, histories)
    _validate_predictions(pred)
    return pred, arrays, checked(proof, READ_FLAGS)


def run(stage, root, dest):
    stages = list(PHASES)
    if stage == "public":
        check_public(root, stages)
        print("DUNNOCK format verified")
        return
    if dest.name != "dunnock-" + REGISTER[:9] or root.name != "rtm-dory2-" + dest.name:
        raise ValueError("Wrong registration")
    if stage == "verdict":
        from rtm_repair_memodaydory_dunnock_grade import FLAG_COUNT, flags

        check_public(root, stages, dest)
        proof = read(dest, "proof.json")
        if proof != {"sameGrade": True, "sameRead": True}:
            raise ValueError("Replay failed")
        results = read(dest, "summary.json")
        summary = results["signal"]
        gates = flags(summary)
        gates.update(checked(summary["edits"], OBSERVED_FLAGS))
        gates.update(checked(read(dest, "reads.json"), READ_FLAGS))
        gates.update(checked(read(dest, "states.json"), STATE_FLAGS))
        if len(gates) != FLAG_COUNT + len(OBSERVED_FLAGS) + len(READ_FLAGS) + len(
            STATE_FLAGS
        ) or any(type(v) is not bool for v in gates.values()):
            raise ValueError("Expected flags")
        from rtm_repair_memodaydory_dunnock_cross import FLAGS

        gates.update(checked(summary["cross"], FLAGS))
        gates.update(
            {
                "shared_" + key: val
                for key, val in checked(results["shared"]["cross"], FLAGS).items()
            }
        )
        gates.update(secondary(results["shared"]))
        for k, v in sorted(gates.items()):
            print(k, "PASS" if v else "FAIL")
        print("archive replay verified")
        return
    idx = stages.index(stage)
    check_public(root, stages[:idx], dest)
    if any((dest / file).exists() for k in stages[idx:] for file in PHASES[k][1]):
        raise ValueError("Refuse to overwrite a result or read a later stage")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("DUNNOCK is CPU-only")
    # Use explicit allowlists. All eligible source records stay local.
    src = dest / ("inputs-" + stage)
    src.mkdir(mode=0o700)
    for name in PHASES[stage][0]:
        os.link(dest / name, src / name)
    if stage == "seed":
        with (dest / "seed.bin").open("xb") as out:
            out.write(os.urandom(32))
    elif stage in DEVICE:
        device(stage, src, dest)
    elif stage == "capture":
        from rtm_repair_memodaydory_dunnock_capture import capture

        cache, proof = capture(
            dest.parent / "checkpoint",
            read(src, "prompts.json"),
            read(src, "history.json"),
            read(src, "training.json"),
        )
        save(dest, "capture.npz", cache)
        put(dest, "states.json", checked(proof, STATE_FLAGS))
    elif stage == "fit":
        pred, raw, proof = fit(
            load(src, "capture.npz"),
            read(src, "training.json"),
            read(src, "history.json"),
        )
        save(dest, "policy.npz", raw)
        put(dest, "predictions.json", pred)
        put(dest, "reads.json", proof)
    elif stage == "score":
        tools = read(src, "history.json")[1]["tools"]
        put(
            dest,
            "summary.json",
            measure(
                read(src, "targets.json"),
                read(src, "probes.json"),
                read(src, "predictions.json"),
                load(src, "policy.npz"),
                tools,
            ),
        )
        predicted, raw, repeated = fit(
            load(src, "capture.npz"),
            read(src, "training.json"),
            read(src, "history.json"),
        )
        proof = {
            "sameRead": repeated == read(src, "reads.json")
            and predicted == read(src, "predictions.json")
            and equal(raw, load(src, "policy.npz")),
            "sameGrade": measure(
                read(src, "targets.json"),
                read(src, "probes.json"),
                predicted,
                raw,
                tools,
            )
            == read(dest, "summary.json"),
        }
        if not all(proof.values()):
            raise ArithmeticError("Restore failed")
        put(dest, "proof.json", proof)
    else:
        raise ValueError("Unexpected phase")
    print("completed", stage, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path.cwd())
