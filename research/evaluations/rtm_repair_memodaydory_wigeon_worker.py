"""WIGEON shares LUFF's sequential SHA-256 and storage protocol only."""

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

REGISTER = "1765f2043cc1a3ea62c13e7b3286f7418d8f56c9"
PHASES = {
    k: [inputs + (["history.json"] if k in {"fit", "score"} else []), outputs]
    for k, (inputs, outputs) in PHASES.items()
}
STATE_FLAGS = {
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
READ_FLAGS = {
    "cmdBetterLinear",
    "endBetterLinear",
    "allowWeakPositive",
    "allowWeakNegative",
    "allowStrongPositive",
    "allowStrongNegative",
    "allowDeep",
    "allowDeepWithoutCheck",
    "allowDeepAfterSource",
    "allowDeepAfterCommand",
    "otherRead",
    "scoresMove",
    "decisionsMove",
    "actionMove",
    "routeMove",
    "restoredRead",
    "reappliedRead",
    "foldAgreement",
}
OBSERVED_FLAGS = {
    "observedNonzero",
    "observedWriteSwapped",
    "observedWriteGate",
    "observedChanged",
    "observedUnrelated",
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


def revision(pred, probes, raw, tools):
    # Evaluate a new choice on the same device's potential reports, not by
    # handing it the report purchased by the original choice.
    signals = probes["signal"] * 2
    if (
        len(signals) != len(tools)
        or tools[: len(signals) // 2] != tools[len(signals) // 2 :]
    ):
        raise ValueError("Unmatched phrasing blocks")
    mask = raw["nonzero"]
    if hasattr(mask, "tolist"):
        mask = mask.tolist()
    if len(mask) != len(signals) or any(type(v) is not bool for v in mask):
        raise ValueError("Expected one Boolean write mask per sentence")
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
            before[i][0][key] != new[i][0][key] for i, t in enumerate(tools) if t == 0
        )

    directions = [
        (before[i][0][1], new[i][0][1]) for i, t in enumerate(tools) if t == 0
    ]
    return {
        "observedNonzero": any(
            mask[i] and row[1] in (1, 2)
            for i, pair in enumerate(before)
            for row in pair
        ),
        "observedWriteSwapped": any({u, v} == {1, 2} for u, v in directions),
        "observedWriteGate": any((u == 0) != (v == 0) for u, v in directions),
        "observedChanged": moves(0),
        "observedRouteChanged": moves(1),
        "observedActionChanged": moves(2),
        "observedUnrelated": all(
            before[i][m] == new[i][m]
            for i, t in enumerate(tools)
            for m in (0, 1)
            if t != 0 or m == 1
        ),
        "observedUndo": before == undo,
        "observedAgain": new == again,
    }


COMPARISONS = (
    ("fullVsEmb", "full", "emb", "after"),
    ("fullVsEmb", "full", "emb", "familiar"),
    ("fullVsEmb", "full", "emb", "unseen"),
    ("internalVsOutput", "internal", "output", "after"),
    ("internalVsRemoved", "internal", "removed", "after"),
)
EXTRA_COUNT = 3 * len(COMPARISONS)


def extra_flags(summary):
    """Report the predeclared directions without releasing counts."""
    arms = summary["arms"]
    out = {}
    for stem, left, right, metric in COMPARISONS:
        delta = arms[left][metric] - arms[right][metric]
        label = "all" if metric == "after" else metric
        out[stem + "Better_" + label] = delta > 0
        out[stem + "Equal_" + label] = delta == 0
        out[stem + "Worse_" + label] = delta < 0
    return out


def measure(targets, probes, pred, raw, tools):
    from rtm_repair_memodaydory_goldeneye_grade import grade

    result = grade(targets, probes, pred)
    result["edits"] = checked(revision(pred, probes, raw, tools), OBSERVED_FLAGS)
    return result


def device(stage, src, dest):
    from rtm_repair_memodaydory_wigeon_device import build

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
        prompts != read(src, "prompts.json")[256 * which : 256 + 512 * which]
        or history != read(src, "history.json")[which]
    ):
        raise ValueError("Rendering changed between stages")
    if training:
        put(dest, "training.json", targets)
    else:
        put(dest, stage + ".json", targets)


def fit(cache, train, histories):
    from rtm_repair_memodaydory_goldeneye_grade import _validate_predictions
    from rtm_repair_memodaydory_wigeon_fit import fit as learn

    pred, arrays, proof = learn(cache, train, histories)
    _validate_predictions(pred)
    return pred, arrays, checked(proof, READ_FLAGS)


def run(stage, root, dest):
    stages = list(PHASES)
    if stage == "public":
        check_public(root, stages)
        print("WIGEON format verified")
        return
    if dest.name != "wigeon-" + REGISTER[:9] or root.name != "rtm-dory2-" + dest.name:
        raise ValueError("Wrong registration")
    if stage == "verdict":
        from rtm_repair_memodaydory_goldeneye_grade import FLAG_COUNT, flags

        check_public(root, stages, dest)
        proof = read(dest, "proof.json")
        if proof != {"sameGrade": True, "sameRead": True}:
            raise ValueError("Replay failed")
        summary = read(dest, "summary.json")
        gates = flags(summary)
        gates.update(extra_flags(summary))
        gates.update(checked(summary["edits"], OBSERVED_FLAGS))
        gates.update(checked(read(dest, "reads.json"), READ_FLAGS))
        gates.update(checked(read(dest, "states.json"), STATE_FLAGS))
        if len(gates) != FLAG_COUNT + EXTRA_COUNT + len(OBSERVED_FLAGS) + len(
            READ_FLAGS
        ) + len(STATE_FLAGS) or any(type(v) is not bool for v in gates.values()):
            raise ValueError("Expected flags")
        for k, v in sorted(gates.items()):
            print(k, "PASS" if v else "FAIL")
        print("archive replay verified")
        return
    idx = stages.index(stage)
    check_public(root, stages[:idx], dest)
    if any((dest / file).exists() for k in stages[idx:] for file in PHASES[k][1]):
        raise ValueError("Refuse to overwrite a result or read a later stage")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("WIGEON is CPU-only")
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
        from rtm_repair_memodaydory_wigeon_capture import capture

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
