"""EIDER shares LUFF's sequential SHA-256 and storage protocol only."""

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

REGISTER = "51b375a8bb96ed3b0c353c258acefab430bdc34a"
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
ROUTES = (
    "end",
    "single",
    "lex",
    "linear",
    "emb",
    "position",
    "zero",
    "singleL2",
    "two",
    "four",
    "output",
    "native",
)
DEPTH = (0, 0, 0, 0, 0, 0, 1, 3, 3, 5, 3, 3)
COMMANDS = (0, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2)
TRACK = ("internal", "direct")
READ_FLAGS = {
    "boundPositive",
    "trainFewerRows",
    "directFewerRows",
    *(f"train_{arm}_{k}" for arm in TRACK for k in ROUTES),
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
    "fewerCommands",
    "moreCommands",
    "sameCommands",
    "someZero",
    "someSingle",
    *(
        k + "_" + a
        for a in ("internal", "full")
        for k in (
            "fixedActionMove",
            "writeDependentMove",
            "writeOnlyMove",
            "swapAndMove",
        )
    ),
    "rowsFewer",
    "rowsEqual",
    "rowsMore",
    *(f"used_{arm}_{k}" for arm in TRACK for k in ROUTES),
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


def observed_work(pred, probes, raw):
    """Count logical unpadded token rows of the selected paths only.

    Each of the four phrasings has its own decision on the same device
    signals. An observation is consumed only if the action requests it.
    The diagnostic capture also runs unselected paths, so these counts
    are not measured elapsed time, memory or observed accelerator work.
    """
    signals = probes["signal"] * 4
    lengths = raw["lengths"]
    if len(lengths) != len(signals):
        raise ValueError("Expected a length for each sentence")
    report = {}
    for arm in TRACK:
        picked = raw["chosen_" + arm]
        if len(picked) != len(signals):
            raise ValueError("Missing chosen routes")
        counts = dict.fromkeys(ROUTES, 0)
        layers = [0] * max(DEPTH)
        for i, pair in enumerate(signals):
            length = int(lengths[i])
            if length <= 0:
                raise ValueError("Nonpositive sequence length")
            for m, s in enumerate(pair):
                z = s[0]
                act = pred[arm]["action"][i][m][z]
                reply = s[act] if act else 0
                choice = int(picked[i][m][z][reply])
                if not 0 <= choice < len(ROUTES):
                    raise ValueError("Unknown route")
                counts[ROUTES[choice]] += 1
                for j in range(DEPTH[choice]):
                    layers[j] += length
        report[arm] = {
            "counts": counts,
            "byLayer": layers,
            "rows": sum(layers),
            "fields": sum(
                n * c for n, c in zip(counts.values(), COMMANDS, strict=True)
            ),
        }
    return report


def revision(pred, probes, raw, tools, work=None):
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
    delta = work["internal"]["rows"] - work["direct"]["rows"]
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
    paired = {}
    for arm, ablation in (("internal", "removed"), ("full", "fullRemoved")):

        def changed(label):
            prefix = "editNew_" if label == "internal" else "revised_" + label + "_"
            return selected(
                {k: raw[prefix + k] for k in ("bits", "action", "route")}, signals
            )

        first = selected(pred[arm], signals)
        second = changed(arm)
        off = selected(pred[ablation], signals)
        off2 = changed(ablation)
        moves_fixed = dependent = only = swap = False
        for i, t in enumerate(tools):
            if t != 0:
                continue
            a, b, c, d = (items[i][0] for items in (first, second, off, off2))
            if a[2] != b[2] or a[0] == b[0]:
                continue
            if c[2] != a[2] or d[2] != b[2]:
                raise ValueError("unmatched edit inspections")
            moves_fixed = True
            wrote = any(row[1] in (1, 2) and mask[i][row[1] - 1] for row in (a, b))
            dependent |= wrote and (a[0] != c[0] or b[0] != d[0])
            only |= wrote and c[0] == d[0]
            swap |= wrote and {a[1], b[1]} == {1, 2}
        for k, v in zip(
            ("fixedActionMove", "writeDependentMove", "writeOnlyMove", "swapAndMove"),
            (moves_fixed, dependent, only, swap),
            strict=True,
        ):
            paired[k + "_" + arm] = bool(v)
    commands = work["internal"]["fields"] - work["direct"]["fields"]
    counts = work["internal"]["counts"]
    return {
        **paired,
        "fewerCommands": commands < 0,
        "sameCommands": commands == 0,
        "moreCommands": commands > 0,
        "someZero": counts["end"] > 0,
        "someSingle": counts["single"] + counts["singleL2"] > 0,
        "observedNonzero": any(
            row[1] in (1, 2) and mask[i][row[1] - 1]
            for i, pair in enumerate(before)
            for row in pair
        ),
        "rowsFewer": delta < 0,
        "rowsEqual": delta == 0,
        "rowsMore": delta > 0,
        **{
            f"used_{arm}_{k}": work[arm]["counts"][k] > 0
            for arm in TRACK
            for k in ROUTES
        },
        "observedWriteSwapped": any({u, v} == {1, 2} for u, v in directions),
        "observedWriteGate": any((u in (1, 2)) != (v in (1, 2)) for u, v in directions),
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


def measure(targets, probes, pred, raw, tools):
    from rtm_repair_memodaydory_eider_grade import grade

    result = grade(targets, probes, pred)
    result["work"] = observed_work(pred, probes, raw)
    result["readerBytes"] = {
        k: int(v.nbytes)
        for k, v in raw.items()
        if k.startswith(("basis_", "w_", "scale_", "vocab_"))
    }
    result["edits"] = checked(
        revision(pred, probes, raw, tools, result["work"]), OBSERVED_FLAGS
    )
    return result


def device(stage, src, dest):
    from rtm_repair_memodaydory_eider_device import build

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
    from rtm_repair_memodaydory_eider_fit import fit as learn
    from rtm_repair_memodaydory_eider_grade import _validate_predictions

    pred, arrays, proof = learn(cache, train, histories)
    _validate_predictions(pred)
    return pred, arrays, checked(proof, READ_FLAGS)


def run(stage, root, dest):
    stages = list(PHASES)
    if stage == "public":
        check_public(root, stages)
        print("EIDER format verified")
        return
    if dest.name != "eider-" + REGISTER[:9] or root.name != "rtm-dory2-" + dest.name:
        raise ValueError("Wrong registration")
    if stage == "verdict":
        from rtm_repair_memodaydory_eider_grade import FLAG_COUNT, flags

        check_public(root, stages, dest)
        proof = read(dest, "proof.json")
        if proof != {"sameGrade": True, "sameRead": True}:
            raise ValueError("Replay failed")
        summary = read(dest, "summary.json")
        gates = flags(summary)
        gates.update(checked(summary["edits"], OBSERVED_FLAGS))
        gates.update(checked(read(dest, "reads.json"), READ_FLAGS))
        gates.update(checked(read(dest, "states.json"), STATE_FLAGS))
        if len(gates) != FLAG_COUNT + len(OBSERVED_FLAGS) + len(READ_FLAGS) + len(
            STATE_FLAGS
        ) or any(type(v) is not bool for v in gates.values()):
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
        raise ValueError("EIDER is CPU-only")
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
        from rtm_repair_memodaydory_eider_capture import capture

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
