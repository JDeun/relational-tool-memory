"""Write-once synthetic calls. Verify predecessor commits remotely between stages."""

import hashlib
import json
import sys
from pathlib import Path


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def emit(root, name, data):
    with (root / (name + ".json")).open("x") as f:
        json.dump(
            data,
            f,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        f.write("\n")


def verify(root, stage, file):
    sha = {
        name: h
        for h, name in (
            line.split()
            for line in (root / (stage + ".sha256")).read_text().splitlines()
        )
    }
    path = root / (file + ".json")
    if (
        sha.keys() != {stage + ".npz", stage + ".json", path.name}
        or hashlib.sha256(path.read_bytes()).hexdigest() != sha[path.name]
    ):
        raise ValueError("Unverified public record")


def visits(choices, count):
    from rtm_repair_memodaydory_quay_grade import CHOICE_ARMS

    if set(choices) != {"992501", "992502"}:
        raise ValueError("Missing seeds")
    result = [set() for _ in range(count)]
    for policies in choices.values():
        if set(policies) != set(CHOICE_ARMS):
            raise ValueError("Wrong arm set")
        for digits in policies.values():
            if (
                type(digits) is not str
                or len(digits) != 56 * count
                or set(digits) - set("01")
            ):
                raise ValueError("Invalid action string")
            for i, k in enumerate(digits):
                result[i // 56].add(k)
    return result


def collect(root, stage):
    from rtm_repair_memodaydory_quay_device import (
        episode,
        general,
        indices,
        probe,
        prompts,
        targets,
    )

    chain = ["history", "branches", "train", "probes", "targets"]
    if stage not in chain or any(
        (root / (k + ".json")).exists() != (chain.index(k) < chain.index(stage))
        for k in chain
    ):
        raise ValueError("Wrong phase or duplicate calls")
    if stage == "history":
        root.mkdir(exist_ok=False)
        splits = ("train", "validation")
        emit(
            root,
            "prompts",
            {
                "segments": prompts("train") + prompts("validation"),
                "general": general(),
            },
        )
        emit(root, stage, {s: [episode(*i) for i in indices(s)] for s in splits})
    elif stage == "branches":
        emit(root, stage, [[probe(*i, k) for k in range(2)] for i in indices("train")])
    elif stage == "train":
        emit(root, stage, [targets(*i) for i in indices("train")])
    elif stage == "probes":
        verify(root, "policy", "choices")
        todo = visits(read(root, "choices"), 128)
        emit(
            root,
            stage,
            [
                {k: probe(*idx, int(k)) for k in sorted(actions)}
                for idx, actions in zip(indices("validation"), todo, strict=True)
            ],
        )
    else:
        verify(root, "policy", "choices")
        verify(root, "forecast", "predictions")
        emit(root, stage, [targets(*i) for i in indices("validation")])


def grade_public(root):
    from rtm_repair_memodaydory_quay_grade import grade
    from rtm_repair_memodaydory_quay_law import audit

    verify(root, "policy", "choices")
    verify(root, "forecast", "predictions")
    choices, pred, targets, stats = [
        read(root, k) for k in ("choices", "predictions", "targets", "stats")
    ]
    observations = read(root, "probes")
    if any(
        set(row) != allowed
        for row, allowed in zip(observations, visits(choices, 128), strict=True)
    ):
        raise ValueError("Call budget violation")
    history = read(root, "history")
    report = grade(history["validation"], targets, choices, pred, stats)
    report["audit"] = audit(
        history,
        read(root, "branches"),
        read(root, "train"),
        observations,
        targets,
        choices,
        pred,
    )
    for seed, result in report["audit"].items():
        if any(
            abs(value - stats[seed]["brier"][arm]) > 1e-12
            for arm, value in result["brier"].items()
        ):
            raise ValueError("Analytic probability mismatch")
    for metrics in report["seeds"].values():
        checks = metrics["choices"]
        metrics["earlyCueAdvantage"] = all(
            checks["internal"]["byForm"][form] > checks[arm]["byForm"][form]
            for arm in ("late", "direct")
            for form in ("negation", "correction")
        )
    report["earlyCueAdvantage"] = all(
        m["earlyCueAdvantage"] for m in report["seeds"].values()
    )
    return report


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if sys.argv[2] == "grade":
        print(json.dumps(grade_public(path), sort_keys=True, allow_nan=False, indent=2))
    else:
        collect(path, sys.argv[2])
