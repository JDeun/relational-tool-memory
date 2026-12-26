"""Separate observed histories and target execution. Each stage is write-once."""

import json
import sys
from pathlib import Path

from rtm_repair_memodaydory_duet_device import X, episode, indices, target

REGISTER = "966d44f98f3c27d7d069ec698d4524897daaaaa9"
TOOLS = [
    "Acorn",
    "Balsa",
    "Cress",
    "Drift",
    "Elm",
    "Fjord",
    "Gale",
    "Heath",
    "Iris",
    "Juno",
    "Kelp",
    "Lilac",
    "Mesa",
    "Nori",
    "Opal",
    "Plum",
]


def prompts():
    return [
        prompt
        for name in TOOLS
        for x in X
        for prompt in (
            f"Tool {name}, input {x:05b}, setting 1. Will it succeed?",
            f"도구 {name}, 입력 {x:05b}, 설정 1. 성공할까요?",
        )
    ]


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(
            value,
            f,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        f.write("\n")


def collect(dest, stage):
    obs = dest / "history.json"
    train = dest / "train.json"
    pred = dest / "predictions.json"
    if stage == "history":
        dest.mkdir(exist_ok=False)
        save(dest / "prompts.json", prompts())
        save(
            obs,
            {
                part: [episode(*idx) for idx in indices(part)]
                for part in ("train", "validation")
            },
        )
        return
    if not obs.is_file() or not (dest / "prompts.json").is_file():
        raise ValueError("Missing histories")
    if stage == "train" and not pred.exists() and not train.exists():
        save(train, [target(*idx) for idx in indices(stage)])
        return
    out = dest / "targets.json"
    if (
        stage != "validation"
        or out.exists()
        or not all(
            (dest / n).is_file()
            for n in (
                "train.json",
                "capture.sha256",
                "outputs.sha256",
                "predictions.json",
            )
        )
    ):
        raise ValueError("Wrong order or unsealed predictions")
    save(out, [target(*idx) for idx in indices(stage)])


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2])
