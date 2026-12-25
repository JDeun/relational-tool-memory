"""One-coordinate-space training, two ambient writes at the saved Dory boundary."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_weave_basis as frame
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_ladder_archive import TRAIN, passive
from rtm_repair_memodaydory_ladder_text import contexts
from rtm_repair_memodaydory_ladder_train import labels
from rtm_repair_memodaydory_weave_episode import build
from rtm_repair_memodaydory_weave_kernel import predict
from rtm_repair_memodaydory_weave_net import no_states, subset, train

REG = "1d3707d112de9e4ba483998c5ba7d52666c51e43"
SOURCE = "rtm-dory2-ladder-f86cbe711"
SEEDS = (990601, 990602)
ARMS = (
    "positive",
    "folded",
    "noFirst",
    "noSecond",
    "erase",
    "fixed",
    "reverse",
    "edited",
    "restore",
    "refit",
    "blind",
    "logicKernel",
    "stateKernel",
)


def metadata():
    return {
        "registration": REG,
        "source": TRAIN,
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "threads": 1,
        "updates": 64,
        "trainingOnly": True,
        "layer": 5,
        "torch": str(torch.__version__),
    }


def predictions(raw, seal):
    return {
        "registration": REG,
        "source": TRAIN,
        "seal": seal,
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "bits": raw["bits"].tolist(),
    }


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def trial(h, y, t, seed):
    basis = {k: torch.from_numpy(v) for k, v in frame.fit(h, t).items()}
    state = F.normalize(torch.from_numpy(h).double(), dim=-1)
    z = frame.encode(state, basis)
    ctx = torch.as_tensor(contexts())
    records = build(z, y, ctx)
    held = (torch.arange(192) // 24) == t
    data = subset(records, held)
    ambient = state[t].reshape(24, -1), basis
    net = train(records, y, t, seed)
    refit = train(records, y, t, seed, feedback=False)
    neutral = no_states(records)
    blind = train(neutral, y, t, seed)
    with torch.no_grad():
        main = net(data, ambient=ambient)
        edited = net(subset(build(z, y, ctx, edit=True), held), ambient=ambient)
        restored = net(subset(build(z, y, ctx), held), ambient=ambient)
        fixed = net(data, feedback=False, ambient=ambient)
        paths = {
            "positive": main,
            "fixed": fixed,
            "noFirst": net(data, first=False, ambient=ambient),
            "noSecond": net(data, second=False, ambient=ambient),
            "erase": net(data, first=False, second=False, ambient=ambient),
            "reverse": net({**data, "signs": -data["signs"]}, ambient=ambient),
            "edited": edited,
            "restore": restored,
            "refit": refit(data, feedback=False, ambient=ambient),
            "blind": blind(subset(neutral, held)),
        }
        scores = {k: v["score"] for k, v in paths.items()}
        scores.update(predict(records, y, t))
        scores["folded"] = main["folded"]
        if set(scores) != set(ARMS):
            raise ArithmeticError("Missing comparator")
        logits = torch.stack([scores[k] for k in ARMS])
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Invalid scores")
        raw = {"scores": logits, "bits": logits > 0, "reduced": net(data)["score"]}
        for name, path in (
            ("positive", main),
            ("fixed", fixed),
            ("edited", edited),
            ("restored", restored),
        ):
            for k in ("h1", "h2", "first", "second"):
                raw[name + "_" + k] = path[k]
        for name, model in (("main", net), ("refit", refit), ("blind", blind)):
            raw.update({name + "_" + k: v for k, v in model.state_dict().items()})
        return {k: v.numpy() for k, v in raw.items()}


def generate(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    h = passive(root / SOURCE)[0][0]
    y = torch.from_numpy(labels(root))
    results = []
    for seed in SEEDS:
        rows = []
        for t in range(8):
            rows.append(trial(h, y, t, seed))
            print("completed fold", seed, t, flush=True)
        results.append(stack(rows))
    return stack(results)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    file = folder / "private.json"
    if any(
        (folder / k).exists()
        for k in ("private.json", "private.npz", "predictions.json")
    ):
        raise FileExistsError(folder)
    raw = generate(folder.parent)
    io.save(file, metadata(), raw)
    with (folder / "predictions.json").open("x") as f:
        json.dump(predictions(raw, io.sha(file)), f, allow_nan=False, sort_keys=True)
        f.write("\n")
