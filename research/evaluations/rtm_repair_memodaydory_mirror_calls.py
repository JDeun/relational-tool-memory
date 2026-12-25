"""Generate predictions before opening the target setting. No scoring here."""

import hashlib
import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_mirror_belief as policy
from rtm_repair_memodaydory_mirror_tool import environments

REG = "5a3ec6f31b0d4f371d0e9c129901094c78f69e8d"
ARMS = ("same", "other", "active", "noAnchor", "onlyOne", "unstructured")
NAMES = ("structured", "independent")


def episode(device, x):
    def pair(u):
        return tuple((u, s, device(u, s)) for s in (0, 1))

    past = tuple(r for u in (0, 1, 6, 7) for r in pair(u)) + ((x, 0, device(x, 0)),)
    options = (x ^ 6, x ^ 7)
    chosen = options.index(policy.select(x, past))
    # Isolated forks of the same past. No arm sees both branches' outcomes.
    branches = tuple(pair(u) for u in options)
    answers = {}
    for arm in ARMS:
        index = chosen if arm == "active" else int(arm == "other")
        answers[arm] = policy.replay(x, past, branches[index], arm)
    calls = "".join(str(r[-1]) for r in past + branches[0] + branches[1])
    return calls, str(chosen), answers


def panel(independent):
    block = {"calls": [], "plans": [], "bits": {k: [] for k in ARMS}}
    for dev, x in environments(independent):
        calls, plan, answers = episode(dev, x)
        block["calls"].append(calls)
        block["plans"].append(plan)
        for k in ARMS:
            block["bits"][k].append(answers[k])
    return block


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as file:
        json.dump(data, file, sort_keys=True, separators=(",", ":"), allow_nan=False)
        file.write("\n")


def run(folder, stage, seal=None):
    raw = folder / "predictions.json"
    target = folder / "targets.json"
    if target.exists():
        raise FileExistsError(target)
    if stage == "predict" and not raw.exists() and seal is None:
        doc = {k: panel(i == 1) for i, k in enumerate(NAMES)}
        save(raw, {"registration": REG, **doc})
    elif stage == "observe" and sha(raw) == seal:
        doc = {
            k: [str(dev(x, 1)) for dev, x in environments(i == 1)]
            for i, k in enumerate(NAMES)
        }
        save(target, {"registration": REG, "predictions": seal, **doc})
    else:
        raise ValueError("Unexpected stage, prediction seal or output file")


if __name__ == "__main__":
    folder, stage, *args = sys.argv[1:]
    run(Path(folder), stage, *args)
