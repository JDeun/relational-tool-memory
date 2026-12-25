"""Public discrete scoring plus an optional private forward-only replay."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_weave_trial as trial
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_ladder_metrics import score
from rtm_repair_memodaydory_ladder_pass import ARMS as LADDER
from rtm_repair_memodaydory_ladder_public import read_seal
from rtm_repair_memodaydory_weave_net import Weave


def read(folder):
    output = {
        line.split()[1]: line.split()[0]
        for line in (folder / "outputs.sha256").read_text().splitlines()
    }
    path = folder / "predictions.json"
    if trial.io.sha(path) != output["predictions.json"]:
        raise ValueError("Unsealed forecast")
    result = json.loads(path.read_text())
    a = np.asarray(result["bits"])
    if (
        a.dtype != np.bool_
        or a.shape != (2, 8, len(trial.ARMS), 24)
        or result != trial.predictions({"bits": a}, output["private.json"])
    ):
        raise ValueError("Malformed predictions")
    return a, output["private.json"]


def metrics(folder):
    bits, _ = read(folder)
    baseline, _ = read_seal(folder.parent / trial.SOURCE)
    older = {
        "ladder_" + k: baseline[:, i].reshape(8, 6, 2, 2)
        for i, k in enumerate(LADDER)
        if k not in ("bad", "restored")
    }
    y = trial.labels(folder.parent)
    groups = []
    for b in bits:
        arms = {k: b[:, i].reshape(8, 6, 2, 2) for i, k in enumerate(trial.ARMS)}
        arms.update(older)
        controls = tuple(k for k in arms if k not in ("positive", "edited", "restore"))
        result = score(arms, y, controls)
        for k, a in arms.items():
            tally = [0] * 8
            pairs = gains = losses = 0
            for t in range(8):
                for i in range(6):
                    for lang in range(2):
                        both = True
                        for j in range(2):
                            right = bool(a[t, i, lang, j] == y[t, i, j])
                            ours = bool(arms["positive"][t, i, lang, j] == y[t, i, j])
                            tally[t] += int(right)
                            both = both and right
                            gains += int(ours and not right)
                            losses += int(right and not ours)
                        pairs += int(both)
            r = result["arms"][k]
            if (sum(tally), tally, pairs, gains, losses) != (
                r["hits"],
                r["byTool"],
                r["both"],
                r["gains"],
                r["losses"],
            ):
                raise ArithmeticError("Unexpected control count")
        groups.append(result)
    return {
        "registration": trial.REG,
        "seeds": list(trial.SEEDS),
        "metrics": groups,
        "observations": int(y.size),
        "trainOnly": True,
    }


@torch.no_grad()
def replay(h, y, t, i, raw):
    p = {k: torch.from_numpy(v) for k, v in trial.frame.fit(h, t).items()}
    x = F.normalize(torch.from_numpy(h).double(), dim=-1)
    z = trial.frame.encode(x, p)
    c = torch.as_tensor(trial.contexts())
    e = trial.build(z, y, c)
    keep = torch.arange(192) // 24 == t
    data = trial.subset(e, keep)
    ambient = x[t].reshape(24, -1), p

    def model(prefix):
        m = Weave()
        m.load_state_dict(
            {k: torch.from_numpy(raw[prefix + "_" + k][i, t]) for k in m.state_dict()}
        )
        return m.eval()

    m = model("main")
    positive = m(data, ambient=ambient)
    fixed = m(data, feedback=False, ambient=ambient)
    edited = m(trial.subset(trial.build(z, y, c, edit=True), keep), ambient=ambient)
    for name, saved in (
        ("positive", positive),
        ("fixed", fixed),
        ("edited", edited),
        ("restored", positive),
    ):
        for k in ("h1", "h2", "first", "second"):
            if raw[name + "_" + k][i, t].tobytes() != saved[k].numpy().tobytes():
                raise ArithmeticError("Private trace changed")
    scores = {
        "positive": positive["score"],
        "restore": positive["score"],
        "folded": positive["folded"],
        "fixed": fixed["score"],
        "edited": edited["score"],
        "reverse": m({**data, "signs": -data["signs"]}, ambient=ambient)["score"],
        "noFirst": m(data, first=False, ambient=ambient)["score"],
        "noSecond": m(data, second=False, ambient=ambient)["score"],
        "erase": m(data, first=False, second=False, ambient=ambient)["score"],
        "refit": model("refit")(data, feedback=False, ambient=ambient)["score"],
        "blind": model("blind")(trial.no_states(data))["score"],
        **trial.predict(e, y, t),
    }
    for j, k in enumerate(trial.ARMS):
        if scores[k].numpy().tobytes() != raw["scores"][i, t, j].tobytes():
            raise ArithmeticError("Prediction replay mismatch " + k)


def diagnose(a, m):
    bits = a["bits"]
    truth = bits[:, 0]

    def changed(k):
        return int((truth != bits[:, trial.ARMS.index(k)]).sum())

    def distance(k):
        return np.quantile(abs(a["scores"][:, 0] - k), [0.5, 0.95, 1]).tolist()

    actual = a["positive_second"]
    fixed = a["fixed_second"]
    swaps = actual.argmax(axis=-1) != fixed.argmax(axis=-1)
    flipped = truth != bits[:, trial.ARMS.index("fixed")]
    support = m["arms"]
    utility = bool(
        swaps.any()
        and flipped.any()
        and support["positive"]["hits"]
        > max(support[k]["hits"] for k in ("fixed", "refit"))
    )
    return {
        "maxWeightShift": np.quantile(
            abs(actual - fixed).max(axis=-1), [0.5, 0.95, 1]
        ).tolist(),
        "topChanged": int(swaps.sum()),
        "simultaneous": int((swaps & flipped).sum()),
        "byTool": swaps.sum(axis=1).tolist(),
        "scoreErrorCompact": distance(a["reduced"]),
        "scoreErrorFolded": distance(a["scores"][:, trial.ARMS.index("folded")]),
        "minMargin": float(abs(a["scores"][:, 0]).min()),
        "decisionsChanged": {k: changed(k) for k in trial.ARMS},
        "h1Edited": int((a["edited_h1"] != a["positive_h1"]).any(axis=-1).sum()),
        "h2Edited": int((a["edited_h2"] != a["positive_h2"]).any(axis=-1).sum()),
        "restored": all(
            a["positive_" + k].tobytes() == a["restored_" + k].tobytes()
            for k in ("first", "second", "h1", "h2")
        ),
        "feedbackCriterion": utility,
    }


def audit(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    public = metrics(folder)
    bits, seal = read(folder)
    raw = trial.io.load(folder / "private.json", seal)
    if not np.array_equal(raw["bits"], bits) or not np.array_equal(
        raw["scores"] > 0, bits
    ):
        raise ValueError("Published bits changed")
    if json.loads((folder / "private.json").read_text()) != {
        **trial.metadata(),
        "raw": trial.io.sha(folder / "private.npz"),
    }:
        raise ValueError("Unexpected run")
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ArithmeticError("Invalid trace")
    h = trial.passive(folder.parent / trial.SOURCE)[0][0]
    y = torch.from_numpy(trial.labels(folder.parent))
    stats = []
    for i, m in enumerate(public["metrics"]):
        for t in range(8):
            replay(h, y, t, i, raw)
        stats.append(diagnose({k: v[i] for k, v in raw.items()}, m))
    return {
        **public,
        "diagnostics": stats,
        "replayed": True,
        "feedbackCriterion": all(s["feedbackCriterion"] for s in stats),
        "adoption": False,
    }


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    fn = {"public": metrics, "audit": audit}[mode]
    print(json.dumps(fn(Path(path)), sort_keys=True, allow_nan=False))
