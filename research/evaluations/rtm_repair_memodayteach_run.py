"""R8625/26. Execute opposed single-view edits on both frozen model families."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memodayselect_layer as old
import rtm_repair_memodayteach_data as data
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, make_tail, validate
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayselect_clock import _linear_pair
from rtm_repair_memodayteach_clock import benchmark, steer


def weights(episodes, name, j, device):
    def get(k):
        return torch.as_tensor(episodes[name + "_" + k], device=device)

    rank_head = get("learned")[j, 0]
    direction = int(episodes[name + "_orientation"][j])
    if abs(direction) != 1:
        raise ValueError("Unknown training orientation")
    w, b = get("weight0")[0], get("bias0")[0]
    return {
        "rank": rank_head,
        "oriented": rank_head[1] * direction,
        "internal": get("internal_v")[j],
        "linearF": get("linearF_v")[j],
        "soft": w[:, j].contiguous(),
        "bias": b[j],
        "hard": w[:, 3].contiguous(),
        "hardBias": b[3],
        "center": get("center"),
        "first": get("single")[j],
        "firstMean": get("single_mean_h"),
        "mean": get("finalMean"),
    }


@torch.no_grad()
def capture(tail, tok, public, episodes, name, device):
    a, lines = live.collect(tail, tok, public["marked"], device)
    other, _ = live.collect(tail, tok, public["other"], device)
    general, _ = live.collect(tail, tok, public["general"], device)
    test, wrong, restored = [
        torch.as_tensor(episodes[key], device=device, dtype=torch.long)
        for key in ("test", "wrong", "restored")
    ]
    if any(
        y.shape != (32, 2) or y.min() < 0 or y.max() >= 8 or (y[:, 0] == y[:, 1]).any()
        for y in (test, wrong, restored)
    ):
        raise ValueError("Expected distinct candidate days")
    i = torch.arange(120, device=device)
    p, o = i * 256 // 120, i % 32
    out = {"sample": asarray(p * 32 + o), "off": asarray(a["logits"])}
    for k in ("h", "final"):
        out[k] = asarray(a[k].float())
        out["other_" + k] = asarray(other[k].float())
    rows = []
    for j, seed in enumerate(data.SEEDS):
        w = weights(episodes, name, j, device)
        margin, logits, delta, z = steer(tail, a, w)
        hard, hard_logits, _, hard_z = steer(
            tail, a, {**w, "soft": w["hard"], "bias": w["hardBias"]}
        )
        old_margin, old_logits, _, old_gate = old.steer(
            tail, a, {"h": w["firstMean"]}, w["first"]
        )
        paired, paired_logits, _, paired_gate = rank.steer(tail, a, other, w["rank"])
        linear = _linear_pair(a["final"], other["final"], w, {"final": w["mean"]})
        values = scope.all_days(tail, a, w["internal"], "internal")
        chosen = scope.lookup(margin[p], test[o])
        edit = scope.rms(a["h"][p]) * w["internal"][chosen]
        actual = []
        for change, expected in (
            (delta[0, p], logits[0, p]),
            (delta[1, p], logits[1, p]),
            (edit, values[p, chosen]),
        ):
            result, _ = validate(tail, lines, p, change, expected, False)
            actual.append(asarray(result))
        receipt = torch.stack(
            [scope.replace(tail, a, w, margin, y) for y in (wrong, restored)]
        )
        gen = np.stack(
            [
                live.general(tail, tok, public["general"], device, general, d)
                for d in (delta[0, p], delta[1, p], edit)
            ]
        )
        saved = {
            "margin": margin,
            "hardMargin": hard,
            "oldMargin": old_margin,
            "pairedMargin": paired,
            "linear": linear,
            "logits": logits,
            "hardLogits": hard_logits,
            "oldLogits": old_logits,
            "pairedLogits": paired_logits,
            "pairedGate": paired_gate,
            "oldGate": old_gate,
            "student": z,
            "hardStudent": hard_z,
            "values": values,
            "receipt": receipt,
            "delta": delta,
            "dayDelta": edit,
        }
        rows.append(
            {
                "live": np.stack(actual),
                "general": gen,
                **{k: asarray(v) for k, v in saved.items()},
            }
        )
        if j == 0:
            out.update(benchmark(tail, tok, public, episodes, w, device))
        print("checked", seed, flush=True)
    out.update({k: np.stack([row[k] for row in rows]) for k in rows[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8625 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8623, "data"), (8624, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = make_tail(net, tok)
    versions = [t._version for t in net.parameters()]

    raw = capture(tail, tok, public, episodes, name, device)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8623], data.PINS[8624]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seeds": data.SEEDS,
            "fitted": (),
            "targets": ["mixed", "hard", "teacher"],
            "steps": 0,
            "batch": 8,
            "timed": data.TIMED,
            "arms": data.ARMS,
            "versions": ["clean", "wrong", "restored"],
            "warmups": 4,
            "layout": "Use only original text for the student. Frozen first and paired baselines. Both student edits and native date write tested in live model. Warmups included in SQL and second counts only. Cumulative mJ endpoint pairs per 64-request block.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
