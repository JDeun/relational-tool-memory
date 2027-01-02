"""R8572/73. Condition the two internal source edits on the requested region."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayrank_data as data
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as layer
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, make_tail, validate
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayscope_clock import benchmark
from rtm_repair_memomatrix_layer import pick


def measure(tail, a, b, weights, ranked, direct, orientation, test, device):
    def make(arm):
        def run(p, o):
            ids = torch.as_tensor(p, device=device)
            pairs = test[torch.as_tensor(o, device=device)]
            if arm in (0, 14):
                left = pick(a, ids)
                margin = rank.steer(tail, left, pick(b, ids), ranked)[0]
            elif arm == 19:
                left, right = ({k: x[k][ids] for k in ("h", "final")} for x in (a, b))
                margin = rank.matched(left, right, direct)
            else:
                margin = orientation * rank.proxy(
                    {"h": a["h"][ids]}, {"h": b["h"][ids]}, ranked
                )
            day = layer.lookup(margin, pairs)
            if arm == 0:
                logits, _ = layer.write(
                    tail, left, weights["internal"], day, "internal"
                )
                return asarray(logits.argmax(-1))
            return asarray(day)

        return run

    return benchmark([make(arm) for arm in data.TIMED], device=device)


def restore(episodes, name, j, device):
    prefix = f"{name}_s{j}_"
    result = {}
    for key in layer.ROUTES + layer.WRITES:
        if key == "mlp":
            state = layer.baseline.Binding(len(result["steer"]), True)
            state.load_state_dict(
                {
                    k: torch.as_tensor(episodes[prefix + "mlp_" + k.replace(".", "_")])
                    for k in state.state_dict()
                }
            )
            result[key] = state.eval().requires_grad_(False).to(device)
        else:
            result[key] = torch.as_tensor(episodes[prefix + key + "_v"], device=device)
    return result


@torch.no_grad()
def capture(tail, tok, public, episodes, name, device):
    train, _ = live.collect(tail, tok, public["train"], device)
    train_b, _ = live.collect(tail, tok, public["trainOther"], device)
    a, lines = live.collect(tail, tok, public["marked"], device)
    b, other = live.collect(tail, tok, public["other"], device)
    base, _ = live.collect(tail, tok, public["general"], device)
    initial = layer.inputs(train, train_b)
    held = layer.inputs(a, b)
    centers = {k: v.mean(0) for k, v in initial.items()}
    out = {k: asarray(torch.cat([initial[k], held[k]])) for k in initial}
    out.update({k + "Mean": asarray(centers[k]) for k in centers})
    pairs, y, test, wrong, restored = (
        torch.as_tensor(episodes[k], device=device, dtype=torch.long)
        for k in ("train", "trainY", "test", "wrong", "restored")
    )
    if any(
        v.size() != (32, 2) or v.min() < 0 or v.max() > 7 or (v[:, 0] == v[:, 1]).any()
        for v in (test, wrong, restored)
    ):
        raise ValueError("Invalid test day codes")
    off = torch.stack((a["logits"], b["logits"]))
    out["off"] = asarray(off)
    row = torch.arange(120, device=device)
    p, o = row * 256 // 120, row % 32
    out["sample"] = asarray(p * 32 + o)
    matches = (y[:, :, None] == pairs[None]).all(1)
    if not (matches.sum(1) == 1).all():
        raise ValueError("Training requires unique source choices")
    signs = matches[:, 0].long() * 2 - 1
    runs = []
    for j, seed in enumerate(data.SEEDS):
        weights = restore(episodes, name, j, device)
        counts = []
        for mode, w in weights.items():
            state = w.state_dict() if mode == "mlp" else {"v": w}
            counts.append(sum(t.numel() for t in state.values()))
            for k, v in state.items():
                out[f"s{j}_{mode}_" + k.replace(".", "_")] = asarray(v)
        times, losses, learned = [], [], []
        for mode in ("rank", "matched"):
            start = clock(device)
            fitted, loss = rank.fit(tail, train, train_b, signs, seed, mode)
            times.append(clock(device) - start)
            losses.append(asarray(loss))
            learned.append(fitted)
        ranked, direct = learned
        score, static, _ = layer.evaluated(tail, a, b, weights, centers)
        old = score[0].clone()
        margin, logits, changes, gate = rank.steer(tail, a, b, ranked)
        score[0] = margin
        tr = rank.proxy(train, train_b, ranked)
        orientation = 1 if (tr * signs).sum().item() >= 0 else -1
        reverse, rev_logits, _, _ = rank.steer(
            tail, a, b, torch.stack((ranked[0], -ranked[1]))
        )
        extra = torch.stack(
            (old, rank.matched(a, b, direct), orientation * gate, reverse)
        )
        days = torch.stack(
            [layer.all_days(tail, a, weights[m], m) for m in layer.WRITES]
        )
        chosen = layer.lookup(score[0, p], test[o])
        edit = layer.rms(a["h"][p]) * weights["internal"][chosen]
        actual = []
        for tokens, diff, expected in (
            (lines, changes[0, p], logits[0, p]),
            (other, changes[1, p], logits[1, p]),
            (lines, edit, days[0, p, chosen]),
        ):
            check, _ = validate(tail, tokens, p, diff, expected, False)
            actual.append(asarray(check))
        # Do not use the day lookup for altered or restored evidence.
        changed = [
            asarray(layer.replace(tail, a, weights, score[0], v))
            for v in (wrong, restored)
        ]
        general = np.stack(
            [
                live.general(tail, tok, public["general"], device, base, d)
                for d in (changes[0, p], edit)
            ]
        )
        runs.append(
            {
                "scores": asarray(score),
                "static": asarray(static),
                "reverse": asarray(rev_logits),
                "extra": asarray(extra),
                "learned": asarray(torch.stack(learned)),
                "trainGate": asarray(tr),
                "orientation": np.array(orientation),
                "source": asarray(logits),
                "values": asarray(days),
                "receipt": np.stack(changed),
                "live": np.stack(actual),
                "general": general,
                "loss": np.stack(losses),
                "params": np.array(counts),
                "fitSeconds": np.array(times),
            }
        )
        if j == 0:
            out.update(
                measure(tail, a, b, weights, ranked, direct, orientation, test, device)
            )
        print("checked", seed, flush=True)
    out.update({k: np.stack([r[k] for r in runs]) for k in runs[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8572 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8570, "data"), (8571, "extra"))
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
            "sources": [data.PINS[8570], data.PINS[8571]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seeds": data.SEEDS,
            "fitted": ("rank", "matched"),
            "frozen": layer.ROUTES + layer.WRITES,
            "steps": layer.STEPS,
            "batch": layer.BATCH,
            "timed": data.TIMED,
            "arms": data.ARMS,
            "versions": ["clean", "wrong", "restored"],
            "warmups": 4,
            "layout": "Frozen reader parameters and two fitted matrices (rank and matched). Extra scores: static, matched, gate with training orientation, reversed internal edit. Scores by seed, source method (steer, no edit, linearH, MLP, linearF), policy. Day outputs by seed, writer, prompt, chosen day, answer token. Timings after encoding. Forced unrelated edits reported separately from disabled drift.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
