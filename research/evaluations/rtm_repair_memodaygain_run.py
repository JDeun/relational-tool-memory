"""R8602/03. Freeze both readers and allocate verification by estimated gain."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaygain_data as data
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as layer
import rtm_repair_memodayselect_layer as one
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, make_tail, validate
from rtm_repair_memodaygain_clock import benchmark, priority
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayrank_run import restore


def frozen(episodes, name, j, device):
    prefix = f"{name}_single_s{j}_"

    def load(k):
        return torch.as_tensor(episodes[prefix + k], device=device)

    first = {m: load(m + "_v") for m in one.MODES if m != "mlp"}
    first["mlp"] = layer.baseline.Binding(len(first["linearH"]), True)
    first["mlp"].load_state_dict(
        {k: load("mlp_" + k.replace(".", "_")) for k in first["mlp"].state_dict()}
    )
    first["mlp"] = first["mlp"].eval().requires_grad_(False).to(device)
    gain = {
        k: torch.as_tensor(
            episodes[name + "_gain_" + k][j]
            if k in ("weight", "bias")
            else episodes[name + "_gain_" + k],
            device=device,
            dtype=torch.float64,
        )
        for k in ("center", "weight", "bias", "ridgeMean", "ridge")
    }
    return first, gain


@torch.no_grad()
def capture(tail, tok, public, episodes, name, device, *, choose=None, meter=benchmark):
    train, _ = live.collect(tail, tok, public["train"], device)
    train_b, _ = live.collect(tail, tok, public["trainOther"], device)
    a, lines = live.collect(tail, tok, public["marked"], device)
    b, other = live.collect(tail, tok, public["other"], device)
    base, _ = live.collect(tail, tok, public["general"], device)
    initial = layer.inputs(train, train_b)
    held = layer.inputs(a, b)

    centers = {
        k: torch.as_tensor(episodes[name + "_" + k + "Mean"], device=device)
        for k in initial
    }
    center = {
        k: torch.as_tensor(episodes[name + "_single_mean_" + k], device=device)
        for k in initial
    }
    out = {k: asarray(torch.cat([initial[k], held[k]])) for k in initial}
    for key in ("h", "final"):
        out["single_" + key] = asarray(torch.cat([train[key].float(), a[key].float()]))
        out["mean_" + key] = asarray(center[key])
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

        first, gain = frozen(episodes, name, j, device)
        counts = []
        for mode, w in first.items():
            state = w.state_dict() if mode == "mlp" else {"v": w}
            counts.append(sum(t.numel() for t in state.values()))
            for k, v in state.items():
                out[f"s{j}_{mode}_" + k.replace(".", "_")] = asarray(v)
        single, one_logits, one_change, one_gate = one.steer(
            tail, a, center, first["internal"]
        )
        tr = one.steer(tail, train, center, first["internal"])[3]
        orientation = 1 if (tr * signs).sum().item() >= 0 else -1
        left = torch.stack(
            [single]
            + [one.score(tail, a, center, first[m], m) for m in one.MODES[1:]]
            + [one_gate * orientation, a["logits"][:, 0] - a["logits"][:, 1]]
        )
        ranked, direct = torch.as_tensor(episodes[name + "_learned"][j], device=device)
        weights["rank"] = ranked
        pairscore = layer.evaluated(tail, a, b, weights, centers)[0]
        dual, logits, changes, gate = rank.steer(tail, a, b, ranked)
        right = torch.stack(
            [
                dual,
                rank.matched(a, b, direct),
                pairscore[4],
                pairscore[2],
                pairscore[3],
                gate * int(episodes[name + "_orientation"][j]),
                pairscore[1],
            ]
        )
        estimate = priority(a, single, gain, 0)
        if choose is None:
            selection = torch.argsort(
                estimate.view(-1, 8), dim=1, stable=True, descending=True
            )[:, :2]
            mask = (
                torch.zeros_like(single, dtype=torch.bool)
                .view(-1, 8)
                .scatter_(1, selection, True)
                .view(-1)
            )
        else:
            mask = choose(estimate)
        margin = torch.where(mask, dual, single)
        days = layer.all_days(tail, a, weights["internal"], "internal")
        chosen = layer.lookup(margin[p], test[o])
        edit = layer.rms(a["h"][p]) * weights["internal"][chosen]
        actual = []
        for tokens, diff, expected in (
            (lines, one_change[p], one_logits[p]),
            (lines, changes[0, p], logits[0, p]),
            (other, changes[1, p], logits[1, p]),
            (lines, edit, days[p, chosen]),
        ):
            check, _ = validate(tail, tokens, p, diff, expected, False)
            actual.append(asarray(check))
        changed = [
            asarray(layer.replace(tail, a, weights, margin, v))
            for v in (wrong, restored)
        ]
        active = torch.where(mask[:, None], changes[0], one_change)
        general = np.stack(
            [
                live.general(tail, tok, public["general"], device, base, d)
                for d in (active[p], edit)
            ]
        )
        runs.append(
            {
                "single": asarray(left),
                "dual": asarray(right),
                "firstLogits": asarray(one_logits),
                "dualLogits": asarray(logits),
                "trainGate": asarray(tr),
                "orientation": np.array(orientation),
                "values": asarray(days),
                "selected": asarray(mask),
                "receipt": np.stack(changed),
                "live": np.stack(actual),
                "general": general,
                "estimate": asarray(estimate),
                "params": np.array(counts),
            }
        )
        if j == 0:
            out.update(
                meter(
                    tail,
                    tok,
                    public,
                    episodes,
                    first,
                    center,
                    weights,
                    centers,
                    device,
                    gain,
                )
            )
        print("checked", seed, flush=True)
    out.update({k: np.stack([r[k] for r in runs]) for k in runs[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8602 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8600, "data"), (8601, "extra"))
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
            "sources": [data.PINS[8600], data.PINS[8601]],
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
            "single": one.MODES,
            "frozen": layer.ROUTES + layer.WRITES + ("rank", "matched"),
            "steps": 0,
            "batch": layer.BATCH,
            "timed": data.TIMED,
            "arms": data.ARMS + data.AUX,
            "versions": ["clean", "wrong", "restored"],
            "warmups": 4,
            "layout": "First-view and two-view margins: internal, matched, linearF, linearH, mlp, oriented gate, frozen. Offline alternatives computed exhaustively, timed run encodes only assigned inputs. The first-view priority is trained on historical gains. Date writer tested after both source policies. Live checks single, pair A, pair B and selected day. Timing includes four warm-up batches only in query counters.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
