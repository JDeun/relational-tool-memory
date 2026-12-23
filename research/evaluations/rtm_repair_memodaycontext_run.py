"""R8520/21. Fit bilingual reader arms and check writes inside each frozen model."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaycontext_data as data
import rtm_repair_memodaycontext_layer as layer
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memomatrix_tail import MultiTail, days_ids


def make_tail(net, tok):
    ids = days_ids(tok)
    for digit in "5678":
        codes = tok(digit, add_special_tokens=False).input_ids
        if len(codes) != 1 or tok.decode(codes) != digit or codes[0] in ids:
            raise ValueError("Expected distinct single-token days")
        ids.append(int(codes[0]))
    tail = MultiTail(net, ids[:4])
    tail.ids = torch.tensor(ids, device=tail.weight.device)
    tail.weight = tail.head.weight.detach().index_select(0, tail.ids)
    if tail.head.bias is not None:
        tail.bias = tail.head.bias.detach().index_select(0, tail.ids)
    return tail


@torch.no_grad()
def validate(tail, lines, prompt, delta, expected, external):
    api = tail.live_external if external else tail.live
    if expected.shape != (120, 8) or delta.shape != (120, tail.width):
        raise ValueError("Check 120 eight-way reads")
    actual = torch.empty_like(expected)
    norm = delta.new_empty(len(delta))
    for rows, tokens in live._batches(
        [lines[j] for j in prompt.tolist()], prompt.device
    ):
        actual[rows], norm[rows] = api(tokens, delta[rows])
    live._check_logits(actual, expected)
    return actual, norm


def asarray(t):
    return t.detach().cpu().numpy()


@torch.no_grad()
def collect_view(tail, tok, public, device, opposite=None):
    a, _ = live.collect(tail, tok, public["trainPrompts"], device)
    rec, lines = live.collect(tail, tok, public["prompts"], device)
    base, _ = live.collect(tail, tok, public["general"], device)
    # An optional contrast changes the gate features only. The decoder still
    # reads each actual request, as do the external and disabled baselines.
    features = {k: torch.cat([a[k], rec[k]]) for k in ("h", "final")}
    if opposite is not None:
        other, _ = live.collect(tail, tok, opposite, device)
        features = {k: v - other[k] for k, v in features.items()}
    return a, rec, lines, base, features


@torch.no_grad()
def capture(tail, tok, public, episodes, device, *, opposite=None, sample=None):
    view = collect_view(tail, tok, public, device, opposite)
    return fit_scalar(tail, tok, public, episodes, device, view, sample)


@torch.no_grad()
def fit_scalar(tail, tok, public, episodes, device, view, sample):
    a, rec, lines, base, features = view
    out = {k: asarray(v) for k, v in features.items()}

    def get(k):
        return torch.as_tensor(episodes[k], device=device, dtype=torch.long)

    train, y, test, wrong, restored = map(
        get, ("train", "trainY", "test", "wrong", "restored")
    )
    x, xt = layer.centered(features["h"][:128], features["h"]).split((128, 256))
    ix = torch.arange(120, device=device) * 8192 // 120 if sample is None else sample
    p, o = ix // 32, ix % 32
    out["sample"] = asarray(ix)
    slots = torch.eye(8, device=device)[test[o]]
    result = []
    for j, seed in enumerate(data.SEEDS):
        row = {}
        curves, times, counts, gate, checks, norms, main = [], [], [], [], [], [], []
        for path in layer.PATHS:
            start = clock(device)
            net, loss = layer.fit(seed, path, tail, a, x, train, y)
            times.append(clock(device) - start)
            counts.append(sum(t.numel() for t in net.parameters()))
            curves.append(asarray(loss))
            for key, v in net.state_dict().items():
                out[f"s{j}_{path}_" + key.replace(".", "_")] = asarray(v)
            score = net.score(xt)
            gate.append(asarray(score))
            if path == "binary":
                continue
            logits, code = layer.predict(net, tail, rec, score, test, path)
            main.append(asarray(logits))
            if path == "direct":
                continue
            _, delta, _ = layer.response(
                net, tail, layer.pick(rec, p), score[p], slots, path
            )
            actual, norm = validate(
                tail, lines, p, delta, logits[p, o], path == "external"
            )
            checks.append(asarray(actual))
            norms.append(asarray(norm))
            if path == "external":
                continue
            row["code"] = asarray(code)
            for key, table in (("wrong", wrong), ("restored", restored)):
                l, c = layer.predict(net, tail, rec, score, table, path)
                row[key + "Logits"] = asarray(l)
                row[key + "Code"] = asarray(c)
            ablations = [asarray(rec["logits"][:, None, :].expand(-1, len(test), -1))]
            for mode in ("noEpisode", "noRelation", "fixed"):
                l, _ = layer.predict(net, tail, rec, score, test, path, mode)
                ablations.append(asarray(l))
            row["general"] = live.general(
                tail, tok, public["general"], device, base, delta
            )
        row.update(
            gate=np.stack(gate),
            logits=np.stack(main + ablations),
            loss=np.stack(curves),
            seconds=np.array(times),
            params=np.array(counts),
            live=np.stack(checks),
            norm=np.stack(norms),
        )
        result.append(row)
        print("finished seed", seed, flush=True)
    out.update({k: np.stack([row[k] for row in result]) for k in result[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8520 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8518, "data"), (8519, "extra"))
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
    raw = capture(tail, tok, public, episodes, device)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8518], data.PINS[8519]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seeds": data.SEEDS,
            "fitted": layer.PATHS,
            "steps": layer.STEPS,
            "batch": layer.BATCH,
            "arms": data.ARMS[:3] + data.ARMS[9:],
            "layout": "Unpadded train then test text features. Raw gate scores, train losses, fit seconds, learned parameters, seed by arm by prompt by order by day logits. Wrong receipt, restored, 120 native interventions per site and disabled/forced general probes per seed.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
