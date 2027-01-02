"""R8453/54. Fit a trust state on training streams and run causal holdouts."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayblind_data as src
import rtm_repair_memodayblind_layer as flow
import rtm_repair_memodaypair_data as prior
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodayhold_run import frozen
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memomatrix_tail import MultiTail, days_ids


def setup(net, d, device, training):
    p = src.panel(d, training)
    length = (src.TRAIN if training else src.TEST)[2]

    def idx(k):
        return torch.as_tensor(p[k], dtype=torch.long, device=device)

    day = torch.eye(4, device=device)
    args = (
        day[idx("a")],
        day[idx("h")],
        idx("probes"),
        day[idx("receipts")],
        idx("item"),
    )
    _, trace = net.memory(*args)
    x = flow.slots(args, trace).reshape(-1, length, 4, 11)
    previous = idx("previous").reshape(-1, length)
    ids = (idx("item") - 2 + idx("korean") * 6).reshape(-1, length)
    if training:
        y = idx("label").reshape(-1, length)
        if not torch.equal(y[:, :-1], previous[:, 1:]):
            raise AssertionError("Misaligned training outcomes")
        return x, previous, ids, y
    return x, previous, ids, args


def forecast(net, tail, rec, path, x, previous, ids, mode="joint"):
    code, state = net.encode_order(x, previous, mode)
    parts = []
    for rows in torch.arange(len(code), device=code.device).split(512):
        sub = flow.pick(rec, ids.reshape(-1)[rows])
        logits, _ = flow.read(net, tail, sub, code[rows], path)
        parts.append(logits)
    return torch.cat(parts), code, state


@torch.no_grad()
def capture(tail, tok, d, device, archive):
    rec, lines = live.collect(tail, tok, d["prompts"], device)
    base, _ = live.collect(tail, tok, d["general"], device)
    for k, v in rec.items():
        np.testing.assert_allclose(
            v.cpu().numpy(), archive["native_" + k], rtol=0, atol=0.003
        )
    original = frozen("internal", tail.width, archive, device)
    training = setup(original, d, device, True)
    x, previous, ids, _ = setup(original, d, device, False)
    width = previous.shape[1]
    sample = torch.arange(120, device=device)
    sample = sample * width + sample % width
    live_rows = ids.reshape(-1)[sample]
    out = {"slots": x.cpu().numpy(), "sample": sample.cpu().numpy()}
    traces = []
    for j, seed in enumerate(flow.SEEDS):
        params, losses, times = [], [], []
        actual, norms, outputs, states = [], [], [], []
        for arm in flow.ARMS:
            start = clock(device)
            net, loss = flow.fit(arm, tail, rec, training, seed)
            params.append(sum(p.numel() for p in net.parameters()))
            times.append(clock(device) - start)
            losses.append(loss)
            for k, v in net.state_dict().items():
                out[f"s{j}_{arm}_" + k.replace(".", "_")] = v.cpu().numpy()
            print(
                seed, arm, params[-1], times[-1], float(loss[-32:].mean()), flush=True
            )
            path = net.path
            logits, code, state = forecast(net, tail, rec, path, x, previous, ids)
            outputs.append(logits)
            states.append(state.reshape(-1, 16))
            if arm not in ("full", "external"):
                continue
            sub = flow.pick(rec, live_rows)
            _, delta = flow.read(net, tail, sub, code[sample], path)
            values, norm = live.validate(
                tail,
                lines,
                live_rows,
                delta,
                logits[sample],
                external=path == "external",
            )
            actual.append(values)
            norms.append(norm)
            if arm == "full":
                internal = net
                _, forced = flow.read(net, tail, base, code[sample], path)
        if len(set(params)) != 1:
            raise ValueError("Unequal trainable parameters")
        for mode in ("reset", "wrong"):
            logits, _, state = forecast(
                internal, tail, rec, "internal", x, previous, ids, mode
            )
            outputs.append(logits)
            states.append(state.reshape(-1, 16))
        outputs.append(rec["logits"][ids.reshape(-1)])
        cut = width // 2
        prefix = forecast(
            internal, tail, rec, "internal", x[:, :cut], previous[:, :cut], ids[:, :cut]
        )[0]
        prefix = prefix.reshape(len(x), cut, 4)
        if (prefix - outputs[0].reshape(len(x), width, 4)[:, :cut]).abs().max() > 0.003:
            raise ValueError("Future information altered prefix")
        ledger = previous.clone()
        ledger[:, 1:] = (ledger[:, 1:] + 1) % 4
        corrupt = forecast(internal, tail, rec, "internal", x, ledger, ids)[0]
        ledger[:, 1:] = previous[:, 1:]
        repaired = forecast(internal, tail, rec, "internal", x, ledger, ids)[0]
        if (repaired - outputs[0]).abs().max() > 0.003 or (
            corrupt - outputs[7]
        ).abs().max() > 0.003:
            raise ValueError("Correction check failed")
        traces.append(
            {
                "logits": torch.stack(outputs, 1).cpu().numpy(),
                "loss": torch.stack(losses).cpu().numpy(),
                "params": np.array(params),
                "trainTime": np.array(times),
                "states": torch.stack(states).cpu().numpy(),
                "live": np.stack(actual, 1),
                "norm": np.stack(norms, 1),
                "prefix": prefix.cpu().numpy(),
                "restored": repaired.cpu().numpy(),
                "control": live.general(tail, tok, d["general"], device, base, forced),
            }
        )
    out.update({k: np.stack([d[k] for d in traces]) for k in traces[0]})
    return out


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8453 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8452, "data").name, src.PINS[8452])
    if set(d) != {
        *src.FIELDS,
        *["train_" + k for k in (*src.FIELDS, "label")],
        "prompts",
        "general",
    }:
        raise ValueError("Unexpected input")
    archive = src.io.load(root / prior.file(8384 + j, name).name, src.PINS[8384 + j])
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    ids = days_ids(tok)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(MultiTail(net, ids), tok, d, device, archive)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8452], src.PINS[8384 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "arms": (*flow.ARMS, "reset", "wrong", "off"),
            "seeds": flow.SEEDS,
            "layout": "Seed, stream-major active four-day logits by arm. Prefix and restoration logits from the internal reader. Trained recurrent weights, original two-receipt slots and recurrent states, disabled drift, forced general outputs and live check rows.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
