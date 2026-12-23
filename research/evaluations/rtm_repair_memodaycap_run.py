"""R8471/72. Bound learned attenuation using the current two observations."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayblind_data as trained
import rtm_repair_memodayblind_layer as flow
import rtm_repair_memodaycap_data as src
import rtm_repair_memodaypair_data as prior
import rtm_repair_memodaytune_data as fitted_gate
import rtm_repair_memodaytune_layer as tune
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycap_grade import ARMS
from rtm_repair_memodayhold_run import frozen
from rtm_repair_memodaypair_run import REVISIONS
from rtm_repair_memomatrix_tail import MultiTail, days_ids

SEEDS = (846405, 846406, 846407)


def setup(net, d, device):
    p = src.panel(d)
    length = src.TEST[2]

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
    return x, previous, ids


def read(net, tail, rec, code, ids):
    path = net.path
    parts = []
    for rows in torch.arange(len(code), device=code.device).split(512):
        sub = flow.pick(rec, ids.reshape(-1)[rows])
        logits, _ = flow.read(net, tail, sub, code[rows], path)
        parts.append(logits)
    return torch.cat(parts)


def encode(net, x, state, g):
    retained = state * (1 - g[..., None])
    return net.encode(
        torch.cat((x, retained[:, :, None, :].expand(-1, -1, 4, -1)), -1)
    ).reshape(-1, 16)


def bound(s, u):
    return s + (1 - s) * (3 * s).clamp(max=1) * u


def variant(net, tail, rec, x, previous, ids, g, gate):
    state = net.history(x, previous)
    return read(net, tail, rec, encode(net, x, state, bound(g, gate(x, state, g))), ids)


@torch.no_grad()
def capture(tail, tok, d, device, archive, fitted, saved):
    rec, lines = live.collect(tail, tok, d["prompts"], device)
    base, _ = live.collect(tail, tok, d["general"], device)
    for k, v in rec.items():
        np.testing.assert_allclose(
            v.cpu().numpy(), archive["native_" + k], rtol=0, atol=0.003
        )
    original = frozen("internal", tail.width, archive, device)
    if set(d) != {
        *src.FIELDS,
        "gate",
        "wrongGate",
        "wrongPrevious",
        "posterior",
        "prompts",
        "general",
    }:
        raise ValueError("Unexpected test fields")
    x, previous, ids = setup(original, d, device)
    width = previous.shape[1]
    sample = torch.arange(120, device=device)
    sample = sample * width + sample % width
    live_rows = ids.reshape(-1)[sample]
    out = {"slots": x.cpu().numpy(), "sample": sample.cpu().numpy()}
    traces = []
    g = torch.as_tensor(d["gate"], device=device, dtype=x.dtype).reshape_as(previous)
    fixed = bound(g, 1 / 3)
    for j, seed in enumerate(SEEDS):
        gate_values = []
        actual, norms, outputs, states, codes = [], [], [], [], []
        for branch, arm in enumerate(("full", "external", "direct")):
            net = flow.Reader(tail.width, arm)
            weights = {
                k: torch.from_numpy(fitted[f"s{j}_{arm}_" + k.replace(".", "_")])
                for k in net.state_dict()
            }
            net.load_state_dict(weights, strict=True)
            net = net.eval().requires_grad_(False).to(device)
            state = net.history(x, previous)
            states.append(state.reshape(-1, 16))
            gate = tune.Gate()
            gate.load_state_dict(
                {
                    k: torch.from_numpy(
                        saved[f"g{j}_{2 * branch}_" + k.replace(".", "_")]
                    )
                    for k in gate.state_dict()
                },
                strict=True,
            )
            gate = gate.eval().requires_grad_(False).to(device)
            learned = gate(x, state, g)
            bounded = bound(g, learned)
            strengths = [bounded, torch.zeros_like(g), torch.ones_like(g), g, fixed]
            if arm == "full":
                primary = gate
                lag = torch.zeros_like(g)
                lag[:, 1:] = bounded[:, :-1]
                strengths.append(lag)
            strengths.append(learned)
            gate_values.extend([v.flatten() for v in strengths])
            for i, strength in enumerate(strengths):
                code = encode(net, x, state, strength)
                codes.append(code)
                logits = read(net, tail, rec, code, ids)
                outputs.append(logits)
                if i == 0 and arm != "direct":
                    sub = flow.pick(rec, live_rows)
                    _, delta = flow.read(net, tail, sub, code[sample], net.path)
                    values, norm = live.validate(
                        tail,
                        lines,
                        live_rows,
                        delta,
                        logits[sample],
                        external=arm == "external",
                    )
                    actual.append(values)
                    norms.append(norm)
                    if arm == "full":
                        internal = net
                        _, forced = flow.read(net, tail, base, code[sample], net.path)
        outputs.append(rec["logits"][ids.reshape(-1)])
        cut = width // 2
        prefix = variant(
            internal,
            tail,
            rec,
            x[:, :cut],
            previous[:, :cut],
            ids[:, :cut],
            g[:, :cut],
            primary,
        ).reshape(len(x), cut, 4)
        if (prefix - outputs[0].reshape(len(x), width, 4)[:, :cut]).abs().max() > 0.003:
            raise ValueError("Future information altered prefix")
        ledger = (
            torch.as_tensor(d["wrongPrevious"], device=device, dtype=previous.dtype)
            .reshape_as(previous)
            .clone()
        )
        weak = (
            torch.as_tensor(d["wrongGate"], device=device, dtype=x.dtype)
            .reshape_as(g)
            .clone()
        )
        wrong = variant(internal, tail, rec, x, ledger, ids, weak, primary)
        ledger.copy_(previous)
        weak.copy_(g)
        restored = variant(internal, tail, rec, x, ledger, ids, weak, primary)
        if (restored - outputs[0]).abs().max() > 0.003:
            raise ValueError("Correction check failed")
        traces.append(
            {
                "strengths": torch.stack(gate_values).cpu().numpy(),
                "logits": torch.stack(outputs, 1).cpu().numpy(),
                "codes": torch.stack(codes).cpu().numpy(),
                "states": torch.stack(states).cpu().numpy(),
                "live": np.stack(actual, 1),
                "norm": np.stack(norms, 1),
                "prefix": prefix.cpu().numpy(),
                "restored": restored.cpu().numpy(),
                "wrong": wrong.cpu().numpy(),
                "control": live.general(tail, tok, d["general"], device, base, forced),
            }
        )
        print(seed, "frozen", len(outputs), flush=True)
    out.update({k: np.stack([d[k] for d in traces]) for k in traces[0]})
    return out


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8471 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8470, "data").name, src.PINS[8470])
    saved = src.io.load(
        root / fitted_gate.file(8465 + j, name).name, src.PINS[8465 + j]
    )
    fitted = src.io.load(root / trained.file(8453 + j, name).name, src.PINS[8453 + j])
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
    raw = capture(MultiTail(net, ids), tok, d, device, archive, fitted, saved)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [
                src.PINS[8470],
                src.PINS[8384 + j],
                src.PINS[8453 + j],
                src.PINS[8465 + j],
            ],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "arms": ARMS[:20],
            "seeds": SEEDS,
            "readers": flow.SEEDS,
            "layout": "Seed, stream-major active four-day logits by arm. Prefix and restoration logits from the internal reader. Frozen gates, frozen readers, original two-receipt slots and recurrent states, disabled drift, forced general outputs and live check rows.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
