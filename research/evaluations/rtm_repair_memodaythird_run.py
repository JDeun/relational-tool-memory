"""R8478/79. Test a third receipt while retaining a common history."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayblind_data as trained
import rtm_repair_memodayblind_layer as flow
import rtm_repair_memodaypair_data as prior
import rtm_repair_memodaythird_data as src
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodayhold_run import frozen
from rtm_repair_memodaypair_run import REVISIONS
from rtm_repair_memodaythird_grade import ARMS
from rtm_repair_memomatrix_tail import MultiTail, days_ids


def setup(net, d, device, *, methods=3):
    if methods not in (1, 3):
        raise ValueError("Unknown diagnostic budget")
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
    sku = torch.as_tensor(d["sku"], device=device, dtype=torch.long)
    selected = torch.as_tensor(d["selected"][:methods], device=device, dtype=torch.bool)
    extra = torch.as_tensor(d["extra"], device=device, dtype=torch.long)
    if not torch.equal(extra >= 0, selected) or not (selected.sum(1) == 2048).all():
        raise ValueError("Unexpected read mask")
    a, h, probes, receipts, item = args
    variants = []
    for m in range(methods):
        active = selected[m].nonzero().flatten()
        third = (
            a[active],
            h[active],
            torch.cat((probes[active], sku[active, None]), dim=1),
            torch.cat((receipts[active], day[extra[m, active]][:, None]), dim=1),
            item[active],
        )
        _, trace3 = net.memory(*third)
        if trace3.shape != (2048, 43):
            raise AssertionError("Invalid three-step trace")
        # Keep the original prior, then take the last posterior and local state.
        latest = flow.slots(third, torch.cat((trace3[:, :18], trace3[:, -12:]), dim=1))
        slots = x.reshape(-1, 4, 11).clone()
        torch.testing.assert_close(
            slots[active, :, :2], latest[:, :, :2], atol=1e-5, rtol=0
        )
        slots[active, :, 2:] = latest[:, :, 2:]
        variants.append(slots.reshape_as(x))
    return torch.stack([*variants, x]), previous, ids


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


def variant(net, tail, rec, x, previous, ids, g):
    state = net.history(x[3], previous)
    return read(net, tail, rec, encode(net, x[0], state, g), ids)


@torch.no_grad()
def capture(tail, tok, d, device, archive, fitted):
    rec, lines = live.collect(tail, tok, d["prompts"], device)
    base, _ = live.collect(tail, tok, d["general"], device)
    for k, v in rec.items():
        np.testing.assert_allclose(
            v.cpu().numpy(), archive["native_" + k], rtol=0, atol=0.003
        )
    original = frozen("internal", tail.width, archive, device)
    x, previous, ids = setup(original, d, device)
    width = previous.shape[1]
    eligible = torch.as_tensor(d["selected"][0], device=device).nonzero().flatten()
    sample = eligible[torch.arange(120, device=device) * len(eligible) // 120]
    live_rows = ids.reshape(-1)[sample]
    out = {"slots": x.cpu().numpy(), "sample": sample.cpu().numpy()}
    traces = []
    g = torch.as_tensor(d["gate"], device=device, dtype=x.dtype).reshape_as(previous)
    for j, seed in enumerate(flow.SEEDS):
        actual, norms, outputs, states, codes = [], [], [], [], []
        for arm in ("full", "external", "direct"):
            net = flow.Reader(tail.width, arm)
            weights = {
                k: torch.from_numpy(fitted[f"s{j}_{arm}_" + k.replace(".", "_")])
                for k in net.state_dict()
            }
            net.load_state_dict(weights, strict=True)
            net = net.eval().requires_grad_(False).to(device)
            state = net.history(x[3], previous)
            states.append(state.reshape(-1, 16))
            for i in range(4):
                code = encode(net, x[i], state, g)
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
        reset = encode(internal, x[0], torch.zeros_like(state), g)
        codes.append(reset)
        outputs.append(read(internal, tail, rec, reset, ids))
        outputs.append(rec["logits"][ids.reshape(-1)])
        cut = width // 2
        prefix = variant(
            internal,
            tail,
            rec,
            x[:, :, :cut],
            previous[:, :cut],
            ids[:, :cut],
            g[:, :cut],
        ).reshape(len(previous), cut, 4)
        if (
            prefix - outputs[0].reshape(len(previous), width, 4)[:, :cut]
        ).abs().max() > 0.003:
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
        wrong = variant(internal, tail, rec, x, ledger, ids, weak)
        ledger.copy_(previous)
        weak.copy_(g)
        restored = variant(internal, tail, rec, x, ledger, ids, weak)
        if (restored - outputs[0]).abs().max() > 0.003:
            raise ValueError("Correction check failed")
        traces.append(
            {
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
def run(
    name,
    path,
    root,
    out,
    device="cuda",
    dataset=src,
    base=8476,
    *,
    capture_fn=capture,
    arms=ARMS[:14],
    layout=None,
    extra_fields=("extra",),
):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = dataset.MODELS.index(name)
    n = base + 2 + j
    dest = out / dataset.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = dataset.io.load(root / dataset.file(base, "data").name, dataset.PINS[base])
    additional = dataset.io.load(
        root / dataset.file(base + 1, "extra").name, dataset.PINS[base + 1]
    )
    if set(additional) != set(extra_fields) or set(d).intersection(additional):
        raise ValueError("Unexpected third-query fields")
    d.update(additional)
    fitted = dataset.io.load(
        root / trained.file(8453 + j, name).name, dataset.PINS[8453 + j]
    )
    archive = dataset.io.load(
        root / prior.file(8384 + j, name).name, dataset.PINS[8384 + j]
    )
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
    raw = capture_fn(MultiTail(net, ids), tok, d, device, archive, fitted)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    dataset.io.save(
        dest,
        {
            "run": n,
            "registration": dataset.REG,
            "sources": [
                dataset.PINS[base],
                dataset.PINS[base + 1],
                dataset.PINS[8384 + j],
                dataset.PINS[8453 + j],
            ],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "arms": arms,
            "seeds": flow.SEEDS,
            "layout": layout
            or "Seed, stream-major active four-day logits by arm. Prefix and restoration logits from the internal reader. Frozen readers, gain/uncertainty/rotation/two slots, shared two-receipt recurrent states, disabled drift, forced general outputs and live check rows.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
