"""R8506/07. Mix two current memory codes before the reader writes."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import rtm_repair_memodaymix_data as data
import rtm_repair_memodaythird_run as common
import torch
from rtm_repair_memodaymix_grade import ARMS
from rtm_repair_memodaythird_run import encode, flow, frozen, live, read, setup
from rtm_repair_memodayveto_layer import features, predict


def interpolate(two, three, weight):
    return two + weight * (three - two)


def decide(
    net,
    tail,
    rec,
    x,
    previous,
    ids,
    g,
    w,
    reliability,
    echo,
    *,
    reset=False,
    diagnostic=False,
):
    state = net.history(x[1], previous, "reset" if reset else "joint")
    three, two = (encode(net, slots, state, g.to(x.dtype)) for slots in x)
    adaptive, fixed = (a[:, : previous.shape[1]].reshape(-1, 1) for a in reliability)
    mixed = interpolate(two, three, adaptive)
    primary = read(net, tail, rec, mixed, ids)
    if diagnostic:
        return primary, mixed
    constant = interpolate(two, three, fixed)
    after, before = (read(net, tail, rec, code, ids) for code in (three, two))
    logits = [primary, after, before]
    if not reset:
        x3, x2 = x.reshape(2, -1, 4, 11).cpu().numpy()
        a, b = before.cpu().numpy(), after.cpu().numpy()
        f = features(a, b, x2, x3, g.reshape(-1).cpu().numpy())
        accept = (predict(f, w)[:, 0] >= 0) | (a.argmax(1) == b.argmax(1))
        guard = torch.as_tensor(accept, device=x.device)[:, None] & ~echo
        logits.extend(
            [
                torch.where(guard, after, before),
                torch.where(echo, before, after),
                interpolate(before, after, adaptive),
                read(net, tail, rec, constant, ids),
                torch.where(adaptive >= 0.5, after, before),
            ]
        )
    return logits, [mixed, three, two, constant], state.reshape(-1, 16)


@torch.no_grad()
def capture(tail, tok, d, device, archive, fitted, *, model):
    rec, lines = live.collect(tail, tok, d["prompts"], device)
    base, _ = live.collect(tail, tok, d["general"], device)
    for k, v in rec.items():
        np.testing.assert_allclose(
            v.cpu().numpy(), archive["native_" + k], rtol=0, atol=0.003
        )
    original = frozen("internal", tail.width, archive, device)
    x, previous, ids = setup(original, d, device, methods=1)
    width = previous.shape[1]
    eligible = torch.as_tensor(d["selected"][0], device=device).nonzero().flatten()
    sample = eligible[torch.arange(120, device=device) * len(eligible) // 120]
    live_rows = ids.reshape(-1)[sample]
    out = {"slots": x.cpu().numpy(), "sample": sample.cpu().numpy()}
    traces = []
    g = torch.as_tensor(d["gate"], device=device, dtype=torch.float64).reshape_as(
        previous
    )

    def trust(first, second):
        return torch.as_tensor(
            np.stack([d[first], d[second]]), dtype=x.dtype, device=device
        ).reshape(2, *previous.shape)

    reliability = trust("trust", "fixed")
    mistaken = trust("wrongTrust", "wrongFixed")
    archived = d["h"][np.arange(len(d["sku"])), d["sku"]]
    echo = torch.as_tensor(d["extra"][0] == archived, device=device)[:, None]
    for j, seed in enumerate(flow.SEEDS):
        actual, norms, outputs, states, codes = [], [], [], [], []

        w = d["weights"][model, j]
        for kpath, arm in enumerate(("full", "external", "direct")):
            net = flow.Reader(tail.width, arm)
            weights = {
                k: torch.from_numpy(fitted[f"s{j}_{arm}_" + k.replace(".", "_")])
                for k in net.state_dict()
            }
            net.load_state_dict(weights, strict=True)
            net = net.eval().requires_grad_(False).to(device)
            logits, block, state = decide(
                net, tail, rec, x, previous, ids, g, w[kpath], reliability, echo
            )
            states.append(state)
            outputs.extend(logits)
            codes.extend(block)

            if arm != "direct":
                sub = flow.pick(rec, live_rows)
                _, delta = flow.read(net, tail, sub, block[0][sample], net.path)
                values, norm = live.validate(
                    tail,
                    lines,
                    live_rows,
                    delta,
                    logits[0][sample],
                    external=arm == "external",
                )
                actual.append(values)
                norms.append(norm)
                if arm == "full":
                    internal = net
                    _, forced = flow.read(net, tail, base, block[0][sample], net.path)
        reset, block, _ = decide(
            internal,
            tail,
            rec,
            x,
            previous,
            ids,
            g,
            w[0],
            reliability,
            echo,
            reset=True,
        )
        outputs.append(rec["logits"][ids.reshape(-1)])
        outputs.extend(reset)
        codes.extend(block)
        cut = width // 2
        prefix, _ = decide(
            internal,
            tail,
            rec,
            x[:, :, :cut],
            previous[:, :cut],
            ids[:, :cut],
            g[:, :cut],
            w[0],
            reliability,
            echo,
            diagnostic=True,
        )
        prefix = prefix.reshape(len(previous), cut, 4)
        torch.testing.assert_close(
            prefix,
            outputs[0].reshape(len(previous), width, 4)[:, :cut],
            atol=0.003,
            rtol=0,
        )
        ledger = (
            torch.as_tensor(d["wrongPrevious"], device=device, dtype=previous.dtype)
            .reshape_as(previous)
            .clone()
        )
        weak = (
            torch.as_tensor(d["wrongGate"], device=device, dtype=g.dtype)
            .reshape_as(g)
            .clone()
        )
        current = mistaken.clone()
        wrong, _ = decide(
            internal,
            tail,
            rec,
            x,
            ledger,
            ids,
            weak,
            w[0],
            current,
            echo,
            diagnostic=True,
        )
        ledger.copy_(previous)
        weak.copy_(g)
        current.copy_(reliability)
        restored, restored_code = decide(
            internal,
            tail,
            rec,
            x,
            ledger,
            ids,
            weak,
            w[0],
            current,
            echo,
            diagnostic=True,
        )
        torch.testing.assert_close(restored_code, codes[0], atol=0, rtol=0)
        torch.testing.assert_close(restored, outputs[0], atol=0.003, rtol=0)
        traces.append(
            {
                "logits": torch.stack(outputs, 1).cpu().numpy(),
                "restoredCode": restored_code.cpu().numpy(),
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


def run(name, path, root, out, device="cuda", dataset=data, base=8504):
    common.run(
        name,
        path,
        root,
        out,
        device,
        dataset,
        base,
        capture_fn=partial(capture, model=dataset.MODELS.index(name)),
        extra_fields=("extra", "trust", "fixed", "wrongTrust", "wrongFixed"),
        arms=ARMS[:25] + ARMS[33:],
        layout="Per seed, three readers with eight predictions each, no write and three reset predictions. For each reader and reset, codes are mixed, always, two, fixed. Original two-receipt state and reliability filter are shared. Restoration includes the complete internal code.",
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
