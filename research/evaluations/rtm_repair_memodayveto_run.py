"""R8492/93. Reread a selected memory code using a frozen backbone."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import rtm_repair_memodaythird_run as common
import rtm_repair_memodayveto_data as data
import torch
from rtm_repair_memodaythird_run import encode, flow, frozen, live, read, setup
from rtm_repair_memodayveto_grade import ARMS
from rtm_repair_memodayveto_layer import features, predict


def decide(net, tail, rec, x, previous, ids, g, w, reset=False, *, echo=None):
    """Two tentative reads followed by one final read of the chosen code."""
    state = net.history(x[1], previous, "reset" if reset else "joint")
    three, two = (encode(net, slots, state, g.to(x.dtype)) for slots in x)
    after, before = (read(net, tail, rec, code, ids) for code in (three, two))
    x3, x2 = x.reshape(2, -1, 4, 11).cpu().numpy()
    a, b = before.cpu().numpy(), after.cpu().numpy()
    f = features(a, b, x2, x3, g.reshape(-1).cpu().numpy())
    scores = predict(f, w)
    decision = np.column_stack((scores >= 0, f[:, 3] >= f[:, 2]))
    decision[a.argmax(1) == b.argmax(1)] = True
    if echo is not None:
        match = echo[:, : previous.shape[1]].reshape(-1)
        decision = np.column_stack(
            (decision[:, 0] & ~match, decision[:, 0], ~match, decision[:, 1])
        )
    mask = torch.as_tensor(decision, device=x.device)
    code = torch.where(mask[:, 0, None], three, two)
    chosen = read(net, tail, rec, code, ids)
    alternatives = [torch.where(mask[:, i, None], after, before) for i in (1, 2, 3)]
    return (
        [chosen, after, before, *alternatives],
        [code, three, two],
        state.reshape(-1, 16),
        scores,
        decision,
    )


@torch.no_grad()
def capture(tail, tok, d, device, archive, fitted, *, model, echo=None):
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
    for j, seed in enumerate(flow.SEEDS):
        actual, norms, outputs, states, codes = [], [], [], [], []
        scores, decisions = [], []
        w = d["weights"][model, j]
        for kpath, arm in enumerate(("full", "external", "direct")):
            net = flow.Reader(tail.width, arm)
            weights = {
                k: torch.from_numpy(fitted[f"s{j}_{arm}_" + k.replace(".", "_")])
                for k in net.state_dict()
            }
            net.load_state_dict(weights, strict=True)
            net = net.eval().requires_grad_(False).to(device)
            logits, block, state, s, dec = decide(
                net, tail, rec, x, previous, ids, g, w[kpath], echo=echo
            )
            states.append(state)
            outputs.extend(logits)
            codes.extend(block)
            scores.append(s)
            decisions.append(dec)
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
        reset, block, _, s, dec = decide(
            internal, tail, rec, x, previous, ids, g, w[0], reset=True, echo=echo
        )
        outputs.append(rec["logits"][ids.reshape(-1)])
        outputs.extend(reset[:3])
        codes.extend(block)
        scores.append(s)
        decisions.append(dec)

        def variant(*params, weights=w[0], echo=echo):
            return decide(*params, weights, echo=echo)[0][0]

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
            torch.as_tensor(d["wrongGate"], device=device, dtype=g.dtype)
            .reshape_as(g)
            .clone()
        )
        wrong = variant(internal, tail, rec, x, ledger, ids, weak)
        ledger.copy_(previous)
        weak.copy_(g)
        restored_output = decide(
            internal, tail, rec, x, ledger, ids, weak, w[0], echo=echo
        )
        restored = restored_output[0][0]
        if echo is not None:
            np.testing.assert_array_equal(decisions[0], restored_output[-1])
        if (restored - outputs[0]).abs().max() > 0.003:
            raise ValueError("Correction check failed")
        traces.append(
            {
                "logits": torch.stack(outputs, 1).cpu().numpy(),
                "scores": np.stack(scores),
                "decision": np.stack(decisions),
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
        if echo is not None:
            traces[-1]["restoredDecision"] = restored_output[-1]
        print(seed, "frozen", len(outputs), flush=True)
    out.update({k: np.stack([d[k] for d in traces]) for k in traces[0]})
    return out


def run(name, path, root, out, device="cuda", dataset=data, base=8490):
    common.run(
        name,
        path,
        root,
        out,
        device,
        dataset,
        base,
        capture_fn=partial(capture, model=dataset.MODELS.index(name)),
        arms=ARMS[:19] + ARMS[25:],
        layout="Per seed, three blocks of six decisions plus no write and three reset decisions. Each block including reset stores full, confidence, memory scores and their decisions followed by stronger. True accepts the third receipt. Codes are selected, always, two. The original two-probe histories are shared. Only gain-based third receipts are collected.",
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
