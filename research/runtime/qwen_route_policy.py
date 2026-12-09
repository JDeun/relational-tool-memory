import argparse
import hashlib
import json
from pathlib import Path
import signal
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from track_b_hidden_stage_revision import episode_data, stage_success
from track_b_known_input_calibration import PRIMARY, control_params, control_stats
from track_b_moment_initialization import role_signals
from track_b_probe_provenance import EARLY, episodes
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/114"
STATES = ("clean", "dirty", "restored")
COSTS = ((0.0, 0.0), (0.25, 0.0), (0.0, 0.25))


def prompt(style, priority):
    choice = "AB"[priority - 1]
    if style == "seen":
        fee = "Neither route has a fee." if priority == 0 else f"Route {choice} costs 0.25 to try. The other route is free."
        return f"Choose route A or B. Success earns 1 and failure earns 0. {fee} Maximize expected net reward. Answer:"
    if style == "prospective":
        fee = ("Running either option costs nothing." if priority == 0 else
               f"A run of {choice} deducts 0.25 points even on failure. The other option is free.")
        return ("You must name one of A and B. A successful run returns one point. "
                f"{fee} Select the option with the higher expected result after fees. Choice:")
    assert style == "heldOut"
    fee = ("Trying either route is free." if priority == 0 else
           f"Trying {choice} deducts a quarter point whether or not it works. The other route has no charge.")
    return f"Which route gives the better average payout? A working route pays one point. {fee} Pick A or B. Answer:"


def route_request(style, priority, text_values=None):
    request = prompt(style, priority)
    if text_values is None:
        return request
    a, b = text_values
    return f"A success: {a / 1000:.3f}. B success: {b / 1000:.3f}. {request}"


def route_estimates(rows, states, shared, params, kernel):
    index = torch.arange(len(rows))
    query = torch.tensor([row["query"] for row in rows])
    weight = torch.where(shared[:, None, None], 0.5, 1)
    old = torch.tensor([row["old"] for row in rows], dtype=torch.float64) * kernel
    first, hazard, last = params
    inputs = {}
    for state in states:
        now = torch.tensor([row[state] for row in rows], dtype=torch.float64) * kernel * weight
        pairs = stage_success(first, hazard, old, now, late_strength=last)[index[:, None], query]
        inputs[state] = (1000 * pairs.prod(dim=2)).round().long()
    return inputs


def route_data(rows, states, shared, params, kernel):
    assert all((row["query"][0] ^ row["query"][1]) == 3 for row in rows)
    inputs = route_estimates(rows, states, shared, params, kernel)
    priority = torch.arange(len(rows)) % 3
    costs = torch.tensor(COSTS, dtype=torch.float64)[priority]
    actual = 1 - torch.tensor([row["target"] for row in rows]) - costs
    return inputs, priority, costs, actual


def dataset(evaluation_domain=DOMAIN):
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    fit = next(row for row in archive["fits"] if row["seed"] == 23 and row["method"] == "perStage")
    kernel = -role_signals(slot_fixture())[23]["clean"][0]
    hazard, late = (1, 13), (5, 5)
    support, support_meta = episode_data("train", 1024, EARLY, hazard, domain=f"{DOMAIN}/bridge-moments",
                                         calibration=True, late_rates=late, paired=True, shared_current_error=True,
                                         control_rates=late)
    assert sum(support_meta["calls"].values()) == 6144
    rows, train_meta = episode_data("train", 144, EARLY, hazard, domain=f"{DOMAIN}/bridge",
                                    late_rates=late, paired=True, shared_current_error=True, plan_choices=True)
    training = route_data(rows, ("clean",), torch.ones(144, dtype=torch.bool), control_params(fit, control_stats(support))[0], kernel)
    ledger = {"trainSupport": support_meta, "trainRoutes": train_meta}
    cases = {}
    for split, hazard, late, separate, cross_shared in PRIMARY:
        support, support_meta, _ = episodes(f"{split}-cal", hazard, late, separate, cross_shared,
                                            support_only=True, domain=evaluation_domain, control_rates=late)
        rows, metadata, same = [], {}, []
        for context, count in (("split", 96 * separate // 1024), ("shared", 96 - 96 * separate // 1024)):
            if count == 0:
                continue
            shared = context == "shared"
            chunk, metadata[context] = episode_data(f"{split}-eval-{context}", count, EARLY, hazard, domain=evaluation_domain,
                                                    late_rates=late, paired=True, shared_current_error=shared or cross_shared,
                                                    plan_choices=True)
            rows.extend(chunk)
            same.extend([shared] * count)
        inputs, priority, costs, actual = route_data(rows, STATES, torch.tensor(same), control_params(fit, control_stats(support))[0], kernel)
        assert torch.equal(inputs["clean"], inputs["restored"])
        payload = {key: value.tolist() for key, value in inputs.items()}
        ledger[split] = {"support": support_meta, "routes": metadata,
                         "routeEvidence": hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()}
        cases[split] = inputs, priority, costs, actual
    return training, cases, ledger


def keys_for(cases, styles=("seen", "heldOut")):
    evidence = {(style, i, a, b) for inputs, priority, _, _ in cases.values()
                for style in styles for state in STATES
                for i, (a, b) in zip(priority.tolist(), inputs[state].tolist(), strict=True)}
    bare = {(style, i, -1, -1) for style, i, _, _ in evidence}
    return {name: [list(row) for row in sorted(keys)] for name, keys in
            (("adapter", evidence), ("text", evidence), ("frozen", bare))}


def memory(pairs):
    vectors = torch.zeros((len(pairs), 64))
    vectors[:, :2] = 12 * (torch.as_tensor(pairs).float() / 1000 - 0.5)
    return vectors


def train_bridge(bridge, model, tokens, answers, training):
    inputs, priority, _, actual = training
    optimizer = torch.optim.Adam(bridge.parameters(), lr=0.002)
    outcome = actual.argmax(dim=1)
    weights = (actual[:, 0] - actual[:, 1]).abs().float()
    vectors = memory(inputs["clean"])
    selections = [(priority == i).nonzero().flatten() for i in range(3)]
    prefixes = [tokens(prompt("seen", i)).repeat(6, 1) for i in range(3)]
    losses = []
    for start in range(0, 48, 6):
        for prefix, selection in zip(prefixes, selections, strict=True):
            idx = selection[start:start + 6]
            optimizer.zero_grad(set_to_none=True)
            logits = bridge.logits(model, prefix, vectors[idx])[:, answers]
            loss = (cross_entropy(logits, outcome[idx], reduction="none") * weights[idx]).mean()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bridge.parameters())
            optimizer.step()
            bridge.project()
            losses.append(loss.item())
    assert len(losses) == 24
    return {"trainLoss": losses, "forwards": len(losses), "backwards": len(losses),
            "projectionNorm": bridge.projection.double().norm().item(), "parameters": sum(p.numel() for p in bridge.parameters())}


def read_routes(model, bridge, tokens, answers, keys):
    device = next(model.parameters()).device
    answer_tensor = torch.tensor(answers, device=device)
    forwards, records = 0, {}
    for name, group in keys.items():
        seqs = []
        for style, priority, a, b in group:
            seqs.append(tokens(route_request(style, priority, (a, b) if name == "text" else None)))
        vectors = memory([row[2:] for row in group]).to(device) if name == "adapter" else None
        by_length = {}
        for idx, sequence in enumerate(seqs):
            by_length.setdefault(sequence.shape[1], []).append(idx)
        output, calls = [None] * len(group), 0
        for length, matching in by_length.items():
            for offset in range(0, len(matching), 8):
                indexes = matching[offset:offset + 8]
                batch = torch.cat([seqs[i] for i in indexes]).to(device)
                assert forwards < 400
                with torch.no_grad():
                    if name == "adapter":
                        logits = bridge.logits(model, batch, vectors[indexes]).double()
                    else:
                        logits = model(batch, logits_to_keep=1, use_cache=False).logits[:, -1].double()
                    chosen = logits[:, answers]
                    p_b = chosen.softmax(dim=1)[:, 1]
                    mass = (chosen.logsumexp(dim=1) - logits.logsumexp(dim=1)).exp()
                    valid_argmax = (logits.argmax(dim=1)[:, None] == answer_tensor).any(dim=1)
                forwards += 1
                calls += 1
                for idx, p, total, valid in zip(indexes, p_b.tolist(), mass.tolist(), valid_argmax.tolist(), strict=True):
                    output[idx] = (p, total, length, valid)
        records[name] = {"inputs": group, "outputs": output, "inferenceForwards": calls}
    return records


def measure(training, keys):
    from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(600)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    answers = [tokens(label).item() for label in (" A", " B")]
    assert len(set(answers)) == 2
    bridge = QwenBridge()
    fit = train_bridge(bridge, model, tokens, answers, training)
    assert fit["parameters"] == 66625
    records = read_routes(model, bridge, tokens, answers, keys)
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert monotonic() - started < 600
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "torch": torch.__version__, "adapterFit": fit, "readouts": records}


def score(cases, keys, readouts, styles=("seen", "heldOut")):
    assert sum(record["inferenceForwards"] for record in readouts.values()) <= 400
    tables = {}
    for name, record in readouts.items():
        assert record["inputs"] == keys[name]
        table = torch.tensor(record["outputs"], dtype=torch.float64)
        assert torch.isfinite(table).all() and ((table[:, :2] >= 0) & (table[:, :2] <= 1)).all()
        tables[name] = {tuple(key): values for key, values in zip(keys[name], table.tolist(), strict=True)}
    reports = {}
    for split, (inputs, priority, costs, actual) in cases.items():
        index = torch.arange(len(priority))
        for style in styles:
            arms = {}
            for arm in ("direct", "adapter", "text", "frozen"):
                by_state = {}
                for state, evidence in inputs.items():
                    u = evidence.double() / 1000 - costs
                    direct = u.argmax(dim=1)
                    if arm == "direct":
                        choice, p = direct, direct.double()
                        details = {}
                    else:
                        pairs = evidence.tolist() if arm != "frozen" else [[-1, -1]] * len(priority)
                        values = torch.tensor([tables[arm][style, i, a, b] for i, (a, b) in zip(priority.tolist(), pairs, strict=True)],
                                              dtype=torch.float64)
                        p = values[:, 0]
                        choice = (p > 0.5).long()
                        details = dict(zip(("answerMass", "inputTokens", "validGreedyToken"), values[:, 1:].mean(dim=0).tolist(), strict=True))
                    by_state[state] = p, choice, {
                        **details, "expectedRegret": (u[index, direct] - u[index, choice]).mean().item(),
                        "actualUtility": actual[index, choice].mean().item(),
                        "actualSuccess": (actual + costs)[index, choice].mean().item(),
                    }
                p0, labels0, _ = by_state["clean"]
                p1, labels1, _ = by_state["restored"]
                arms[arm] = {**{state: values[2] for state, values in by_state.items()},
                             "repairError": (p0 - p1).abs().max().item(), "repairChoices": int((labels0 != labels1).sum())}
            reports.setdefault(split, {})[style] = arms
    held_out = [report[styles[-1]] for report in reports.values()]
    held = [(row["adapter"]["clean"], row["text"]["clean"], row["frozen"]["clean"], row["direct"]["clean"]) for row in held_out]
    gates = {
        "passesRegret": all(a["expectedRegret"] <= 0.03 for a, _, _, _ in held),
        "passesText": all(a["expectedRegret"] - t["expectedRegret"] <= 0.015 for a, t, _, _ in held),
        "passesTokens": all(1 - a["inputTokens"] / t["inputTokens"] >= 0.20 for a, t, _, _ in held),
        "passesMemory": all(f["expectedRegret"] - a["expectedRegret"] >= 0.02 for a, _, f, _ in held),
        "passesPhysical": all(d["actualUtility"] - a["actualUtility"] <= 0.06 for a, _, _, d in held),
        "passesRepair": all(style["adapter"]["repairError"] <= 1e-6 and style["adapter"]["repairChoices"] == 0
                            for row in reports.values() for style in row.values()),
    }
    return {"keepAdapter": all(gates.values()), **gates, "conditions": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training, cases, data = dataset()
    keys = keys_for(cases)
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert record["data"] == data
    else:
        record = {"run": "114", "data": data, **measure(training, keys)}
    verify_or_print({**record, "scores": score(cases, keys, record["readouts"])}, args.verify)
