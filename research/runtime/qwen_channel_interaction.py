import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
from time import monotonic

import torch

from two_mode_factorized import brier, observed
from two_mode_query_completion import exact_distribution, expected_bits


PROMPT = "Will the tool call fail? Answer:"
HELD, MASK, RATES = 3, 2, (1, 2, 1)


def episodes(split):
    rows = []
    for i in range(120):
        draw = hashlib.sha256(f"rtm/two-mode/096/{split}/{i}".encode()).digest()
        hidden = (draw[0] & 1) | ((draw[1] & 1) << 1)
        query = i % 3
        support, target = expected_bits(hidden, HELD, query, MASK)
        pattern = sum((bit ^ (draw[2 + j] < RATES[j // 2] * 16)) << j for j, bit in enumerate(support))
        target ^= draw[6] < RATES[2] * 16
        rows.append((pattern, query, target))
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    return torch.tensor(rows), digest


def fixture():
    path = Path(__file__).resolve().parents[1] / "reference/two-mode-memory-pilot.mjs"
    source = json.loads(subprocess.check_output(["node", str(path), "--fixture"], timeout=60))
    clean, restored = (observed(source[key]) for key in ("histories", "restored"))
    assert torch.equal(clean, restored)
    assert all(a[0]["revision"] != b[0]["revision"] for a, b in zip(source["histories"], source["restored"], strict=True))
    bits = (clean.reshape(16, 4) == 1).to(torch.int64)
    assert (bits * torch.tensor([1, 2, 4, 8])).sum(dim=1).tolist() == list(range(16))
    dirty = clean.clone()
    dirty[:, 0, 0] *= -1
    return bits.tolist(), (clean - clean.flip(2))[:, :, 0] / 2, torch.cat((clean, dirty, restored))


def phase(train, contrasts):
    pattern, query, target = train.T
    votes = contrasts[pattern].prod(dim=1) * (2 * target - 1)
    correlations = torch.stack([votes[query == q].sum() for q in range(3)])
    signs = correlations.sign()
    assert (signs.abs() == 1).all()
    return torch.cat((signs, signs.prod().reshape(1)))


def memory(contrasts, sign, signed):
    product = contrasts.prod(dim=1)
    values = torch.zeros(len(contrasts), 64)
    values[:, :3] = 4 * sign[:, None] * torch.column_stack((contrasts, product if signed else product.abs()))
    assert torch.allclose(values.norm(dim=1).double(), 4 * (contrasts.square().sum(dim=1) + product.square()).sqrt())
    return values


def calibrated(odds, mapping):
    p = (torch.tensor(odds, dtype=torch.float64) * mapping["scale"] + mapping["bias"]).sigmoid()
    assert torch.isfinite(p).all() and mapping["scale"] > 0
    return torch.column_stack((1 - p, p))


def score(patterns, states, signs, outputs):
    contrasts = (states - states.flip(2))[:, :, 0] / 2
    forecasts = {}
    for arm in ("signed", "magnitude", "direct", "frozen"):
        out = outputs[arm]
        if arm == "direct":
            odds = (signs[HELD] * contrasts.prod(dim=1)).tolist()
        elif arm == "frozen":
            odds = [out["odds"]] * 48
        else:
            odds = out["odds"]
            assert len(odds) == len(out["answer_mass"]) == 48
            assert all(0 <= p <= 1 for p in out["answer_mass"])
        parts = calibrated(odds, out["calibration"]).split(16)
        error = (parts[0] - parts[2]).abs().max().item()
        assert error <= 1e-6
        forecasts[arm] = (parts, error)

    metrics = []
    for noise in (RATES, tuple(x + 1 for x in RATES)):
        weights, oracle = exact_distribution(HELD, MASK, noise, patterns)
        row = {"noiseSixteenths": list(noise), "bayes": oracle}
        for arm, (parts, error) in forecasts.items():
            row[arm] = dict(zip(("clean", "dirty", "restored"), (brier(p, weights) - 3e-8 for p in parts), strict=True))
            row[arm]["maxRepairError"] = error
            if arm in ("signed", "magnitude"):
                row[arm]["answerMass"] = (torch.tensor(outputs[arm]["answer_mass"][:16], dtype=torch.float64)
                                          * weights.sum(dim=1)).sum().item()
        metrics.append(row)
    keep = all(row["magnitude"]["clean"] - row["signed"]["clean"] >= 0.05 and
               row["signed"]["clean"] - row["direct"]["clean"] <= 0.02 and
               row["signed"]["dirty"] - row["signed"]["restored"] >= 0.05 for row in metrics)
    return {"keep": keep, "splits": metrics}


def train_adapters(train, calibration, contrasts, states, signs):
    from qwen_bridge import MODEL, REVISION, fit_affine, fit_memory_bridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(300)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    prefix = tokens(PROMPT)
    answer = [tokens(text) for text in (" no", " yes")]
    assert all(t.shape == (1, 1) for t in answer) and answer[0].item() != answer[1].item()
    ids = [t.item() for t in answer]

    def predict(bridge, vectors):
        odds, mass = [], []
        with torch.no_grad():
            for batch in vectors.split(8):
                logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch).double()
                selected = logits[:, ids]
                odds.extend((selected[:, 1] - selected[:, 0]).tolist())
                mass.extend((selected.logsumexp(dim=1) - logits.logsumexp(dim=1)).exp().tolist())
        return odds, mass

    tp, tq, ty = train.T
    cp, cq, cy = calibration.T
    outputs = {"direct": {"calibration": fit_affine((signs[cq] * contrasts[cp].prod(dim=1)).tolist(), cy.tolist())}}
    with torch.no_grad():
        raw = model(prefix, use_cache=False, logits_to_keep=1).logits[0, -1].double()
        off = raw[ids]
        outputs["frozen"] = {"odds": (off[1] - off[0]).item(), "calibration": {"scale": 1.0, "bias": 0.0},
                             "answer_mass": (off.logsumexp(dim=0) - raw.logsumexp(dim=0)).exp().item()}

    eval_contrasts = (states - states.flip(2))[:, :, 0] / 2
    for arm in ("signed", "magnitude"):
        signed = arm == "signed"
        bridge, fit = fit_memory_bridge(model, prefix, ids, memory(contrasts[tp], signs[tq], signed), ty, batch_size=6)
        cal, _ = predict(bridge, memory(contrasts[cp], signs[cq], signed))
        odds, mass = predict(bridge, memory(eval_contrasts, signs[HELD].expand(48), signed))
        outputs[arm] = {"odds": odds, "answer_mass": mass, "calibration": fit_affine(cal, cy.tolist()), "fit": fit,
                        "calibrationForwards": 15, "evaluationForwards": 6}
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert monotonic() - started <= 300
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "promptTokens": prefix.shape[1], "answerTokens": ids,
            "pytorch": torch.__version__, "outputs": outputs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_hash = episodes("train")
    calibration, calibration_hash = episodes("calibration")
    patterns, contrasts, states = fixture()
    signs = phase(train, contrasts)
    data = {"run": "096", "prompt": PROMPT, "trainDigest": train_hash, "calibrationDigest": calibration_hash,
            "phase": signs.tolist()}
    if args.verify:
        report = json.loads(args.verify.read_text())
        assert all(report[key] == value for key, value in data.items())
        computed = score(patterns, states, signs, report["outputs"])
        assert computed["keep"] == report["scores"]["keep"]
        for actual, expected in zip(computed["splits"], report["scores"]["splits"], strict=True):
            assert actual["noiseSixteenths"] == expected["noiseSixteenths"]
            assert math.isclose(actual["bayes"], expected["bayes"], abs_tol=1e-9)
            for arm in ("signed", "magnitude", "direct", "frozen"):
                assert all(math.isclose(value, expected[arm][key], abs_tol=1e-9) for key, value in actual[arm].items())
        return

    report = train_adapters(train, calibration, contrasts, states, signs)
    print(json.dumps({**data, **report, "scores": score(patterns, states, signs, report["outputs"])}, indent=2))


if __name__ == "__main__":
    main()
