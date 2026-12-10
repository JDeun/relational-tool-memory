import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import signal
from time import monotonic
import zlib

import torch

from qwen_channel_interaction import HELD, MASK, PROMPT, calibrated, episodes, fixture, memory, phase
from two_mode_factorized import verify_or_print
from two_mode_query_completion import expected_bits


TOOLS = {"compression": (1, 2, 1), "csv": (2, 3, 2)}
WRAPPERS = (15, 31)
DELIMITERS = (",", ";")


def decoder_job(tool, encoding, payload):
    if tool == "compression":
        compressor = zlib.compressobj(wbits=WRAPPERS[encoding])
        compressed = compressor.compress(payload) + compressor.flush()

        def failed(option):
            try:
                return int(zlib.decompress(compressed, wbits=WRAPPERS[option]) != payload)
            except zlib.error:
                return 1

    else:
        expected = [[payload.hex(), payload[::-1].hex()]]
        data = io.StringIO(newline="")
        csv.writer(data, delimiter=DELIMITERS[encoding], lineterminator="\n").writerows(expected)
        source = data.getvalue()

        def failed(option):
            return int(list(csv.reader(io.StringIO(source, newline=""), delimiter=DELIMITERS[option])) != expected)

    return failed


def physical_rows(tool, rates, domain="rtm/two-mode/097", *, episode_count=256):
    if len(rates) == 3:
        directional_rates = [rates[0], rates[0], rates[1], rates[1], rates[2]]
    else:
        directional_rates = rates
    assert len(directional_rates) == 5
    rows, calls = [], 0

    def read(decode, option):
        nonlocal calls
        calls += 1
        return decode(option)

    for i in range(episode_count):
        draw = hashlib.sha256(f"{domain}/{tool}/{i}".encode()).digest()
        hidden = (draw[0] & 1) | ((draw[1] & 1) << 1)
        support, target = expected_bits(hidden, HELD, HELD, MASK)
        noisy = [int(draw[2 + j] < rate * 16) for j, rate in enumerate(directional_rates)]
        # The fixture chooses formats, but only decoder results enter the observation record.
        decoders = [decoder_job(tool, value ^ (j % 2), draw[7:] + bytes([j])) for j, value in enumerate(support)]
        observed = [read(decode, (j % 2) ^ noisy[j]) for j, decode in enumerate(decoders)]
        query = decoder_job(tool, hidden.bit_count() & 1, draw[7:] + b"\x04")
        outcome = read(query, ((HELD & MASK).bit_count() & 1) ^ noisy[4])
        repaired_bit = read(decoders[0], noisy[0])
        assert observed == [bit ^ noisy[j] for j, bit in enumerate(support)] and outcome == target ^ noisy[4]
        assert repaired_bit == observed[0]
        pattern = sum(value << j for j, value in enumerate(observed))
        repaired = (pattern & ~1) | repaired_bit
        rows.append([pattern, pattern ^ 1, repaired, outcome])  # Clean, erroneous record, and re-read revision.

    assert calls == 6 * episode_count
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    return torch.tensor(rows), {"digest": digest, "calls": calls, "episodes": len(rows), "noiseSixteenths": list(rates)}


def text_prompt(values):
    first, second, interaction = (int(x) for x in values)
    return (f"Channel 0 contrast {first:+d}. Channel 1 contrast {second:+d}. Signed interaction {interaction:+d}. "
            f"A negative interaction supports success, a positive interaction supports failure, and zero is inconclusive. {PROMPT}")


def fit_readouts(model, tokenizer, train, calibration, contrasts, signs, text_renderers, *, layer_path=None):
    from qwen_bridge import LAYER_PATH, fit_affine, fit_memory_bridge

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    prefix = tokens(PROMPT)
    ids = [tokens(answer).item() for answer in (" no", " yes")]
    assert ids[0] != ids[1]

    def evaluate(inputs, bridge=None, vectors=None):
        outputs = [None] * len(inputs)
        calls = 0
        for length in sorted({x.shape[1] for x in inputs}):
            matching = [i for i, x in enumerate(inputs) if x.shape[1] == length]
            for at in range(0, len(matching), 8):
                indexes = matching[at:at + 8]
                batch = torch.cat([inputs[i] for i in indexes])
                with torch.no_grad():
                    if bridge is None:
                        logits = model(batch, use_cache=False, logits_to_keep=1).logits[:, -1].double()
                    else:
                        logits = bridge.logits(model, batch, vectors[indexes]).double()
                    chosen = logits[:, ids]
                    odds = chosen[:, 1] - chosen[:, 0]
                    mass = (chosen.logsumexp(dim=1) - logits.logsumexp(dim=1)).exp()
                calls += 1
                for i, score, probability in zip(indexes, odds.tolist(), mass.tolist(), strict=True):
                    outputs[i] = (score, probability, length)
        return outputs, calls

    tp, tq, ty = train.T
    cp, cq, cy = calibration.T
    bridge, fit = fit_memory_bridge(model, prefix, ids, memory(contrasts[tp], signs[tq], True), ty, batch_size=6,
                                    layer_path=layer_path or LAYER_PATH)
    cal_vectors = memory(contrasts.repeat(2, 1), torch.tensor([-1., 1.]).repeat_interleave(16), True)
    test_vectors = memory(contrasts, signs[HELD].expand(16), True)
    cal_indexes = cp + (signs[cq] == 1) * 16
    options = {"adapter": ([prefix] * len(cal_vectors), [prefix] * len(test_vectors), bridge, cal_vectors, test_vectors)}
    for name, render in text_renderers.items():
        options[name] = ([tokens(render(row)) for row in cal_vectors[:, :3] / 4],
                         [tokens(render(row)) for row in test_vectors[:, :3] / 4], None, None, None)
    readouts = {}
    for arm, (cal_inputs, tested, active, cal_state, test_state) in options.items():
        raw, calibration_calls = evaluate(cal_inputs, active, cal_state)
        mapping = fit_affine([raw[i][0] for i in cal_indexes.tolist()], cy.tolist())
        clean, clean_calls = evaluate(tested, active, test_state)
        restored, restored_calls = evaluate(tested, active, test_state)
        assert clean_calls + restored_calls <= 32
        readouts[arm] = {"calibration": mapping, "clean": clean, "restored": restored,
                         "calibrationForwards": calibration_calls, "evaluationForwards": clean_calls + restored_calls}
    direct_map = fit_affine((signs[cq] * contrasts[cp].prod(dim=1)).tolist(), cy.tolist())
    readouts["direct"] = {"calibration": direct_map}
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    return fit, readouts, bridge, prefix, ids


def inference_record(train, calibration, contrasts, signs):
    from qwen_bridge import MODEL, REVISION, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(300)
    fit, readouts, _, _, _ = fit_readouts(model, tokenizer, train, calibration, contrasts, signs, {"text": text_prompt})
    assert monotonic() - started <= 300
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "pytorch": torch.__version__, "adapterFit": fit, "readouts": readouts}


def physical_metrics(cases, contrasts, signs, readouts, bootstrap_seed=9701):
    p = {}
    for arm in ("adapter", "text", "direct"):
        item = readouts[arm]
        if arm == "direct":
            clean = restored = (signs[HELD] * contrasts.prod(dim=1)).tolist()
        else:
            clean, restored = ([row[0] for row in item[state]] for state in ("clean", "restored"))
        p[arm] = tuple(calibrated(odds, item["calibration"])[:, 1] for odds in (clean, restored))

    results = []
    for i, (tool, (rows, fixture_data)) in enumerate(cases.items()):
        clean, dirty, restored, target = rows.T
        rates = {}
        errors = {}
        for arm, (before, after) in p.items():
            fields = (before[clean], before[dirty], after[restored])
            losses = [2 * (state - target).square() for state in fields]
            errors[arm] = losses[0]
            rates[arm] = dict(zip(("clean", "dirty", "restored"), (value.mean().item() for value in losses), strict=True))
            rates[arm]["repairError"] = (fields[0] - fields[2]).abs().max().item()
            if arm != "direct":
                entries = torch.tensor(readouts[arm]["clean"], dtype=torch.float64)[clean]
                assert ((entries[:, 1] >= 0) & (entries[:, 1] <= 1)).all() and (entries[:, 2] > 0).all()
                rates[arm]["answerMass"], rates[arm]["tokens"] = entries[:, 1:].mean(dim=0).tolist()

        rng = random.Random(bootstrap_seed + i)
        indices = torch.tensor([rng.choices(range(len(rows)), k=len(rows)) for _ in range(2000)])
        upper = {}
        for arm in ("text", "direct"):
            difference = errors["adapter"] - errors[arm]
            upper[arm] = difference[indices].mean(dim=1).kthvalue(1900).values.item()
        candidate = rates["adapter"]
        reduction = 1 - candidate["tokens"] / rates["text"]["tokens"]
        keep = (max(upper.values()) <= 0.02 and reduction >= 0.25 and candidate["repairError"] <= 1e-6
                and candidate["dirty"] - candidate["restored"] >= 0.05)
        results.append({"tool": tool, **fixture_data, "metrics": rates, "upperBrierDifference": upper,
                        "inputTokenReduction": reduction, "keep": keep})
    return {"keep": all(row["keep"] for row in results), "tools": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_digest = episodes("train")
    calibration, cal_digest = episodes("calibration")
    _, contrasts, _ = fixture()
    signs = phase(train, contrasts)
    data = {"run": "097", "trainDigest": train_digest, "calibrationDigest": cal_digest, "phase": signs.tolist()}
    cases = {tool: physical_rows(tool, rates) for tool, rates in TOOLS.items()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **inference_record(train, calibration, contrasts, signs)}
    verify_or_print({**record, "scores": physical_metrics(cases, contrasts, signs, record["readouts"])}, args.verify)


if __name__ == "__main__":
    main()
