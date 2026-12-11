import argparse
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
import signal
import tarfile
from hashlib import sha256
from time import monotonic
import zipfile

from archive_triple_forecast import TOOLS, canonical


FIELDS = ("alpha", "beta", "gamma")
PAIRS = tuple(combinations(range(3), 2))
LETTERS = "ABC"


def digest_probe(tool, bits, select_field):
    data = canonical({"fields": bits, "digest": sha256(b"0").hexdigest()})
    stream = BytesIO()
    if tool == "zip":
        with zipfile.ZipFile(stream, "w") as output:
            output.writestr(zipfile.ZipInfo("entry.json"), data)
        with zipfile.ZipFile(stream) as input_file:
            record = json.loads(input_file.read("entry.json"))
    else:
        info = tarfile.TarInfo("entry.json")
        info.size = len(data)
        with tarfile.open(fileobj=stream, mode="w") as output:
            output.addfile(info, BytesIO(data))
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as input_file:
            record = json.loads(input_file.extractfile("entry.json").read())
    value = int(select_field(record["fields"]))
    return int(sha256(str(value).encode()).hexdigest() != record["digest"])


def inspect(tool, bits, hidden):
    return digest_probe(tool, bits, lambda values: values[hidden])


def observations(tool, noise, hidden):
    rows = []
    for linked, independent in product((0, 1), repeat=2):
        bits = tuple(independent if i == noise else linked for i in range(3))
        rows.append((*bits, inspect(tool, bits, hidden)))
    return rows


def rotated(values, offset):
    return values[offset:] + values[:offset]


def options(values):
    return "\n".join(f"{letter}. {value}" for letter, value in zip(LETTERS, values, strict=True))


def experiment(choose):
    cases = []
    for tool, noise, repeat in product(TOOLS, range(3), range(2)):
        relevant = tuple(i for i in range(3) if i != noise)
        tables = [observations(tool, noise, hidden) for hidden in relevant]
        assert tables[0] == tables[1]
        rows = tables[0]
        table = "alpha beta gamma failure\n" + "\n".join(" ".join(map(str, row)) for row in rows)
        pairs = rotated(PAIRS, (2 * noise + repeat + TOOLS.index(tool)) % 3)
        pair_prompt = (f"Below are observations from an archive check (0 or 1).\n{table}\n"
                       "Which two fields each agree with the failure column in every row?\n"
                       f"{options([' and '.join(FIELDS[i] for i in pair) for pair in pairs])}\nAnswer:")
        cases.append((tool, relevant, rows, repeat, pairs, pair_prompt))
    pair_answers = choose([row[-1] for row in cases], "pairChoices")
    probes, chosen_pairs, probe_prompts = [], [], []
    for case, answer in zip(cases, pair_answers, strict=True):
        tool, relevant, rows, repeat, pairs, _ = case
        pair = pairs[answer]
        order = rotated(tuple(range(3)), (sum(relevant) + repeat + TOOLS.index(tool)) % 3)
        candidates = " or ".join(FIELDS[i] for i in pair)
        prompt = (f"Two competing explanations: failure equals {candidates}. All three fields currently equal 0.\n"
                  "Which single field could you set to 1, keeping the other fields at 0, to make the two explanations "
                  f"predict different outcomes? Pick one field.\n{options([FIELDS[i] for i in order])}\nAnswer:")
        probes.append(order)
        chosen_pairs.append(pair)
        probe_prompts.append(prompt)
    probe_answers = choose(probe_prompts, "probeChoices")
    results = []
    for case, pair, order, answer in zip(cases, chosen_pairs, probes, probe_answers, strict=True):
        tool, relevant, rows, repeat, _, _ = case
        chosen = order[answer]
        bits = tuple(int(i == chosen) for i in range(3))
        supported = tuple(i for i in pair if all(row[i] == row[-1] for row in rows))
        oracle = tuple(i for i in range(3) if all(row[i] == row[-1] for row in rows))
        assert oracle == relevant
        for hidden in relevant:
            result = inspect(tool, bits, hidden)
            if len(supported) == 2:
                survivor = [i for i in supported if bits[i] == result]
                wrong_record = [i for i in supported if bits[i] == 1 - result]
                reread = inspect(tool, bits, hidden)
                restored = [i for i in supported if bits[i] == reread]
                assert restored == survivor and wrong_record != survivor
            else:
                survivor = []
                reread = inspect(tool, bits, hidden)
            assert reread == result
            assert inspect(tool, tuple(int(i == oracle[0]) for i in range(3)), hidden) == int(oracle[0] == hidden)
            results.append({"tool": tool, "repeat": repeat, "selected": list(pair), "relevant": list(relevant), "tested": chosen,
                            "hidden": hidden, "outcome": result, "remaining": survivor})
    pairs_ok = sum(x["selected"] == x["relevant"] for x in results)
    identified = sum(x["remaining"] == [x["hidden"]] for x in results)
    return {"cases": results, "relationSelection": pairs_ok, "identified": identified, "keep": min(pairs_ok, identified) >= 18,
            "observationalTieBreak": 12, "uniformPairAndProbeExpected": 24 * 2 / 9, "tableRule": 24,
            "abstained": sum(len(x["remaining"]) != 1 for x in results)}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.checkpoint:
        import torch
        from qwen35_checkpoint import MODEL, REVISION, load_checkpoint
        from qwen_physical_lora import encode, logits

        started = monotonic()
        signal.alarm(120)
        torch.set_num_threads(4)
        model, tokenizer = load_checkpoint(args.checkpoint)
        tokenizer.padding_side = "left"
        ids = [tokenizer(" " + letter, add_special_tokens=False).input_ids for letter in LETTERS]
        assert all(len(row) == 1 for row in ids) and len({row[0] for row in ids}) == 3
        columns = [row[0] for row in ids]
        choices = {}

        @torch.inference_mode()
        def choose(prompts, name):
            unique = list(dict.fromkeys(prompts))
            answers = {}
            for start in range(0, len(unique), 6):
                chunk = unique[start:start + 6]
                raw = logits(model, encode(tokenizer, chunk))[:, columns]
                assert torch.isfinite(raw).all()
                answers.update(zip(chunk, raw.tolist(), strict=True))
            choices[name] = [answers[text] for text in prompts]
            return select(choices[name])

        scores = experiment(choose)
        signal.alarm(0)
        report = {"run": "179", "model": MODEL, "revision": REVISION, "seconds": monotonic() - started,
                  "choices": choices, "scores": scores}
        assert 0 < report["seconds"] <= 120
        print(json.dumps(report, indent=2))
    else:
        report = json.loads(args.verify.read_bytes())
        assert report["run"] == "179" and 0 < report["seconds"] <= 120
        assert experiment(lambda prompts, name: select(report["choices"][name])) == report["scores"]


def select(values):
    assert len(values) == 12 and all(len(row) == 3 for row in values)
    return [max(range(3), key=row.__getitem__) for row in values]


if __name__ == "__main__":
    main()
