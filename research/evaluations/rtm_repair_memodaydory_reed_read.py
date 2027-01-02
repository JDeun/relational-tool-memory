"""REED: CPU Dory clause features and training-only intervention readouts."""

from pathlib import Path

import numpy as np

NAMES = ("embed", "layer0", "layer2", "layer4", "layer5", "lexical")
TASKS = ("position", "front", "back", "merged", "chosen")


def _batch(net, tokenizer, rows):
    import torch

    ids, spans, bag = [], [], []
    for parts in rows:
        if len(parts) != 3:
            raise ValueError("Need marker and two clauses")
        marker, front, back = [
            tokenizer.encode(s, add_special_tokens=False).ids for s in parts
        ]
        if not marker or not front or not back:
            raise ValueError("Empty segment")
        a = 1 + len(marker)
        b = a + len(front)
        c = b + len(back)
        ids.append(torch.tensor([1] + marker + front + back))
        spans.append(((a, b), (b, c), (a, c)))
        bag.append(
            [
                np.bincount(np.asarray(xs) % 1024, minlength=1024)
                for xs in (front, back, front + back)
            ]
        )
    batch = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
    h = net.w["model.embed_tokens.weight"][batch]
    text = []
    for j in range(-1, 6):
        if j >= 0:
            h = net.layer(h, j)
        if j in (-1, 0, 2, 4, 5):
            chunks = [
                torch.cat((row[start:end].mean(0), row[end - 1]))
                for row, bounds in zip(h, spans, strict=True)
                for start, end in bounds
            ]
            text.append(torch.stack(chunks).reshape(len(rows), 3, -1))
    features = torch.stack(text, 1)
    if not torch.isfinite(features).all():
        raise ArithmeticError("Nonfinite Dory readout")
    return (
        features.numpy(),
        np.asarray(bag, dtype=np.float32),
        np.asarray([len(x) for x in ids]),
    )


def capture(checkpoint: Path, prompts: list) -> dict:
    import torch
    from rtm_repair_memodaydory_duet_capture import load_native
    from tokenizers import Tokenizer

    if len(prompts) != 128:
        raise ValueError("Expected 128 segmented prompts")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    net = load_native(checkpoint, prefill=True)
    batches = []
    with torch.inference_mode():
        for i in range(16):
            batches.append(_batch(net, tokenizer, prompts[i * 8 : (i + 1) * 8]))
            print("completed batch", i, flush=True)
    text, bag, lengths = (np.concatenate(parts) for parts in zip(*batches, strict=True))
    if text.shape != (128, 5, 3, 6144):
        raise ValueError("Unexpected hidden width")
    return {"text": text, "bag": bag, "lengths": lengths}


def _labels(train, n):
    roles = np.asarray(train["roles"])
    calls = np.asarray(train["calls"])
    if roles.shape != (n,) or calls.shape != (n, 2, 3):
        raise ValueError("Wrong training layout")
    if not np.isin(roles, (0, 1)).all() or not np.isin(calls, (0, 1)).all():
        raise ValueError("Expected binary training evidence")
    effects = calls[:, :, 1:] != calls[:, :, :1]
    if not (effects.sum(-1) == 1).all():
        raise ValueError("Expected one effective intervention per epoch")
    change = effects[:, 0, 0] != effects[:, 1, 0]
    return np.stack((roles, change)).astype(np.float64) * 2 - 1


def _probe(features, labels):
    x = np.asarray(features, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all():
        raise ArithmeticError("Invalid features")
    x = x / np.where(norm > 0, norm, 1)
    n = labels.shape[1]
    position = (x[:, 1] - x[:, 0]) / 2
    source = x[np.arange(n), (labels[0] > 0).astype(int)]
    merged = x[:, 2]

    def solve(values, target):
        return np.linalg.solve(values @ values.T + 0.1 * np.eye(n), target)

    alpha = np.stack(
        (
            solve(position[:n], labels[0]),
            solve(source, labels[1]),
            solve(merged[:n], labels[1]),
        )
    )
    pos = (position[n:] @ position[:n].T) @ alpha[0]
    front, back = [(x[n:, j] @ source.T) @ alpha[1] for j in (0, 1)]
    both = (merged[n:] @ merged[:n].T) @ alpha[2]
    chosen = np.where(pos > 0, back, front)
    return alpha, np.stack((pos, front, back, both, chosen))


def fit(cache, train):
    text, bag = cache["text"], cache["bag"]
    if text.shape != (128, 5, 3, 6144) or bag.shape != (128, 3, 1024):
        raise ValueError("Unexpected feature layout")
    labels = _labels(train, 64)
    data = [_probe(text[:, j], labels) for j in range(5)]
    data.append(_probe(bag, labels))
    alpha, scores = (np.stack(parts) for parts in zip(*data, strict=True))
    if not np.isfinite(scores).all() or not np.isfinite(alpha).all():
        raise ArithmeticError("Invalid model")
    predictions = {
        name: {
            task: "".join("1" if bit else "0" for bit in row > 0)
            for task, row in zip(TASKS, arm, strict=True)
        }
        for name, arm in zip(NAMES, scores, strict=True)
    }
    return predictions, {"alpha": alpha, "scores": scores, "trainLabels": labels}
