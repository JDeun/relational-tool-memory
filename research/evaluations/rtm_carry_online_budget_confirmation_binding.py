"""R5458–5462. Validate Qwen and transfer both frozen order-sensitive readers."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_transfer as binding
import rtm_carry_online_budget_confirmation_export as export
import torch

pred = export.pred
ROOT = pred.ROOT
QWEN = ROOT / "rtm-autoresearch-5458-confirmation-binding.npz"
INPUTS = tuple(
    ROOT / f"rtm-autoresearch-{n}-confirmation-input.npz" for n in (5459, 5461)
)
RESULTS = tuple(
    ROOT / f"rtm-autoresearch-{n}-confirmation-gemma.npz" for n in (5460, 5462)
)


def versions(i):
    _, doc, _, x = export.load(i)
    return np.stack(binding.original.versions(x)), doc["scores"][:2, :, :2]


def sources():
    return np.asarray(
        [
            [
                pred.sha(file)
                for file in (pred.inputs.path(i), pred.crossed(i), pred.output(i))
            ]
            for i in range(4)
        ]
    )


def validate(i, archive):
    np.testing.assert_array_equal(archive["sources"], sources())
    with patch.multiple(
        binding, versions=versions, LOCK=pred.inputs.panels.domains.REG
    ):
        return binding.validate_qwen(i, archive)


def qwen(path):
    if QWEN.exists():
        raise FileExistsError(QWEN)
    doc = {"sources": sources(), "archive": np.array(pred.inputs.panels.domains.REG)}
    reader = pred.model.net.Reader(path)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    with patch.object(binding, "versions", versions):
        for i in range(4):
            doc.update(binding.panel(reader, i))
    assert torch.equal(reader.base.net.ordinary(), before)
    doc["ordinary"] = np.array([6, 0])
    for i in range(4):
        validate(i, doc)
    pred.model.save(QWEN, doc)


def build():
    locks = pred.locks()
    panels = [versions(i)[0] for i in range(4)]
    result = []
    for j in range(2):
        weights = []
        for seed, key in zip(pred.dual.train.SEEDS, locks[j], strict=True):
            path = pred.MODELS[j].output(seed)
            assert pred.sha(path) == key
            with np.load(path) as z:
                weights.append(z["w_internal"])
        data, ix = binding.combine(panels, np.stack(weights), locks[j])
        assert data["w"].shape == (5, 2, 8, 8)
        if j:
            np.testing.assert_array_equal(data["x"], result[0]["x"])
            assert (data["w"] != result[0]["w"]).any(axis=(1, 2, 3)).all()
        result.append(data)
    return result, ix


def check_input(path, data):
    with np.load(path) as z:
        assert set(z.files) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(z[k], v)


def write():
    rows, _ = build()
    for path, data in zip(INPUTS, rows, strict=True):
        if not path.exists():
            pred.model.save(path, data)
        check_input(path, data)
        print(path.name, len(data["x"]), pred.sha(path), flush=True)


def verify(folder=ROOT):
    rows, ix = build()
    gemma = []
    for j, data in enumerate(rows):
        path = folder / RESULTS[j].name
        check_input(INPUTS[j], data)
        port = export.port
        with (
            patch.dict(
                port.port.FILES,
                {export.MODEL: path.stem.removeprefix("rtm-autoresearch-")},
            ),
            patch.object(port, "INPUT", pred.sha(INPUTS[j])),
        ):
            scores, meta = port.read(export.MODEL, data, folder)
        with np.load(path) as z:
            all_scores = z["scores"][..., pred.dual.SLOTS]
        assert not all_scores[:, 1].any()
        np.testing.assert_array_equal(scores, all_scores)
        gemma.append(
            [np.stack([all_scores[:, :, v] for v in indices]) for indices in ix]
        )
        print(path.name, meta, flush=True)
    baseline, _ = export.verify(folder / export.RESULT.name)
    for i, reference in enumerate(baseline):
        np.testing.assert_allclose(gemma[0][i][0], reference, atol=1e-8, rtol=0)
    return gemma


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--export", action="store_true")
    group.add_argument("--model", type=Path)
    group.add_argument("--verify", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4 if args.model else 1)
    if args.model:
        qwen(args.model)
    elif args.export:
        write()
    else:
        verify(args.verify)
