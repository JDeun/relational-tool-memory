"""In-memory checks for the unlabeled Dory gradient worker."""

import hashlib
import os
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import rtm_repair_memodaydory_mistake_trainrun as worker
    import rtm_repair_memodaydory_train as train
    from test_repair_memodaydory_compact import toy


def archive(**arrays):
    stream = BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


@unittest.skipIf(torch is None, "requires torch")
class MistakeTrainRun(unittest.TestCase):
    def test_one_forward_with_original_endpoint_norms(self):
        cfg, weights, _ = toy(torch.float32)
        net = worker.core.Dory(cfg, weights)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 3, 5, 6, 0]])
        marks = torch.tensor([[5, 1, 2], [4, 2, 1]])
        with patch.object(worker.core, "YN", (4, 15)):
            reference = train.gradients(net, ids, marks, 1)
            x = net.encode(ids)
            norms = np.linalg.norm(x[[0, 1], [5, 4]].numpy(), axis=1)
            with (
                patch.object(net, "encode", wraps=net.encode) as encode,
                patch.object(net, "finish", wraps=net.finish) as finish,
            ):
                result = worker.gradients(net, ids, marks)
                encode.assert_called_once()
                finish.assert_called_once()
        for name, expected in zip(
            ("x", "z", "pre", "late", "base"), reference, strict=True
        ):
            np.testing.assert_array_equal(result[name], expected, strict=True)
        np.testing.assert_allclose(result["norm"], norms, rtol=1e-6)

    def test_cpu_and_new_destination_required(self):
        with (
            patch.object(Path, "iterdir", return_value=[Path("part-0.npz")]),
            patch.object(Path, "read_bytes") as read,
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
        ):
            with self.assertRaises(RuntimeError):
                worker.main(Path("toy"), Path("out"), "")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            with self.assertRaises(FileExistsError):
                worker.main(Path("toy"), Path("out"), "")
            read.assert_not_called()

    def test_rejects_labels_and_changed_or_malformed_text(self):
        text = np.full((32, 3), "example")
        source = archive(text=text)
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            patch.object(Path, "iterdir", return_value=[]),
            patch.object(Path, "read_bytes") as read,
            patch.object(worker, "pack") as pack,
            patch.object(worker.core.Dory, "load") as load,
        ):
            for data in (
                source,
                archive(text=text, y=np.zeros(64)),
                archive(text=text[:8]),
            ):
                read.return_value = data
                digest = (
                    "0" * 64 if data is source else hashlib.sha256(data).hexdigest()
                )
                with self.assertRaises(ValueError):
                    worker.main(Path("toy"), Path("out"), digest)
            pack.assert_not_called()
            load.assert_not_called()

    def test_trim_batches_without_reordering(self):
        data = archive(text=np.full((32, 3), "example"))
        digest = hashlib.sha256(data).hexdigest()
        ids = torch.arange(64 * 12).reshape(8, 8, 12)
        marks = torch.ones(8, 8, 3, dtype=torch.long)
        marks[..., 0] = torch.arange(64).reshape(8, 8) % 7 + 3
        marks[..., 2] = 2
        ctx = Mock()
        ctx.Process.return_value.exitcode = 0
        part = {k: np.ones(4, np.float32) for k in worker.FIELDS}
        part.update(ns=np.int64(1), peak=3, baseline=2)
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            patch.object(Path, "iterdir", return_value=[]),
            patch.object(Path, "read_bytes", return_value=data),
            patch.object(worker, "pack", return_value=(ids, marks)),
            patch.object(torch, "set_num_threads"),
            patch.object(worker.core.Dory, "load") as load,
            patch.object(worker.mp, "get_context", return_value=ctx),
            patch.object(worker, "_read", return_value=part),
            patch.object(worker.io, "save") as save,
            patch("builtins.print"),
        ):
            worker.main(Path("toy"), Path("out"), digest)
        load.assert_called_once_with(Path("toy"), device="cpu")
        self.assertEqual(ctx.Process.call_count, 16)
        for i, call in enumerate(ctx.Process.call_args_list):
            _, tokens, loc, file = call.kwargs["args"]
            expected = marks.reshape(16, 4, 3)[i]
            width = int(expected[:, 0].max()) + 1
            self.assertTrue(torch.equal(loc, expected))
            self.assertTrue(torch.equal(tokens, ids.reshape(16, 4, 12)[i, :, :width]))
            self.assertEqual(file.name, f"part-{i}.npz")
        _, meta, raw = save.call_args.args
        self.assertEqual(meta["source"], digest)
        np.testing.assert_array_equal(raw["lengths"], marks[..., 0].numpy().ravel() + 1)
        self.assertEqual(raw["base"].shape, (64,))
        self.assertEqual(raw["ns"].shape, (16,))
