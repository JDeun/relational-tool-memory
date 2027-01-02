"""R8087–89. Restore trained CPU adapters and match the frozen policy archive."""

import unittest

import numpy as np
import rtm_repair_memotopic_data as data
import torch
from rtm_prefix_locks import PINS
from rtm_repair_memoquotaseed_run import fingerprint
from rtm_repair_memotopic_direct import predict
from rtm_repair_memotopic_layer import Memory
from test_repair_memofield_results import get


def _memory(width):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(data.SEED)
        return Memory(width).eval()


def _load(net, raw, prefix):
    state = {
        name.removeprefix(prefix): torch.from_numpy(value)
        for name, value in raw.items()
        if name.startswith(prefix)
    }
    net.load_state_dict(state, strict=True)
    for name, tensor in net.state_dict().items():
        torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite checkpoint")
    return sum(p.numel() for p in net.parameters())


def _features(raw):
    diff = raw["sim"][:, 0] - raw["sim"][:, 1]
    scale = np.maximum(np.sqrt(np.mean(diff[:256] ** 2, axis=0)), 1e-6)
    np.testing.assert_allclose(raw["scale"], scale, rtol=1e-6, atol=0)
    signed = 2 * raw["keys"].astype(np.float32) - 1
    return torch.from_numpy(np.column_stack((signed, diff / scale)).astype(np.float32))


@torch.no_grad()
def _check_relation(net, x):
    # The tanh score is equivalent to mixing the two signs with a logistic
    # probability at twice the routing margin.
    agreement = x[:, 4:8].reshape(-1, 2, 2).prod(2)
    prob = torch.sigmoid(2 * (x[:, 8:].double() * net.router.double()).sum(1))
    expected = prob * agreement[:, 0] + (1 - prob) * agreement[:, 1]
    relation = net.relation(x)
    torch.testing.assert_close(relation, expected.float(), atol=2e-6, rtol=0)
    swapped = x.clone()
    swapped[:, 4:8] = x[:, [6, 7, 4, 5]]
    swapped[:, 8:] *= -1
    torch.testing.assert_close(net.relation(swapped), relation, atol=1e-6, rtol=0)
    # Cover both regions without materializing all full-width writes at once.
    sample = x[::16]
    writes = net(sample)
    torch.testing.assert_close(net(swapped[::16]), writes, atol=1e-6, rtol=0)
    if not torch.isfinite(writes).all():
        raise ValueError("Nonfinite writes")


@unittest.skipUnless(8089 in PINS, "Awaiting the frozen R8089 policy")
class TopicResults(unittest.TestCase):
    def test_strict_cpu_restore_and_relation(self):
        for n in (8087, 8088):
            raw = get(n)
            np.testing.assert_array_equal(raw["initial"][0], raw["initial"][1])
            width = raw["slot_write.0.weight"].shape[0]
            x = _features(raw)
            swap = torch.arange(len(x)) ^ 2
            counts = []
            for j, arm in enumerate(("slot", "external")):
                net = _memory(width)
                counts.append(_load(net, raw, arm + "_"))
                self.assertFalse(np.array_equal(fingerprint(net), raw["initial"][j]))
                _check_relation(net, x)
                relation = net.relation(x)
                torch.testing.assert_close(relation[swap], relation, atol=2e-6, rtol=0)
            self.assertEqual(counts, [206 + 32 * width] * 2)

    def test_initial_fingerprints(self):
        for j, name in enumerate(data.MODELS):
            n = 8087 + j
            with self.subTest(model=name):
                raw = get(n)
                net = _memory(raw["slot_write.0.weight"].shape[0])
                path = data.file(n, name)
                initial = path.with_name(path.stem + "-initial.npz")
                # Native weights avoid platform-specific rounding in normal_.
                with np.load(initial, allow_pickle=False) as saved:
                    _load(net, dict(saved), "")
                np.testing.assert_array_equal(
                    raw["initial"], np.stack([fingerprint(net)] * 2)
                )

    def test_policy_matches_captures(self):
        d, y = get(8086), get(8089)
        for i in range(2):
            x = get(8087 + i)
            for field in ("keys", "steps", "task"):
                np.testing.assert_array_equal(x[field], d[field])
            for field in (
                "pred",
                "laneLogits",
                "amountLogits",
                "sim",
                "restoreError",
                "generalError",
            ):
                np.testing.assert_array_equal(y[field][i], x[field])
            np.testing.assert_array_equal(
                y["pred"][i, ..., 0], x["laneLogits"].argmax(-1)
            )
            np.testing.assert_array_equal(
                y["pred"][i, ..., 1], x["amountLogits"].argmax(-1) + 1
            )
            direct = predict(x["sim"], x["keys"], d["target"][:256])
            np.testing.assert_array_equal(y["direct"][i], direct)


class SyntheticCheckpoint(unittest.TestCase):
    def test_strict_load_and_swap(self):
        source, restored = _memory(11), _memory(11)
        with torch.no_grad():
            source.router.copy_(torch.linspace(-1, 1, 6))
        raw = {"slot_" + k: v.numpy().copy() for k, v in source.state_dict().items()}
        self.assertEqual(_load(restored, raw, "slot_"), 206 + 32 * 11)
        np.testing.assert_array_equal(fingerprint(restored), fingerprint(source))
        rng = np.random.default_rng(487)
        x = torch.from_numpy(rng.choice([-1.0, 1.0], (64, 14))).float()
        _check_relation(restored, x)
        del raw["slot_router"]
        with self.assertRaises(RuntimeError):
            _load(restored, raw, "slot_")
