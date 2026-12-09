import json
import math
import platform
import sys
from statistics import median
from time import monotonic

import torch

from rtm_forward import batch_loss, read_batch


LIMITS = {"p": 1e-5, "mE": 1e-8, "mR": 1e-8, "sums": 1e-8, "counts": 1e-8, "loss": 1e-8, "gradient": 1e-8}


def run(data, device):
    constants, shapes, queries = (data[key] for key in ("constants", "shapes", "queries"))
    errors = dict.fromkeys(LIMITS, 0.)
    outputs, timings, scale = [], {}, {}
    coordinates = 0

    def compare(key, tensor, reference):
        expected = tensor.new_tensor(reference)
        assert tensor.shape == expected.shape
        error = (tensor - expected).abs().max().item()
        assert math.isfinite(error) and error <= LIMITS[key], (key, error)
        errors[key] = max(error, errors[key])

    for case in data["cases"]:
        p = torch.tensor(case["params"], dtype=torch.float64, device=device, requires_grad=True)
        kind = case["kind"]
        estimates = []
        with torch.no_grad():
            for view in case["views"]:
                actual = read_batch(p, queries, view["rows"], kind, view.get("structure"), constants, shapes)
                for key, golden in view["expected"].items():
                    compare(key, actual[key], golden)
                estimates.append(actual["p"].tolist())
        outputs.append(estimates)
        view = case["views"][0]

        for batch, expected in zip((data["train"], data["grouped"]), case["expected"], strict=True):
            loss = batch_loss(p, batch, view["rows"], kind, view.get("structure"), constants, shapes)
            gradient, = torch.autograd.grad(loss, p)
            compare("loss", loss, expected["loss"])
            compare("gradient", gradient, expected["grad"])
            coordinates += gradient.numel()

        if case["seed"] == 11:
            def evaluate(batch):
                return read_batch(p, batch, view["rows"], kind, view.get("structure"), constants, shapes)["p"]

            def synchronize():
                if device.type == "cuda":
                    torch.cuda.synchronize(device)

            sample = queries[:128]
            def batch_read():
                return evaluate(sample)

            def individual_reads():
                return torch.cat([evaluate([q]) for q in sample])

            def timing(fn):
                measurements = []
                for _ in range(3):
                    synchronize()
                    started = monotonic()
                    fn()
                    synchronize()
                    measurements.append(monotonic() - started)
                return median(measurements)

            with torch.no_grad():
                # Warm both entry points and verify that timing covers the same inputs.
                assert torch.allclose(batch_read(), individual_reads(), rtol=0., atol=1e-8)
                timings[kind] = {"batched": timing(batch_read), "individual": timing(individual_reads)}
            loss = batch_loss(p, data["scale"], view["rows"], kind, view.get("structure"), constants, shapes)
            gradient, = torch.autograd.grad(loss, p)
            assert torch.isfinite(loss) and torch.isfinite(gradient).all()
            scale[kind] = {"loss": loss.item(), "gradient_max_abs": gradient.abs().max().item()}
    return {"device": str(device), "platform": f"{platform.system()} {platform.machine()}",
            "pytorch": torch.__version__, "gradientCoordinates": coordinates,
            "probabilities": outputs, "maxAbsoluteError": errors, "timingSecondsAt128": timings,
            "scaleQueries": len(data["scale"]), "scaledLoss": scale}


if __name__ == "__main__":
    device = torch.device(sys.argv[1])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable for RTM batch parity")
    torch.set_num_threads(4)
    print(json.dumps(run(json.load(sys.stdin), device), allow_nan=False))
