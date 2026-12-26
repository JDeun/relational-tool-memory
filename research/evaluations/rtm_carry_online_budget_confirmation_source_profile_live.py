"""R5678–79. Change the source writer, keeping a trained internal fusion fixed."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_fusion as fusion
import torch

REG = "25a6b1404926e37fa2642564a5d2c4334c37ac0f"
LOCK = "57486514fed33016dcf19bea032b1f4aab4712642612d20830b8965607868d20"
PARAMS = {
    "qwen": "ac9ad588a79b3060dcd0ab0fd6d963c53f9c134201c04e9a0c65ab2d9d871b10",
    "gemma": "6809dddb9180a3901a3dec6ac83385bd28ceff0879373f16a523872c3dc1c1bc",
}
RUN = {"qwen": 5678, "gemma": 5679}
ARMS = (*fusion.ARMS, "original")
MODES = ("raw", "weight", "pair", "both")
PANELS = ("agree", "conflict")


def unpack(x):
    if x.shape != (545,) or x.dtype != torch.float64 or not x.isfinite().all():
        raise ValueError("Missing trained parameters")
    a, b, c, d = x.split((256, 256, 32, 1))
    return a.reshape(32, 8), b.reshape(32, 8), c, d.squeeze()


@torch.no_grad()
def panel(reader, params, center, scale, values):
    if (
        values.shape != (5, 32, 65)
        or values.dtype != torch.float64
        or not values.isfinite().all()
        or not (scale > 0).all()
    ):
        raise ValueError("Invalid input panel")
    e = (values[..., :32] - center[0]) / scale[0]
    r = (values[..., 32:64] - center[1]) / scale[1]
    p, z, h = [], [], []
    for j, kind in enumerate(fusion.METHODS):
        pred, write, feat = fusion.predict(reader, unpack(params[j]), kind, e, r)
        p.append(pred)
        z.append(write)
        h.append(feat)
    variants, projected = fusion.intervene(reader, unpack(params[0]), z[0])
    forecast = torch.stack((*p, *variants, values[..., -1]), dim=1)
    return forecast, torch.stack(z, dim=1), torch.stack((*h, *projected), dim=1)


@torch.no_grad()
def check_transplant(reader, params, channels, writes, pred):
    # A new relation changes the outcome marginals for unweighted,
    # unbalanced panels. A relation-only transplant retains the original
    # experience. Recompute those forecasts using mixed writes explicitly.
    equal = np.ones((4, 2, 5), bool)
    equal[[0, 2], 0, 2:4] = False
    e = channels[..., :32]
    observed = np.max(abs(e - np.take(e, fusion.ledger.SWAP, axis=-2)), axis=(-2, -1))
    np.testing.assert_array_equal(observed < 1e-10, equal)
    reference = np.take(pred[..., 0, :], fusion.ledger.SWAP, axis=-1)
    for m, q, k in np.argwhere(~equal):
        w = torch.from_numpy(writes[m, q, k, 0])
        z = torch.stack((w[..., 0], w[list(fusion.ledger.SWAP), :, 1]), -1)
        h = reader.features(z, "hidden")
        reference[m, q, k] = fusion.score(params, z, h).sigmoid().numpy()
    np.testing.assert_allclose(pred[..., 7, :], reference, rtol=0, atol=1e-8)


def evaluate(reader, channels, previous):
    if channels.shape != (3, 4, 2, 5, 32, 65):
        raise ValueError("Expected three seeds, four writers and two panels")
    raw = {}
    probes = []
    times = []
    for i in range(3):
        start = perf_counter()
        args = [
            torch.as_tensor(previous[f"s{i}_" + k])
            for k in ("params", "center", "scale")
        ]
        results = [
            panel(reader, *args, torch.as_tensor(channels[i, m, q]))
            for m, q in np.ndindex(4, 2)
        ]
        times.append(perf_counter() - start)
        for k, t in zip(
            ("probabilities", "writes", "features"),
            zip(*results, strict=True),
            strict=True,
        ):
            raw[f"s{i}_" + k] = torch.stack(t).reshape(4, 2, *t[0].shape).numpy()
        pred = raw[f"s{i}_probabilities"]
        ref = previous[f"s{i}_probabilities"][[0, 2]]
        np.testing.assert_allclose(pred[0, 0, :2, :9], ref, rtol=0, atol=1e-8)
        check_transplant(
            reader, unpack(args[0][0]), channels[i], raw[f"s{i}_writes"], pred
        )
        np.testing.assert_allclose(
            pred[:, :, :, 8], pred[:, :, :, 0], rtol=0, atol=1e-8
        )
        z = raw[f"s{i}_writes"][3]
        probes.extend((z[0, i + 2, 0, i * 8], z[1, i + 1, 0, i * 8]))
        print("replayed", i, times[-1], flush=True)
    return raw, times, torch.from_numpy(np.stack(probes))


def run(name, model, path, params, out):
    if fusion.sha(path) != LOCK or fusion.sha(params) != PARAMS[name]:
        raise ValueError("Unexpected channels or adapter")
    with np.load(path) as v, np.load(params) as previous:
        for k, value in (
            ("modes", MODES),
            ("panels", PANELS),
            ("cases", fusion.channels.CASES),
            ("registration", REG),
        ):
            np.testing.assert_array_equal(v[k], value)
        for k, value in (
            ("name", name),
            ("arms", fusion.ARMS),
            ("seeds", fusion.SEEDS),
        ):
            np.testing.assert_array_equal(previous[k], value)
        reader = fusion.Live(name, model, out)
        raw, times, probes = evaluate(reader, v["channels"], previous)
    live = reader.finish(probes)
    header = {
        "run": RUN[name],
        "registration": REG,
        "source": LOCK,
        "backbone": name,
        "params": PARAMS[name],
        "arms": ARMS,
        "modes": MODES,
        "panels": PANELS,
        "seeds": fusion.SEEDS,
    }
    raw.update(header)
    dest = (
        out
        / f"rtm-autoresearch-{RUN[name]}-confirmation-source-profile_live-{name}.json"
    )
    archive = dest.with_suffix(".npz")
    if not archive.exists():
        with archive.open("xb") as fp:
            np.savez_compressed(fp, **raw)
    with np.load(archive) as v:
        if set(v.files) != set(raw):
            raise ValueError("Unexpected fields")
        for key, value in raw.items():
            np.testing.assert_array_equal(v[key], value)
    doc = dict(
        **header,
        raw=fusion.sha(archive),
        seconds=times,
        live=live,
        axes={
            "prefix": "s0_, s1_, s2_",
            "probabilities": "mode panel layout arm case",
            "writes": "mode panel layout firstFiveArms case head channel",
            "features": "mode panel layout firstNineArms case projection",
            "seconds": "per seed, includes all diagnostics except live audit",
        },
    )
    if not dest.exists():
        with dest.open("x") as fp:
            fp.write(
                json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
    recorded = json.loads(dest.read_text())
    for key in (*header, "raw"):
        np.testing.assert_array_equal(doc[key], recorded[key])
    print(fusion.sha(dest), fusion.sha(archive), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    for arg in ("model", "input", "adapter", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.name, args.model, args.input, args.adapter, args.out)
