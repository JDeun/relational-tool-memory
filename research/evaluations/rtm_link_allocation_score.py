"""R1186–87. Compare one-in-four targeted and random audit budgets."""

import argparse
import json

import numpy as np
import rtm_link_allocation as study
import rtm_link_window_score as prev
import torch

test = study.test
NAMES = ("keep", "all", "random", "one")


def collect(m, lock):
    doc = test.b.fresh.read(study.path(m))
    assert test.digest(doc) == lock and doc["model"] == m
    rows = list(study.stream(m))
    assert [v[0] for v in rows] == doc["blocks"] and len(rows) == 64
    return rows


def report(rows, y, m=None, extra=None):
    table = {"pairs": [], "mixed": []}
    prior = json.loads(
        (
            test.root / f"rtm-autoresearch-1184-{m}.json"
            if m
            else test.root / "rtm-autoresearch-1183-direct.json"
        ).read_bytes()
    )
    for j, (meta, p) in enumerate(rows):
        if m:
            more, d = extra[j]
            assert all(more[k] == meta[k] for k in ("seed", "ids"))
            p = p | d
        ids = np.asarray(meta["ids"])
        name = "pairs" if ids.max() < 128 else "mixed"
        targets = np.moveaxis(y[ids], 2, 0)[:, None, :, :]
        loss = {}
        for k, mom in p.items():
            assert mom.shape == (32, 4, 2, 4, 16)
            a, b = mom[:, :, 0], mom[:, :, 1]
            assert np.all(b >= a**2 - 1e-12)
            loss[k] = (b - 2 * targets * a + targets**2).mean((2, 3))
            np.testing.assert_allclose(
                loss[k][:, 2],
                0.75 * loss[k][:, 0] + 0.25 * loss[k][:, 1],
                rtol=0,
                atol=1e-12,
            )
        table[name].append(loss)
    out = {}
    for k, blocks in table.items():
        assert len(blocks) == 32
        results = {}
        for n in blocks[0]:
            b = np.stack([d[n] for d in blocks])
            base = prior[k]["rows"]
            np.testing.assert_allclose(
                b[:, :, 0].mean(1), base["keep"]["orders"], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                b[:, :, 1].mean(1), base[n]["orders"], rtol=0, atol=1e-12
            )
            means = dict(zip(NAMES, b.mean((0, 1)).tolist(), strict=True))
            gain = means["keep"] - means["one"]
            full = means["keep"] - means["all"]
            wins = int(((b[:, :, 2] - b[:, :, 3]).mean(1) > 1e-12).sum())
            results[n] = {
                "mean": means,
                "gain": gain,
                "fullGain": full,
                "fraction": gain / full if full > 0 else None,
                "wins": wins,
                "byOrder": b.mean(1).tolist(),
                "byStep": b.mean(0).tolist(),
            }
        primary = (m or "codebook") + "_value"
        controls = ["no_bit"] + (["off_value", "codebook_value"] if m else [])
        a = results[primary]
        diff = {n: a["gain"] - results[n]["gain"] for n in controls}
        ok = (
            a["fullGain"] > 0
            and a["gain"] >= 0.5 * a["fullGain"]
            and a["wins"] >= 24
            and min(diff.values()) > 0
        )
        out[k] = {
            "primary": primary,
            "methods": results,
            "diff": diff,
            "efficiency": ok,
            "adoption": ok
            and min(diff.values()) >= 0.0005
            and a["gain"] >= 0.0005
            and a["gain"] - 0.25 * a["fullGain"] >= 0.0005,
        }
    return {
        "run": 1187 if m else 1186,
        "newTargets": 0,
        "model": m,
        "fields": list(NAMES),
        "efficiency": all(v["efficiency"] for v in out.values()),
        "adoption": all(v["adoption"] for v in out.values()),
        **out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", required=True)
    parser.add_argument("--model", choices=test.prior.MODELS)
    parser.add_argument("--digest")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.digest)
    rows = collect(None, args.direct)
    extra = collect(args.model, args.digest) if args.model else None
    doc = report(rows, prev.labels(), args.model, extra)
    test.b.decoder.print_report(doc | {"direct": args.direct, "choices": args.digest})
