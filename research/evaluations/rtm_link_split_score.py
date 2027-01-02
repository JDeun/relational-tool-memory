"""R1193–94. Estimate the separate contributions of both one-bit decisions."""

import argparse
import json

import numpy as np
import rtm_link_split as study
import rtm_link_window_score as prev
import torch

test = study.test


def collect(m, digest):
    doc = test.b.fresh.read(study.archive(m))
    assert test.digest(doc) == digest and doc["prior"] == test.digest(study.source(m))
    rows = list(study.stream(m))
    assert len(rows) == 64 and doc["rows"] == [r for r, _ in rows]
    return rows


def contributions(gains, name):
    a, b, joint = (gains[name + "_" + k] for k in ("A", "B", "AB"))
    base = gains["no_bit"]
    group = 0.5 * (a - base + joint - b)
    local = 0.5 * (b - base + joint - a)
    np.testing.assert_allclose(group + local, joint - base, atol=1e-14, rtol=0)
    return {
        "group": group,
        "local": local,
        "jointExtra": joint - base,
        "interaction": joint - a - b + base,
    }


def report(rows, y, m=None, extra=None):
    values = {"pairs": [], "mixed": []}
    controls = set(rows[0][1]) - ({"codebook_A"} if not m else set())
    for j, (meta, p) in enumerate(rows):
        if m:
            check, internal = extra[j]
            assert meta["ids"] == check["ids"] and meta["seed"] == check["seed"]
            for name in ("no_bit", "keep"):
                np.testing.assert_array_equal(p[name], internal[name])
            p = p | internal
        ids = np.array(meta["ids"])
        labels = np.moveaxis(y[ids], 2, 0)
        err = {
            k: float((z[:, 1] - 2 * labels * z[:, 0] + labels**2).mean())
            for k, z in p.items()
        }
        values["pairs" if ids.max() < 128 else "mixed"].append(
            {k: err["keep"] - v for k, v in err.items()}
        )
    prior = json.loads(
        (
            test.root
            / (
                f"rtm-autoresearch-1187-{m}.json"
                if m
                else "rtm-autoresearch-1186-direct.json"
            )
        ).read_bytes()
    )
    out = {}
    for panel, blocks in values.items():
        assert len(blocks) == 32
        gs = {k: np.array([b[k] for b in blocks]) for k in blocks[0]}
        terms = {n[:-3]: contributions(gs, n[:-3]) for n in gs if n.endswith("_AB")}
        for n, old in prior[panel]["methods"].items():
            orders = np.array(old["byOrder"])
            k = "no_bit" if n == "no_bit" else n.removesuffix("_value") + "_AB"
            np.testing.assert_allclose(
                gs[k], orders[:, 0] - orders[:, -1], rtol=0, atol=1e-12
            )
        base = m or "codebook"
        a = gs[base + "_A"]
        wins = {k: int((a - gs[k] > 1e-12).sum()) for k in ("no_bit", base + "_AB")}
        ok = all(w >= 24 and a.mean() > gs[k].mean() for k, w in wins.items())
        margin = float(a.mean() - max(gs[k].mean() for k in controls))
        attribution = {
            n: {k: float(d.mean()) for k, d in z.items()} for n, z in terms.items()
        }
        contrast = {
            k: float((v - terms["off"][k]).mean()) for k, v in terms[base].items()
        }
        out[panel] = {
            "wins": wins,
            "separation": ok,
            "margin": margin,
            "pass": ok and (not m or margin >= 0.0005),
            "attribution": attribution,
            "vsOff": contrast,
            "gain": {k: float(v.mean()) for k, v in gs.items()},
            "byOrder": {k: v.tolist() for k, v in gs.items()},
        }
    return {
        "run": 1194 if m else 1193,
        "model": m,
        "newTargets": 0,
        "pass": all(v["pass"] for v in out.values()),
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
    base = collect(None, args.direct)
    extra = collect(args.model, args.digest) if args.model else None
    doc = report(base, prev.labels(), args.model, extra)
    test.b.decoder.print_report(doc | {"direct": args.direct, "choices": args.digest})
