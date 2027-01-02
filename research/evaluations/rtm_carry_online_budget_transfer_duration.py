"""R4992–4995. Rebuild duration-sensitive predictions for the R4920 archive."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_duration as original
import rtm_carry_online_budget_odds_seal as seal

REG = "7f59b0bf72e18a12b777229f7cf8bdb473acdf62"
LOCK = "2a280975eda6c2595a574c7f3ce2fb14ab76fd0dee731d55b486c510a842ab04"
value = seal.forecast.value
ROOT = value.ROOT


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{4992 + i}-transfer-duration.npz"


def inputs(i):
    assert seal.sha(seal.SEAL) == LOCK
    files = json.loads(seal.SEAL.read_text())["files"]
    answer = []
    for p in (
        value.pred.inputs.path(i),
        value.pred.output(i),
        value.pred.crossed(i),
        seal.panels.panel(i).PATH,
    ):
        key = str(p.resolve().relative_to(seal.REPO))
        assert seal.sha(p) == files[key]
        answer.append(files[key])
    return answer


def check(i, folder):
    p = path(i, folder)
    with (
        np.load(p) as z,
        np.load(value.pred.output(i)) as pred,
        np.load(value.pred.inputs.path(i)) as data,
    ):
        assert (
            int(z["run"]) == 4992 + i
            and str(z["registration"]) == REG
            and str(z["source"]) == LOCK
        )
        assert z["inputs"].tolist() == inputs(i)
        scores = z["values"]
        assert scores.shape == (2, 2, 2, 256, 9, 64) and np.isfinite(scores).all()
        assert scores.min() >= 0 and scores.max() <= 1 + 1e-12
        assert z["error"] < 1e-10 and max(z["prefix"]) < 1e-10
        live = np.arange(64) >= (data["steps"][:, 5] + 2)[:, None, None]
        assert not np.where(live, 0, scores).any()
        maxerr = 0.0
        for j, ref in enumerate([pred["one"], pred["pairs"][:, :, :, 5, :]]):
            diff = abs(np.where(live, ref, 0) - scores[0, j]).max()
            maxerr = max(maxerr, float(diff))
        assert maxerr == float(z["error"]) < 1e-10
        return {
            "hash": seal.sha(p),
            "maxError": maxerr,
            "prefix": float(max(z["prefix"])),
        }


def capture(i, folder):
    dest = path(i, folder)
    assert not dest.exists()
    refs = inputs(i)
    with TemporaryDirectory() as temp, patch.object(original, "old", value):
        # Reuse the same filter implementation with the later archive as input.
        work = Path(temp)
        original.capture(i, work)
        with np.load(original.path(i, work)) as z:
            assert str(z["inputs"]) == refs[0] and str(z["reader"]) == refs[1]
            np.savez_compressed(
                dest,
                run=4992 + i,
                registration=REG,
                source=LOCK,
                inputs=refs,
                values=z["values"],
                error=z["error"],
                prefix=z["prefix"],
            )
    print(i, check(i, folder), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--build", type=int, nargs="+", choices=range(4))
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    original.torch.set_num_threads(1)
    if args.build:
        for i in args.build:
            capture(i, args.folder)
    else:
        print(
            json.dumps(
                [check(i, args.folder) for i in range(4)],
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
        )
