"""R5488. Read all five causal writes through frozen Qwen and matched controls."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_rewrite as source
import rtm_carry_online_budget_variance_export as export
import torch

from research.runtime.rtm_projected_interaction import ProjectedInteraction

pred = export.pred
LOCK = "a695c4f8906a25224d0af46fd922782ddb8563a427eb0431c23a734e57b5aa1f"
DEST = source.ROOT / "rtm-autoresearch-5488-confirmation-refresh.npz"
KINDS = ("internal", "direct", "relationOff")


def rotate(table):
    if (
        table.ndim != 4
        or table.shape[0] != 5
        or table.shape[2:] != (2, 8)
        or not np.isfinite(table).all()
    ):
        raise ValueError("Invalid write table")
    x = np.stack([table] * 3, axis=1)
    for j, direction in enumerate([1, -1], 1):
        x[:, j, :, 0, 4:7] = np.roll(table[:, :, 0, 4:7], direction, axis=-1)
        np.testing.assert_array_equal(
            np.roll(x[:, j, :, 0, 4:7], -direction, axis=-1), table[:, :, 0, 4:7]
        )
    return x


def mapping(index, prior, n):
    use, first = np.unique(index, return_index=True)
    np.testing.assert_array_equal(use, np.arange(n))
    original = prior.ravel()[first]
    np.testing.assert_array_equal(original[index], prior)
    return original


def read_batch(net, x, w, kind):
    route = pred.dual.fit.base.rank.route(kind)
    return torch.cat([pred.dual.read(net, b, w, route) for b in x.split(256)]).numpy()


@torch.no_grad()
def run(model, folder):
    if DEST.exists():
        raise FileExistsError(DEST)
    assert (
        source.sha(source.DEST) == LOCK and source.sha(source.REFERENCE) == source.LOCK
    )
    assert torch.get_num_threads() == 4
    folder.mkdir(parents=True, exist_ok=True)
    locks = pred.locks()[1]
    start = perf_counter()
    with torch.enable_grad():
        reader = pred.model.net.Reader(model)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    fast = ProjectedInteraction(reader)
    outputs = {
        "registration": np.array(source.REG),
        "source": np.array(LOCK),
        "weights": locks,
        "kinds": np.array(KINDS),
        "modes": np.array(source.MODES),
        "setup": np.array(perf_counter() - start),
    }
    with np.load(source.DEST) as z, np.load(source.REFERENCE) as ref:
        for i in range(4):
            table = z[f"table{i}"]
            orig = mapping(z[f"index{i}"], z[f"original{i}"], table.shape[1])
            raw = rotate(table)
            np.testing.assert_array_equal(raw[0], ref[f"writes{i}"][:, orig])
            batch = torch.from_numpy(raw)
            n = len(orig)
            score = np.empty((5, 3, 5, 3, n, 2))
            timing = np.empty((5, 5, 3))
            audit = np.zeros((5, 4))
            baseline = ref[f"panel{i}"][:, 1]
            for k, seed in enumerate(pred.dual.train.SEEDS):
                path = pred.MODELS[1].output(seed)
                assert pred.sha(path) == locks[k]
                with np.load(path) as f:
                    internal = torch.from_numpy(f["w_internal"])
                    direct = torch.from_numpy(f["w_direct"])
                for a, row in enumerate(batch):
                    x = row.flatten(0, 1)
                    for j, kind in enumerate(KINDS):
                        now = perf_counter()
                        y = read_batch(
                            reader if j == 1 else fast,
                            x,
                            direct if j == 1 else internal,
                            kind,
                        )
                        timing[k, a, j] = perf_counter() - now
                        score[a, :, k, j] = y.reshape(3, n, 2)
                    if a == 0:
                        target = baseline[:, k].take(orig, axis=2)
                        audit[k, :2] = abs(score[0, :, k, :2] - target).max((0, 2, 3))
                        assert audit[k, :2].max() < 1e-8, audit[k]
                    assert np.isfinite(score[a, :, k]).all()
                    audit[k, 2] = max(audit[k, 2], abs(score[a, :, k, 2]).max())
                    assert audit[k, 2] < 1e-10
                    print(i, k, a, timing[k, a].tolist(), flush=True)
                ix = torch.linspace(0, n - 1, 2).long()
                probe = batch[:, :, ix].reshape(-1, 2, 8)
                corners = pred.model.net.corners(pred.model.write(probe, internal))
                full = pred.model.net.joint(reader.full(corners)) / reader.scale[False]
                match = score[:, :, k, 0].take(ix.numpy(), axis=2).reshape(-1, 2)
                audit[k, 3] = abs(full[:, pred.dual.SLOTS].numpy() - match).max()
                assert audit[k, 3] < 1e-8, audit[k]
                part = folder / f"panel{i}-seed{k}.npz"
                with part.open("xb") as f:
                    np.savez_compressed(
                        f,
                        scores=score[:, :, k],
                        timing=timing[k],
                        audit=audit[k],
                        source=np.array(LOCK),
                        weights=locks[k],
                    )
            outputs.update(
                {f"scores{i}": score, f"timing{i}": timing, f"audit{i}": audit}
            )
    assert torch.equal(before, reader.base.net.ordinary())
    outputs["ordinary"] = np.array([6, 0])
    outputs["wall"] = np.array(perf_counter() - start)
    with DEST.open("xb") as fp:
        np.savez_compressed(fp, **outputs)
    print(source.sha(DEST), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(4)
    run(args.model, args.folder)
