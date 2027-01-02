"""R1005. Pair a single-record withdrawal with its restoration on the same request."""

import numpy as np
import rtm_retention_task_score as old
import torch

task = old.task
plan, b, trial = task.plan, task.b, task.trial
root, digest = trial.root, trial.trial.digest
PATH = root / "rtm-autoresearch-1005-inputs.json.gz"


def encode(pair):
    assert pair.shape[-3:] == (2, 3, 2)
    x = np.concatenate([pair.reshape(*pair.shape[:-2], 6), pair.sum(-2)], -1) / 4
    x = x.reshape(*pair.shape[:-3], 16)
    np.testing.assert_allclose(x.sum(-1), 1, rtol=0, atol=1e-12)
    assert x.min() >= 0
    np.testing.assert_array_equal(
        4 * x.reshape(*pair.shape[:-3], 2, 8)[..., :6].reshape(pair.shape), pair
    )
    return x


def training():
    source = b.fresh.read(task.path)
    assert digest(source) == old.DIGEST
    run = plan.run
    archive, key = run.published()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    pairs = [[], []]
    labels = [[], []]
    for i, v in enumerate(run.versions):
        item = archive["entries"][str(v)]
        y, _, _ = run.signed.decode(
            v, item, b.fresh.read(run.target(v)), key, run.twins.active
        )
        with run.twins.active(v):
            lanes = [
                plan.select.initial_states(weights, item, i, [flag] * 32, 2)
                for flag in (False, True)
            ]
            for j, (left, right) in enumerate(zip(*lanes, strict=True)):
                if not item["matched"][j]:
                    continue
                assert left[2] == right[2] and len(left[2]) == 8
                pair = np.stack([plan.lane(*lane)[1] for lane in (left, right)], axis=1)
                pairs[j // 16].append(pair)
                labels[j // 16].append(y[j])
        print(v, flush=True)
    x, y = np.concatenate(pairs), np.concatenate(labels)
    assert x.shape == (128, 64, 2, 3, 2) and y.shape == (128, 64)
    np.testing.assert_array_equal(x[:, :, 1], source["training"]["joint"])
    np.testing.assert_array_equal(y, source["training"]["labels"])
    np.testing.assert_array_equal(x[64:96], x[96:])
    return encode(x), y, key


def evaluation():
    prior = task.model.prior
    saved = b.fresh.read(prior.split.archive)
    entries, key = trial.load()
    assert digest(saved) == prior.DIGEST and saved["source"] == key
    rows = []
    for v in trial.versions:
        flags = entries[str(v)]["matched"]
        raw = np.asarray(saved["joint"][str(v)])[flags].swapaxes(1, 2)
        x = encode(raw)
        cells = entries[str(v)]["cells"]
        ref = np.asarray([c["p"] for c in cells])[flags]
        np.testing.assert_allclose(
            4 * np.stack((x[..., 7], x[..., 15], x[..., 10:12].sum(-1)), axis=1),
            ref[:, :3],
            atol=1e-10,
            rtol=0,
        )
        rows.append(x)
    for i, v in enumerate(trial.versions):
        if i % 8 >= 4:
            continue
        left, right = entries[str(v)], entries[str(v + 4)]
        for j, g in enumerate(np.flatnonzero(left["matched"])):
            cut = int(plan.paths.divergence(left["cells"][g], right["cells"][g]).min())
            np.testing.assert_array_equal(rows[i][j, :cut], rows[i + 4][j, :cut])
    x = np.asarray(rows).reshape(2, 2, 4, 8, 64, 16).transpose(0, 2, 3, 1, 4, 5)
    return x, key


def prepare():
    train, y, key = training()
    held, dev = evaluation()
    rng = np.random.default_rng(100501)
    order = np.stack([rng.permutation(8192) for _ in range(2)]).reshape(512, 32)
    src = b.fresh.read(root / "rtm-autoresearch-922-inputs.json.gz")
    assert (
        digest(src)
        == "12c2a5558072a1469e23ad58b6cca4d8ddc39b6507c222da107db7cb2dbe6bee"
    )
    return {
        "run": 1005,
        "trainSource": key,
        "prior": old.DIGEST,
        "evaluation": dev,
        "bridges": src["bridges"],
        "order": order.tolist(),
        "train": {"x": train.tolist(), "y": y.tolist()},
        "held": {"x": held.tolist()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    row = prepare()
    b.fresh.write(PATH, row)
    print(digest(row))
