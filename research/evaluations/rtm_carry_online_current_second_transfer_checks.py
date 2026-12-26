"""Check R3186 selections against a separate dense implementation and R3178."""

import json

import numpy as np
import rtm_carry_online_current_second_transfer as trial
import torch

model = trial.model
data = trial.data
ROOT = model.PATH.parent


def main():
    ref = json.loads(
        (ROOT / "rtm-autoresearch-3178-second-replication.json").read_text()
    )
    out = json.loads((ROOT / "rtm-autoresearch-3186-second-transfer.json").read_text())
    assert trial.panel.seal.sha(model.PATH) == out["scores"]
    for tag, row in ref["rows"].items():
        for k in trial.score.METHODS:
            new = out["five"]["rows"][tag]["mean"][k]
            assert abs(new - row["mean"][k]) < 1e-15
    checks = 0
    with np.load(model.PATH) as f:
        assert f["ordinary"].tolist() == [6, 0] and f["audit"].max() < 1e-8
        scores = {k: f[k][f["index"]] for k in model.KINDS}
        x = f["x"][f["index"]]
        for i, n in enumerate(data.RUNS):
            d, first, grid, _ = data.inputs(n)
            mask = first[..., None] != np.arange(6)
            observed = np.broadcast_to(d["x"][:, :, :6, 0, :], (*mask.shape, 8))
            np.testing.assert_array_equal(
                observed[mask], x[i, ..., 0, :].reshape(-1, 8)
            )
            np.testing.assert_array_equal(grid[..., 0][mask], x[i, ..., 1, 3].ravel())
            choice = np.array(out["audit"][str(n)]["choices"])
            assert not (choice == first[:, None]).any()
            for k, v in scores.items():
                dense = np.full(mask.shape, -np.inf)
                dense[mask] = np.log(grid[..., 0][mask] + 1e-5) + 2 * np.tanh(
                    v[i].ravel()
                )
                chosen = 5 - dense[..., ::-1].argmax(-1)
                j = trial.NAMES.index("error" if k == "relationOff" else k)
                np.testing.assert_array_equal(chosen, choice[:, j])
                checks += chosen.size
    print(checks, "choices and 96 reference gains checked")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
