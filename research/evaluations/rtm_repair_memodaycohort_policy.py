"""R8970. Freeze trust predictions, then audit locality and reversible updates."""

import numpy as np
import rtm_repair_memodaycohort_data as data
import rtm_repair_memodaymigration_data as old
import torch
from rtm_repair_memodaycohort_fit import restore
from rtm_repair_memodaycohort_layer import make_state


def evidence(obs, lock, t):
    n = len(obs["seeds"])
    return make_state(
        np.broadcast_to(obs["history"].reshape(n, 8, 8, 2, 3), (3, n, 8, 8, 2, 3)),
        np.broadcast_to(obs["changed"].reshape(n, 8, 8), (3, n, 8, 8)),
        lock["actions"][:, :, 3, :, :t],
        lock["observed"][:, :, 3, :, :t, :],
    )


@torch.no_grad()
def predict(obs, lock, weights):
    net = restore(weights, "full")
    personal = restore(weights, "off")

    def state(t):
        return torch.from_numpy(evidence(obs, lock, t))

    def prob(logit):
        return torch.sigmoid(logit.double()).flatten(-2).numpy()

    x = state(3)
    initial = net(x)
    progress = np.stack(
        [prob(net(state(t))) for t in range(3)] + [prob(initial)], axis=2
    )
    learned = np.stack(
        [
            prob(initial),
            prob(net(x, "off")),
            prob(net(x, "shuffled")),
            prob(personal(x, "off")),
        ],
        axis=2,
    )
    prob_all = np.concatenate((learned, lock["prob"][:, :, [3, 6]]), axis=2)
    pred = np.concatenate(
        ((learned > 0.5).astype(np.int64), lock["pred"][:, :, [3, 6]]), axis=2
    )
    # Challenge the first response in each group separately. Later recorded
    # evidence is held fixed, not resampled under a different action tree.
    modified = lock["observed"].copy()
    live = lock | {"observed": modified}
    counter = []
    for g in range(8):
        first = modified[:, :, 3, g, 0]
        saved = first.copy()
        first[..., 2] = first[..., 0] + first[..., 1] - first[..., 2]
        altered = net(torch.from_numpy(evidence(obs, live, 3)))
        other = np.arange(8) != g
        if not torch.equal(altered[:, :, other], initial[:, :, other]):
            raise ValueError("Unrelated group changed")
        counter.append(torch.sigmoid(altered[:, :, g].double()).numpy())
        first[:] = saved
        if not torch.equal(net(torch.from_numpy(evidence(obs, live, 3))), initial):
            raise ValueError("Correction did not restore original logits")
    invert = x.clone()
    invert[..., 0, :] *= invert.new_tensor([-1, -1, 1, 1, -1])
    expected = initial.clone()
    expected[..., 0] *= -1
    error = torch.abs(net(invert) - expected).amax((1, 2, 3))
    if torch.any(error > 1e-5):
        raise ValueError("Source labels affected computation")
    return {
        "prob": prob_all,
        "pred": pred,
        "progress": progress,
        "counter": np.stack(counter, axis=2).reshape(
            progress.shape[0], progress.shape[1], 64
        ),
        "symmetryError": error.numpy(),
    }


def report():
    return {
        "run": 8970,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8964, 8965, 8969)],
        "arms": data.ARMS,
        "layout": "Regime, paired world, method, policy. Progress after zero through three observations per group. Counter reverses that group's first reply with the observed trace fixed. Each reversal checks all other groups then restoration.",
    }, predict(old.read(8964), old.read(8965), data.read(8969))


if __name__ == "__main__":
    data.io.save(data.file(8970, "policy"), *report())
