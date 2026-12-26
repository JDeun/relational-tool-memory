"""R6368. Run the selected single-switch experiments and update competing explanations."""

import numpy as np
import rtm_repair_cause_plan as plan
import torch

data = plan.data
io = plan.io
PINS = plan.PINS
DEST = data.file(6368, "observe")
FREEZE = "2d384fb8d22cafb9f7508c9a730fc0d4743f026c"


def intervene(families, actions, hidden):
    # The wrapper determines which option switches. The observation is read
    # back from the actual serialized result of each installed library.
    rows = []
    for i, (f, j) in enumerate(zip(families, actions, strict=True)):
        axis = hidden["result"][i, j]
        pair = []
        for k in range(2):
            text, before = data.tools.call(f, k, 0, "experiment")
            again, after = data.tools.call(f, k, int(axis == k), "experiment")
            if text != again:
                raise ValueError("Changed input")
            pair.append((text, before, after))
        rows.append(pair)
    receipt = np.array(rows)
    changed = receipt[..., 1] != receipt[..., 2]
    if not (changed.sum(-1) == 1).all():
        raise ValueError("Ambiguous experiment")
    return receipt, changed.argmax(-1)


def channels(packet, probs, solo, choice, answer):
    target = plan.evidence(packet)[0]
    joint = 1 - 2 * plan.posterior(probs, target, choice, answer)
    relation = 1 - 2 * plan.posterior(solo, target, choice, answer)
    before = 1 - 2 * (probs * target).sum(-1)
    prior = 1 - 2 * (solo * target).sum(-1)
    source = 0.2 + 0.6 / (1 + 4.0 ** (4 - 2 * packet["count"]))
    episode = (1 - 2 * packet["episode"]) * (2 * source - 1)
    return np.stack([joint - relation, relation, episode, before - prior, prior], -1)


def train(p, j, seed):
    rng = np.random.default_rng(seed + 40)
    obs, hidden = plan.world(seed + 30, True, 4096)
    model = torch.nn.Sequential(
        torch.nn.Linear(5, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
    )
    model.load_state_dict({k: torch.from_numpy(p[k][j]) for k in model.state_dict()})
    model.eval().requires_grad_(False)
    probs = plan.infer(model, obs)
    solo = plan.infer(model, obs, False)
    choice = plan.select(probs, plan.evidence(obs)[0])
    answer = hidden["result"][np.arange(len(choice)), choice]
    x = channels(obs, probs, solo, choice, answer)
    return x, hidden["truth"], rng.integers(96, size=len(choice))


def report():
    torch.set_num_threads(1)
    p = io.load(plan.DEST, PINS[6367])
    a = io.load(data.DEST, PINS[6364])
    packet, hidden = plan.world(plan.TEST)
    for k, v in packet.items():
        np.testing.assert_array_equal(v, p[k])
    trials = []
    replies = []
    actions = np.concatenate([p["choice"], np.zeros_like(p["choice"][:1])])
    for action in actions:
        receipt, reply = intervene(p["family"], action, hidden)
        if (receipt[..., 0] == a["book"][p["family"], :, 0, 0]).any():
            raise ValueError("Past and experimental inputs overlap")
        trials.append(receipt)
        replies.append(reply)
    channels_out = []
    for j in range(3):
        solo = p["solo"][j] if j != 2 else plan.exact(p, False)
        channels_out.append(channels(p, p["probs"][j], solo, actions[j], replies[j]))
    train_data = [train(p, j, seed) for j, seed in enumerate(plan.SEEDS)]
    return {
        "run": 6368,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[6364], PINS[6367]],
        "libraryCalls": 4 * len(actions) * len(p["family"]),
        "layout": "Responses by learned seeds, direct, fixed-first. Channels by learned seeds then direct, draw and episode increment, relation, standalone episode, pre-experiment increment and pre-experiment relation. Only training contains true directions.",
    }, {
        "actions": actions,
        "receipt": np.stack(trials),
        "reply": np.stack(replies),
        "channels": np.stack(channels_out),
        "train": np.stack([v[0] for v in train_data]),
        "trainDirection": np.stack([v[1] for v in train_data]),
        "trainRow": np.stack([v[2] for v in train_data]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
