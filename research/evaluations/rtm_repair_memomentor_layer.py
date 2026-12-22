"""Add supervision of the candidate query while preserving the original value path."""

from rtm_repair_memosplit_layer import Split
from torch.nn import functional as F


class Mentor(Split):
    """Per-call scores enter the training loss, never the answer path as labels."""

    def attention(self, h, x, arm):
        peak = x[:, 5:13].reshape(-1, 4, 2)
        if arm == "noHistory":
            peak = peak * 0
        match = x[:, 13:17, None] * x[:, 17:, None] * self.sign
        if arm == "noCheck":
            match = match * 0
        text = self.query(F.normalize(h.float(), dim=-1)).reshape(-1, 4, 2)
        if arm == "noQuery":
            text = text * 0
        self.scores = (
            (32 * self.sharp) * peak + (6 * self.trust) * match + text
        ).flatten(1)
        return self.scores.softmax(-1).reshape(-1, 4, 2)


def objective(logits, score, y, relation):
    """The diagnostic row supplies context but contributes to neither loss."""
    if (
        score.shape != (len(y), 8)
        or logits.shape != (len(y), 2)
        or relation.shape != y.shape
    ):
        raise ValueError("Inconsistent supervision")
    rule = relation.masked_fill(y == -100, -100)
    action_loss = F.cross_entropy(logits, y, ignore_index=-100)
    selection_loss = F.cross_entropy(score, rule, ignore_index=-100)
    return action_loss, selection_loss
