"""R8255–56. Discount the text contribution as retrieved evidence becomes decisive."""

import torch
from rtm_repair_memomentor_layer import Mentor
from torch.nn import functional as F


class Discount(Mentor):
    def attention(self, h, x, arm):
        peak = x[:, 5:13]
        match = (x[:, 13:17, None] * x[:, 17:, None] * self.sign).flatten(1)
        if arm in ("strict", "staleStrict"):
            winner = peak.masked_fill(match <= 0, -torch.inf).argmax(1)
            self.scores = F.one_hot(winner, 8).to(peak.dtype)
            return self.scores.view(-1, 4, 2)
        if arm == "noHistory":
            peak = torch.zeros_like(peak)
        if arm in ("noCheck", "staleSkip"):
            match = torch.zeros_like(match)
        z = (32 * self.sharp) * peak + (6 * self.trust) * match
        top = z.topk(2, dim=-1).values
        weight = (1 - (top[:, :1] - top[:, 1:])).clamp(0, 1)
        if arm == "prior":
            weight = torch.ones_like(weight)
        elif arm in ("noQuery", "staleZero"):
            weight = torch.zeros_like(weight)
        text = self.query(F.normalize(h.float(), dim=-1))
        self.scores = z + weight * text
        return self.scores.softmax(-1).view(-1, 4, 2)
