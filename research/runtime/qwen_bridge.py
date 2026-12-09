import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
LAYER = 13
PROJECTION_CAP = 1 / 8


def load_checkpoint():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager",
        use_safetensors=True, token=False,
    ).eval().requires_grad_(False)
    return model, tokenizer


class QwenBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Parameter(torch.zeros(1024, 64))
        self.gate = nn.Linear(1088, 1)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.zero_()

    def forward(self, hidden, memory):
        gate = torch.sigmoid(self.gate(torch.cat((hidden, memory), dim=-1)))
        return gate * (memory @ self.projection.T)
