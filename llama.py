import torch
from torch import nn


class LlamaBlock(nn.Module):
    def __init__(self, d=512, ff=832):
        super().__init__()
        self.in_norm = nn.RMSNorm(d, eps=1.0e-6)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff_norm = nn.RMSNorm(d, eps=1.0e-6)
        self.up = nn.Linear(d, ff * 2, bias=False)
        self.down = nn.Linear(ff, d, bias=False)


class Llama(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32768, 512)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(LlamaBlock() for _ in range(12))
        self.final_norm = nn.RMSNorm(512, eps=1.0e-6)
        phase = torch.outer(torch.arange(16384), 10000.0 ** (-torch.arange(32) / 32))
        self.register_buffer(
            "rope",
            torch.stack([phase.cos(), phase.sin()]).view(2, 1, 16384, 1, 32),
            persistent=False,
        )
