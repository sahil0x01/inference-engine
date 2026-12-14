import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        values = x.float()
        scale = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * scale).to(x.dtype) * self.weight
