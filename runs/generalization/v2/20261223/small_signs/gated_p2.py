"""Isolated PA1 experiment. Install after loading the weights, before building an optimizer."""
import torch
from torch import nn


class GatedP2(nn.Module):
    """Weight the two existing 64-channel inputs to PA1 layer 18 at each spatial location."""

    def __init__(self):
        super().__init__()
        self.score = nn.Conv2d(128, 1, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, inputs):
        context, detail = inputs
        # Start exactly at the original concatenation and retain at least half of each path.
        delta = self.score(torch.cat(inputs, dim=1)).sigmoid() - .5
        return torch.cat((context * (1 - delta), detail * (1 + delta)), dim=1)


def install(model):
    layers = model.model
    old = layers[18]
    if (old.type != "ultralytics.nn.modules.conv.Concat" or old.f != [-1, 2] or old.d != 1
            or layers[29].f != [19, 22, 25, 28] or layers[29].nc != 82
            or any(layers[i].cv2.conv.out_channels != 64 for i in (2, 16))):
        raise ValueError("Expected the unmodified PA1 P2-P5 feature pyramid")
    gate = GatedP2().to(next(model.parameters())).train(model.training)
    gate.i, gate.f, gate.type = old.i, old.f, "GatedP2"
    gate.np = sum(p.numel() for p in gate.parameters())
    layers[18] = gate
    return gate
