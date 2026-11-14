import torch
import torch.nn as nn
import torch.nn.functional as F

class OutputAdapter(nn.Module):

    def __init__(self, model, returns_probability=False, model_size=None, binary_from_two_class=False):
        super().__init__()
        self.model = model
        self.returns_probability = returns_probability
        self.model_size = model_size
        self.binary_from_two_class = binary_from_two_class

    def forward(self, x):
        original_size = x.shape[-2:]
        if self.model_size is not None and original_size != (self.model_size, self.model_size):
            x = F.interpolate(x, size=(self.model_size, self.model_size), mode='bilinear', align_corners=False)
        out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if isinstance(out, dict):
            out = out.get('out', next(iter(out.values())))
        if self.binary_from_two_class:
            out = out[:, 1:2] - out[:, 0:1]
        if self.returns_probability:
            out = torch.logit(out.clamp(1e-06, 1 - 1e-06))
        if self.model_size is not None and out.shape[-2:] != original_size:
            out = F.interpolate(out, size=original_size, mode='bilinear', align_corners=False)
        return out
