"""Baseline partial-patch treatment; full patches retain their convolution."""
from torch import nn
import torch
from torch.nn import functional as F


class MaskAwarePatch(nn.Module):
    """Use a masked mean for partial patches; retain full temporal convolution."""
    def __init__(self, convolution):
        super().__init__()
        self.convolution = convolution
        self.valid = None

    def forward(self, values):
        conv = self.convolution
        result = conv(values)
        mask = self.valid[:, None, None, :].to(values.dtype)
        coverage = F.avg_pool2d(mask, conv.kernel_size, conv.stride)
        means = F.avg_pool2d(values*mask, conv.kernel_size, conv.stride)/coverage.clamp_min(1e-6)
        partial = means*conv.weight.sum(dim=(1, 2, 3))[None, :, None, None]
        partial = partial+conv.bias[None, :, None, None]
        return torch.where(coverage >= 1.-1e-6, result, partial)*(coverage > 0)
