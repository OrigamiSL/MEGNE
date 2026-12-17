"""Four-stage shared-gate residual cascade, equivalent to a degree-three basis."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class GatedFourCascade(nn.Module):
    def __init__(self, rates):
        super().__init__()
        center = (rates.detach().min()+rates.detach().max())/2
        radius = (rates.detach().max()-rates.detach().min())/2
        self.logit_retention = nn.Parameter(-torch.log(torch.expm1(center)))
        self.logit_coupling = nn.Parameter(torch.logit(radius/center))
        h2 = rates.new_tensor([[1., 1.], [1., -1.]])/math.sqrt(2.)
        self.register_buffer('feature_mix', torch.kron(h2, h2))

    def scales(self):
        center = F.softplus(-self.logit_retention)
        radius = center*torch.sigmoid(self.logit_coupling)
        return center, radius

    def transition(self, elapsed):
        _, radius = self.scales()
        retain = torch.exp(elapsed*F.logsigmoid(self.logit_retention))
        gain = elapsed*radius
        zero = torch.zeros_like(gain)
        one = torch.ones_like(gain)
        # Shared gate on four residual levels:
        # z0' = q^u*(z0 + g*z1 + g^2/2*z2 + g^3/6*z3), etc.
        rows = [
            torch.stack([one, gain, gain.square()/2, gain.pow(3)/6], -1),
            torch.stack([zero, one, gain, gain.square()/2], -1),
            torch.stack([zero, zero, one, gain], -1),
            torch.stack([zero, zero, zero, one], -1),
        ]
        gated = retain[..., None, None]*torch.stack(rows, -2)
        return self.feature_mix.T@gated@self.feature_mix

    def generator(self):
        center, radius = self.scales()
        shift = torch.diag(center.new_ones(3), diagonal=1)
        g = -center*torch.eye(4, dtype=center.dtype, device=center.device)+radius*shift
        return self.feature_mix.T@g@self.feature_mix

    def describe(self):
        center, radius = self.scales()
        return {
            'levels': 4,
            'center_per_day': float(center.detach().cpu()),
            'radius_per_day': float(radius.detach().cpu()),
            'relative_radius': float((radius/center).detach().cpu()),
            'guaranteed_contraction_per_day': float((center-radius).detach().cpu()),
            'propagation_parameters': 2,
        }
