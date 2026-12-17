"""T-PHATE diffusion-geometry encoder adaptation, NCS 2023.

Two nonparametric views are constructed only from the currently supplied
observations: adaptive-bandwidth data affinity and positive temporal ACF view.
The official transposed-data/time composition and transposed log diffusion
potentials define the geometry. The
endpoint-to-history diffusion-distance profile supplies a fixed, chronological
coordinate system for a learned feature readout, replacing per-window MDS axes.
The original ACF uses observation lags, not physical time. Single-point geometry
is zero. There is no GDNN, raw-level bypass, or fitted test-trajectory graph.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import BaseEncoder, compact, zero_empty


class Encoder(BaseEncoder):
    def __init__(self, window=200, hidden=32, dropout=.1,
                 knn=5, alpha=40., diffusion_steps=2, **kwargs):
        super().__init__(window, hidden, dropout, **kwargs)
        # These are algorithmic bandwidth/diffusion settings, not physical constants.
        self.knn = int(knn)
        self.alpha = float(alpha)
        self.diffusion_steps = int(diffusion_steps)
        if self.knn < 1 or self.alpha <= 0 or self.diffusion_steps < 1:
            raise ValueError("Positive T-PHATE kernel and diffusion settings required")
        self.readout = nn.Sequential(nn.Linear(self.window, self.hidden), nn.GELU(),
                                     nn.Linear(self.hidden, self.hidden))

    @torch.no_grad()
    def _geometry(self, sequence, age, valid, return_components=False):
        x, _, mask = compact(sequence, age, valid, self.window)
        # Keep explicit float64 for the independent reference check. Production
        # float16/bfloat16 inputs use float32 geometry outside the AMP context.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.to(torch.float64 if x.dtype == torch.float64 else torch.float32)
            b, n, _ = x.shape
            count = mask.sum(-1)
            active_pairs = mask[:, :, None] & mask[:, None, :]
            diagonal = torch.eye(n, device=x.device, dtype=torch.bool)[None]
            # Direct Euclidean evaluation also gives exact zero for duplicate
            # records, without cancellation in ||x||^2+||y||^2-2<x,y>.
            distance = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
            candidates = distance.masked_fill(~active_pairs | diagonal, float("inf"))
            sorted_distance = candidates.sort(-1).values
            # Official kNNGraph caps knn at n_samples-2 and then includes self
            # in the search. n=1,2 need a declared small-window extension.
            kth = (count-2).clamp(min=1, max=self.knn)-1
            epsilon = sorted_distance.gather(-1, kth[:, None, None].expand(-1, n, 1)).squeeze(-1)
            epsilon = torch.where(torch.isfinite(epsilon), epsilon, torch.zeros_like(epsilon))
            epsilon = epsilon.clamp_min(torch.finfo(x.dtype).eps)
            # Log/exponential evaluation avoids overflow for the alpha-decay kernel.
            ratio = distance/epsilon[:, :, None]
            # Once the outer exp falls below the smallest normal float, further
            # growth is numerically irrelevant. Derive the bound from dtype.
            max_log_power = math.log(-math.log(torch.finfo(x.dtype).tiny))
            powered = torch.exp((self.alpha*torch.log(ratio.clamp_min(torch.finfo(x.dtype).tiny))).clamp(max=max_log_power))
            kernel = torch.exp(-powered)
            kernel = .5*(kernel+kernel.transpose(1, 2))
            kernel = kernel*active_pairs
            p_data = kernel/kernel.sum(-1, keepdim=True).clamp_min(1e-12)

            mean = x.sum(1, keepdim=True)/count.clamp_min(1)[:, None, None]
            centered = (x-mean)*mask[..., None]
            energy = centered.square().sum(1)
            # FFT obtains all nonnegative-lag autocovariances at once.
            spectrum = torch.fft.rfft(centered, n=2*n, dim=1)
            correlation = torch.fft.irfft(spectrum.conj()*spectrum, n=2*n, dim=1)[:, :n]
            observed_min = x.masked_fill(~mask[..., None], float("inf")).amin(1)
            observed_max = x.masked_fill(~mask[..., None], -float("inf")).amax(1)
            usable = (energy>0) & (observed_max>observed_min)
            acf_channels = correlation/energy[:, None].clamp_min(torch.finfo(x.dtype).tiny)
            acf = (acf_channels*usable[:, None]).sum(-1)/usable.sum(-1).clamp_min(1)[:, None]
            acf = acf.clamp(-1, 1)
            lags = torch.arange(n, device=x.device)
            negative = (acf < 0) & (lags[None] > 0)
            sentinel = torch.full_like(acf, n, dtype=torch.long)
            first_negative = torch.where(negative, lags[None].expand(b, -1), sentinel).amin(-1)
            # A finite window with no zero crossing uses its available lag support.
            max_lag = torch.minimum(first_negative, count)
            lag_matrix = (lags[:, None]-lags[None, :]).abs()
            temporal = acf[:, lag_matrix]
            temporal = temporal.clamp_min(0)*active_pairs*(lag_matrix[None]>0)
            temporal *= lag_matrix[None] < max_lag[:, None, None]
            row_sum = temporal.sum(-1, keepdim=True)
            p_time = temporal/row_sum.clamp_min(torch.finfo(x.dtype).tiny)
            # tphate.py:set_diff_op uses PD.T @ PT. It does not row-normalize
            # the product. If the *whole* time view is zero, it falls back to
            # PD. Isolated rows stay zero; they are not replaced by identity.
            combined = torch.bmm(p_data.transpose(1, 2), p_time)
            has_time_view = p_time.sum((-1, -2)) > 0
            transition = torch.where(has_time_view[:, None, None], combined, p_data)
            diffused = transition
            for _ in range(self.diffusion_steps-1):
                diffused = torch.bmm(diffused, transition)
            # gamma=1 in official _calculate_potential: additive 1e-7,
            # followed by transpose, so rows index points for distance/MDS.
            potential = torch.log(diffused+1e-7).transpose(1, 2)
            potential *= active_pairs
            difference = potential-potential[:, -1:, :]
            profile = (difference.square().sum(-1)/count.clamp_min(1)[:, None]).sqrt()
            profile = profile*mask
            profile = torch.where(count[:, None]>1, profile, torch.zeros_like(profile))
            profile = F.pad(profile, (self.window-n, 0))
            if return_components:
                return dict(mask=mask, count=count, distance=distance, kernel=kernel,
                            p_data=p_data, acf=acf, p_time=p_time,
                            transition=transition, diffused=diffused,
                            potential=potential, profile=profile)
            return profile, mask

    def geometry_profile(self, sequence, age, valid):
        return self._geometry(sequence, age, valid)

    def geometry_components(self, sequence, age, valid):
        """Inspectable operators for the independent NumPy reference check."""
        return self._geometry(sequence, age, valid, return_components=True)

    def forward(self, sequence, age, valid):
        profile, mask = self.geometry_profile(sequence, age, valid)
        return zero_empty(self.readout(profile), mask)
