"""The retained rate architecture with a signed, unprotected reference clock."""
from pathlib import Path
import sys

import torch

from sage.model import PostWashReferenceMargin


class SignedReferenceRateModel(PostWashReferenceMargin):
    """M_ref + signed_dt * (sensor_rate - evidence_conditioned_decline).

    M_ref is the supplied recorded assessment at its real reference timestamp.
    Negative signed_dt estimates earlier wash-period points; no report-time
    clipping, waiting mask or minimum postwash-history ramp is applied.
    Architecture, nonlinearities and ordinary padding safeguards otherwise
    retain the original known-reference rate model.
    """

    def __init__(self,args,relative_decay_init=0.):
        if not args.anchored_reference_rate_head or args.no_wash_context:
            raise ValueError("Signed-reference baseline requires the retained reference-rate architecture")
        super().__init__(args,relative_decay_init=relative_decay_init)

    def forward(self,sequence,age,context,valid,reference,anchor_sequence=None,
                anchor_age=None,anchor_context=None,anchor_valid=None,return_slope=False):
        feature,_current_age,current_context,_window_coverage=self.encoder(
            sequence,age,context,valid,return_feature=True)
        residual=self.residual_head(self.residual_norm(
            torch.cat([feature,reference[:,None]],-1))).squeeze(-1)
        signed_time=current_context[:,3]
        wash_count=current_context[:,1]
        patch_quality=self._effective_patch_quality(valid)
        sensor_trend=self._window_sensor_trend(sequence,valid)
        gate_input=torch.cat([sensor_trend,wash_count[:,None],patch_quality[:,None]],-1)
        decay_gate=torch.sigmoid(self.decay_gate_head(
            self.decay_gate_norm(gate_input)).squeeze(-1))
        effective_decay=self.relative_decay_root.square()*decay_gate
        prediction=reference+signed_time*(residual-effective_decay)
        if return_slope:
            return prediction,effective_decay
        return prediction
