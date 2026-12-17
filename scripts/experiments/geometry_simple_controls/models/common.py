"""Only the declared encoder changes; observation/water installers live outside.

W2/D1 have raw empirical Values and fixed statistic-based temporal matching.
The remaining controls retain the production ordered patch encoder and every
attention/FFN/Value path, replacing only the four matching kernels.
"""
from __future__ import annotations

import copy
import hashlib
import importlib

import torch
from torch import nn

from scripts.experiments.geometry_core_current.models.common import (
    ContentGeometry, JointGeometry, KernelBase, ProfilePatchEmbedding,
    patch_pairs,
)

VARIANTS = ("euclidean", "manhattan", "cosine", "wasserstein2",
            "volterra2", "only_d1", "only_d2", "only_d3")
FIXED_STATISTICS = frozenset(("wasserstein2", "only_d1"))


class NoBiasTimeAttention(nn.Module):
    """The production Value/output/causal update, without learned time bias."""
    def __init__(self, source, kernel):
        super().__init__()
        self.heads, self.head_dim = source.heads, source.head_dim
        self.kernel = kernel
        self.value = copy.deepcopy(source.value)
        self.output = copy.deepcopy(source.output)
        self.attention_dropout = copy.deepcopy(source.attention_dropout)

    def forward(self, tokens, patch_age, patch_exposure, patch_valid,
                patch_distribution=None):
        batch, variables, count, width = tokens.shape
        if patch_exposure.shape[-1]:
            raise ValueError("The accepted encoder has exposure_dim=0")
        score = self.kernel(tokens, patch_age, patch_valid, patch_distribution)
        causal = torch.ones(count, count, dtype=torch.bool, device=tokens.device).tril()
        allowed = causal[None] & patch_valid[:, None]
        diagonal = torch.eye(count, dtype=torch.bool, device=tokens.device)[None]
        allowed = allowed | ((~patch_valid)[:, :, None] & diagonal)
        score = score.masked_fill(~allowed[:, None, None], torch.finfo(score.dtype).min)
        weights = self.attention_dropout(score.softmax(-1))
        values = self.value(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        values = values.permute(0, 1, 3, 2, 4)
        attended = (weights.to(values.dtype) @ values).permute(0, 1, 3, 2, 4)
        attended = attended.reshape(batch, variables, count, width)
        attended = attended * patch_valid[:, None, :, None].to(attended.dtype)
        return self.output(attended)


class NoBiasCurrentPooling(nn.Module):
    """Original last-valid-query pooling and Value/output, with fixed score."""
    def __init__(self, source, kernel):
        super().__init__()
        self.heads, self.head_dim = source.heads, source.head_dim
        self.kernel = kernel
        self.value = copy.deepcopy(source.value)
        self.output = copy.deepcopy(source.output)
        self.attention_dropout = copy.deepcopy(source.attention_dropout)

    def forward(self, tokens, patch_age, patch_exposure, patch_valid,
                patch_distribution=None):
        batch, variables, count, width = tokens.shape
        if patch_exposure.shape[-1]:
            raise ValueError("The accepted encoder has exposure_dim=0")
        positions = torch.arange(count, device=tokens.device)[None]
        current = positions.masked_fill(~patch_valid, -1).max(-1).values
        if bool((current < 0).any()):
            raise ValueError("Every pooling input needs one valid patch")
        score = self.kernel(tokens, patch_age, patch_valid, patch_distribution,
                            current).squeeze(-2)
        score = score.masked_fill(~patch_valid[:, None, None], torch.finfo(score.dtype).min)
        weights = self.attention_dropout(score.softmax(-1))
        values = self.value(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        pooled = torch.einsum("bvhp,bvphd->bvhd", weights.to(values.dtype), values)
        return self.output(pooled.reshape(batch, variables, width)).mean(1)


class RawValueBackbone(nn.Module):
    """Raw W2/D1 coordinates supply Values, residuals and fixed matching."""
    def __init__(self, source, variant, kernel_type):
        super().__init__()
        self.variant = variant
        for name in ("embedding_dim", "num_sensors", "num_variables",
                     "temporal_patch_size", "temporal_patch_stride",
                     "exposure_dim", "readout", "output_mode"):
            setattr(self, name, getattr(source, name))
        if self.exposure_dim or self.readout != "current":
            raise ValueError("Expected exposure0/current-readout production GDNN")
        self.patch_embedding = ProfilePatchEmbedding(
            variant, self.temporal_patch_size, self.temporal_patch_stride,
            self.embedding_dim, next(source.parameters()))
        self.blocks = copy.deepcopy(source.blocks)
        for block, old in zip(self.blocks, source.blocks):
            block.time_attention = NoBiasTimeAttention(
                old.time_attention, kernel_type(old.time_attention.kernel))
        self.current_pool = NoBiasCurrentPooling(
            source.current_pool, kernel_type(source.current_pool.kernel))

    def prepare(self, sequence, valid):
        tokens, patches = self.patch_embedding.encode(sequence, valid)
        return tokens, patches, patches.valid

    def forward(self, sequence, cycle_ages, exposure, valid_cycle_mask,
                return_feature=False, **unused):
        if not return_feature:
            raise ValueError("This backbone is used only as the MAGNE encoder")
        if exposure.shape[-1]:
            raise ValueError("Expected exposure_dim=0")
        tokens, patches, patch_valid = self.prepare(sequence, valid_cycle_mask)
        if not patch_valid.any(-1).all():
            raise ValueError("Every encoder input needs one nonempty patch")
        age = cycle_ages.unfold(-1, self.temporal_patch_size, self.temporal_patch_stride)
        valid = valid_cycle_mask.bool().unfold(
            -1, self.temporal_patch_size, self.temporal_patch_stride)
        patch_age = age.masked_fill(~valid, -1.).max(-1).values.clamp_min(0.)
        patch_exposure = exposure.new_zeros((*patch_age.shape, 0))
        for block in self.blocks:
            tokens = block(tokens, patch_age, patch_exposure, patch_valid, patches)
        feature = self.current_pool(tokens, patch_age, patch_exposure, patch_valid, patches)
        return (feature, sequence.new_zeros(sequence.shape[0]),
                sequence.new_zeros((sequence.shape[0], 0)),
                valid_cycle_mask.float().mean(-1))


def _digest(state):
    value = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value.update(key.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def install_geometry(model, variant, seed=2127):
    """Replace the encoder only; preserve outer tensors, parameters and RNG."""
    if variant not in VARIANTS:
        raise ValueError("Unknown simple geometry control: " + str(variant))
    if hasattr(model, "simple_geometry_audit"):
        raise ValueError("The simple geometry control is already installed")
    prefix = "base.encoder.backbone."
    source = model.base.encoder.backbone
    outer = {key: value.detach().clone() for key, value in model.state_dict().items()
             if not key.startswith(prefix)}
    parameter_ids = {key: id(value) for key, value in model.named_parameters()
                     if not key.startswith(prefix)}
    owner = importlib.import_module("." + variant, __package__)
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(int(seed))
        for index in cuda_devices:
            torch.cuda.default_generators[index].manual_seed(int(seed))
        if variant in FIXED_STATISTICS:
            replacement = RawValueBackbone(source, variant, owner.Kernel)
        else:
            replacement = copy.deepcopy(source)
            for block in replacement.blocks:
                block.time_attention.kernel = owner.Kernel(block.time_attention.kernel)
            replacement.current_pool.kernel = owner.Kernel(replacement.current_pool.kernel)
        replacement.variant = variant
        replacement = replacement.to(next(source.parameters()).device)
    model.base.encoder.backbone = replacement
    current = model.state_dict()
    after = {key: value for key, value in current.items() if not key.startswith(prefix)}
    if set(after) != set(outer) or any(not torch.equal(value, after[key])
                                       for key, value in outer.items()):
        raise AssertionError("Simple encoder installation changed an outer tensor")
    parameters = dict(model.named_parameters())
    if any(id(parameters[key]) != value for key, value in parameter_ids.items()):
        raise AssertionError("Simple encoder installation replaced an outer Parameter")
    fixed = variant in FIXED_STATISTICS
    model.simple_geometry_audit = dict(
        family="simple_production_temporal_kernel_controls_v1", variant=variant,
        initialization_seed=int(seed), outer_state_sha256=_digest(outer),
        outer_tensors_bitwise_equal=True, outer_parameters_identical=True,
        constructor_CPU_RNG_isolated=True,
        constructor_initialized_CUDA_RNG_devices_preserved=cuda_devices,
        constructor_does_not_initialize_CUDA=True,
        raw_statistics_Value_residual_input=fixed,
        production_ordered_MaskAwarePatch_retained=not fixed,
        all_time_kernels_and_current_pool_replaced=True,
        time_bias_retained=not fixed,
        channel_attention_FFN_Value_output_residual_retained=True,
        causal_mask_and_last_valid_query_retained=True,
        fixed_raw_statistic_temporal_scores=fixed,
        outer_observation_process_and_water_unchanged=True,
        parameters=sum(p.numel() for p in model.parameters()), **owner.PROFILE)
    return model
