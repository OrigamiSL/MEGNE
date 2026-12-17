"""GDNN temporal attention and current-state pooling with shared geometry."""
import copy
import torch
from torch import nn

from .gdnn_geometry import GDNNGeometry


class GDNNTimeAttention(nn.Module):
    def __init__(self, original, sensors, beta):
        super().__init__()
        width, heads = original.hidden_dim, original.num_heads
        self.heads, self.head_dim = heads, original.head_dim
        self.kernel = GDNNGeometry(width, heads, sensors, original.cross_rank, beta)
        self.kernel.initialize_from(original)
        self.value = nn.Linear(width, width)
        with torch.no_grad():
            self.value.weight.copy_(original.qkv.weight[2*width:])
            self.value.bias.copy_(original.qkv.bias[2*width:])
        self.output = copy.deepcopy(original.output)
        self.history_kernel = copy.deepcopy(original.history_kernel)
        self.attention_dropout = copy.deepcopy(original.attention_dropout)

    def forward(self, tokens, patch_age, patch_exposure, patch_valid, patch_distribution=None):
        batch, variables, count, width = tokens.shape
        if patch_exposure.shape[-1]:
            raise ValueError("This isolated experiment implements the active exposure_dim=0 model")
        score = self.kernel(tokens, patch_age, patch_valid, patch_distribution)
        aq, ak = patch_age[:, :, None], patch_age[:, None, :]
        context = torch.stack([ak.expand(-1, count, -1), (aq-ak).clamp_min(0),
                               aq.expand(-1, -1, count)], -1)
        time_bias = self.history_kernel(context).permute(0, 3, 1, 2)
        score = score+time_bias[:, None]
        causal = torch.ones(count, count, dtype=torch.bool, device=tokens.device).tril()
        allowed = causal[None]&patch_valid[:, None]
        diagonal = torch.eye(count, dtype=torch.bool, device=tokens.device)[None]
        allowed = allowed|((~patch_valid)[:, :, None]&diagonal)
        score = score.masked_fill(~allowed[:, None, None], torch.finfo(score.dtype).min)
        weights = self.attention_dropout(score.softmax(-1))
        values = self.value(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        values = values.permute(0, 1, 3, 2, 4)
        attended = (weights.to(values.dtype)@values).permute(0, 1, 3, 2, 4).reshape(batch, variables, count, width)
        attended = attended*patch_valid[:, None, :, None].to(attended.dtype)
        return self.output(attended)


class GDNNCurrentPooling(nn.Module):
    def __init__(self, original, sensors, beta):
        super().__init__()
        width, heads = original.query.in_features, original.num_heads
        self.heads, self.head_dim = heads, original.head_dim
        self.kernel = GDNNGeometry(width, heads, sensors, original.cross_rank, beta)
        self.kernel.initialize_from(original, pooling=True)
        self.value = nn.Linear(width, width)
        with torch.no_grad():
            self.value.weight.copy_(original.key_value.weight[width:])
            self.value.bias.copy_(original.key_value.bias[width:])
        self.output = copy.deepcopy(original.output)
        self.history_kernel = copy.deepcopy(original.history_kernel)
        self.attention_dropout = copy.deepcopy(original.attention_dropout)

    def forward(self, tokens, patch_age, patch_exposure, patch_valid, patch_distribution=None):
        batch, variables, count, width = tokens.shape
        if patch_exposure.shape[-1]:
            raise ValueError("This experiment expects exposure_dim=0")
        positions = torch.arange(count, device=tokens.device)[None]
        current = positions.masked_fill(~patch_valid, -1).max(-1).values
        if bool((current < 0).any()):
            raise ValueError("Every pooling input must contain a valid patch")
        score = self.kernel(tokens, patch_age, patch_valid, patch_distribution, current).squeeze(-2)
        current_age = patch_age.gather(1, current[:, None])
        context = torch.stack([patch_age, (current_age-patch_age).clamp_min(0),
                               current_age.expand(-1, count)], -1)
        time_bias = self.history_kernel(context).permute(0, 2, 1)
        score = (score+time_bias[:, None]).masked_fill(~patch_valid[:, None, None], torch.finfo(score.dtype).min)
        weights = self.attention_dropout(score.softmax(-1))
        values = self.value(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        pooled = torch.einsum("bvhp,bvphd->bvhd", weights.to(values.dtype), values)
        return self.output(pooled.reshape(batch, variables, width)).mean(1)
