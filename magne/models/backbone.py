import torch
from torch import nn
from torch.nn import functional as F


class GeGLU(nn.Module):
    def forward(self, tensor):
        value, gate = tensor.chunk(2, dim=-1)
        return value * F.gelu(gate)


class KernelCausalTimeAttention(nn.Module):
    """Causal temporal attention with a learned age-duration-exposure kernel."""

    def __init__(
        self,
        hidden_dim,
        num_heads,
        exposure_dim,
        num_sensors,
        distribution_kernel=False,
        dropout=0.1,
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        kernel_hidden = max(16, hidden_dim // 2)
        self.history_kernel = nn.Sequential(
            nn.Linear(3 + exposure_dim, kernel_hidden),
            nn.GELU(),
            nn.Linear(kernel_hidden, num_heads),
        )
        self.distribution_kernel = distribution_kernel
        if distribution_kernel:
            rng_state = torch.get_rng_state()
            distribution_dim = 2 * num_sensors
            cross_rank = max(4, min(8, hidden_dim // num_heads))
            self.distribution_direction = nn.Linear(
                distribution_dim, num_heads, bias=False
            )
            self.absolute_cross = nn.Linear(
                3 + 2 * exposure_dim, num_heads * cross_rank, bias=False
            )
            self.distribution_cross = nn.Linear(
                distribution_dim, num_heads * cross_rank, bias=False
            )
            self.cross_gate = nn.Parameter(torch.zeros(num_heads))
            self.cross_rank = cross_rank
            nn.init.zeros_(self.distribution_direction.weight)
            torch.set_rng_state(rng_state)
        else:
            self.distribution_direction = None
            self.absolute_cross = None
            self.distribution_cross = None
            self.register_parameter("cross_gate", None)
            self.cross_rank = 0
        self.attention_dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens,
        patch_age,
        patch_exposure,
        patch_valid,
        patch_distribution=None,
    ):
        batch, variables, patches, dim = tokens.shape
        flattened = tokens.reshape(batch * variables, patches, dim)
        qkv = self.qkv(flattened).reshape(
            batch * variables, patches, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)
        value = value.permute(0, 2, 1, 3)
        logits = torch.matmul(query, key.transpose(-2, -1)) / self.head_dim ** 0.5

        query_age = patch_age[:, :, None]
        key_age = patch_age[:, None, :]
        lag = (query_age - key_age).clamp_min(0.0)
        pair_parts = [
            key_age.expand(-1, patches, -1).unsqueeze(-1),
            lag.unsqueeze(-1),
            query_age.expand(-1, -1, patches).unsqueeze(-1),
        ]
        if patch_exposure.shape[-1]:
            pair_parts.append(
                patch_exposure[:, None, :, :].expand(-1, patches, -1, -1)
            )
        pair_context = torch.cat(pair_parts, dim=-1)
        history_bias = self.history_kernel(pair_context).permute(0, 3, 1, 2)
        causal = torch.ones(
            patches, patches, dtype=torch.bool, device=tokens.device
        ).tril()
        if self.distribution_kernel:
            if patch_distribution is None:
                raise ValueError("patch_distribution is required by the joint kernel")
            query_distribution = patch_distribution[:, :, None, :]
            key_distribution = patch_distribution[:, None, :, :]
            distribution_delta = query_distribution - key_distribution
            sensor_count = distribution_delta.shape[-1] // 2
            mean_delta = distribution_delta[..., :sensor_count]
            scale_delta = (
                query_distribution[..., sensor_count:].exp()
                - key_distribution[..., sensor_count:].exp()
            )
            wasserstein_distance = (
                mean_delta.square().sum(dim=-1)
                + scale_delta.square().sum(dim=-1)
            )
            normalized_delta = distribution_delta / (2 * sensor_count) ** 0.5
            direction_bias = self.distribution_direction(
                normalized_delta
            ).permute(0, 3, 1, 2)
            normalized_distance = torch.log1p(
                wasserstein_distance / sensor_count
            )

            cross_parts = list(pair_parts)
            if patch_exposure.shape[-1]:
                query_exposure = patch_exposure[:, :, None, :]
                key_exposure = patch_exposure[:, None, :, :]
                cross_parts.append(query_exposure - key_exposure)
            cross_context = torch.cat(cross_parts, dim=-1)
            absolute_factor = self.absolute_cross(cross_context).reshape(
                batch, patches, patches, self.num_heads, self.cross_rank
            )
            distribution_factor = self.distribution_cross(
                distribution_delta
            ).reshape(
                batch, patches, patches, self.num_heads, self.cross_rank
            )
            absolute_factor = F.normalize(absolute_factor, dim=-1, eps=1e-6)
            distribution_factor = F.normalize(
                distribution_factor, dim=-1, eps=1e-6
            )
            cross_bias = (absolute_factor * distribution_factor).sum(dim=-1)
            cross_bias = cross_bias.permute(0, 3, 1, 2)
            cross_bias = (
                torch.tanh(self.cross_gate)[None, :, None, None]
                * cross_bias
            )
            raw_distribution_bias = (
                direction_bias
                - normalized_distance[:, None]
                + cross_bias
            )
            valid_history = causal[None] & patch_valid[:, None, :]
            valid_key_count = valid_history.sum(dim=-1).clamp_min(1)
            energy_radius = torch.rsqrt(
                valid_key_count.to(tokens.dtype) * self.num_heads
            )
            distribution_bias = (
                energy_radius[:, None, :, None]
                * torch.tanh(raw_distribution_bias)
            )
            history_bias = history_bias + distribution_bias

        history_bias = history_bias.repeat_interleave(variables, dim=0)
        logits = logits + history_bias

        allowed = causal[None, :, :] & patch_valid[:, None, :]
        # Give padded query rows one harmless key, then explicitly zero their output.
        diagonal = torch.eye(patches, dtype=torch.bool, device=tokens.device)[None]
        allowed = allowed | ((~patch_valid)[:, :, None] & diagonal)
        allowed = allowed.repeat_interleave(variables, dim=0)
        logits = logits.masked_fill(~allowed[:, None], torch.finfo(logits.dtype).min)
        weights = self.attention_dropout(torch.softmax(logits, dim=-1))
        attended = torch.matmul(weights, value)
        attended = attended.permute(0, 2, 1, 3).reshape(
            batch * variables, patches, dim
        )
        query_valid = patch_valid.repeat_interleave(variables, dim=0)
        attended = attended * query_valid[:, :, None].to(attended.dtype)
        return self.output(attended).reshape(batch, variables, patches, dim)


class KernelCurrentPooling(nn.Module):
    """Use the last valid patch as the sole query over the complete history."""

    def __init__(
        self,
        hidden_dim,
        num_heads,
        exposure_dim,
        num_sensors,
        distribution_kernel=False,
        dropout=0.1,
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key_value = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        kernel_hidden = max(16, hidden_dim // 2)
        self.history_kernel = nn.Sequential(
            nn.Linear(3 + exposure_dim, kernel_hidden),
            nn.GELU(),
            nn.Linear(kernel_hidden, num_heads),
        )
        self.distribution_kernel = distribution_kernel
        if distribution_kernel:
            rng_state = torch.get_rng_state()
            distribution_dim = 2 * num_sensors
            cross_rank = max(4, min(8, hidden_dim // num_heads))
            self.distribution_direction = nn.Linear(
                distribution_dim, num_heads, bias=False
            )
            self.absolute_cross = nn.Linear(
                3 + 2 * exposure_dim, num_heads * cross_rank, bias=False
            )
            self.distribution_cross = nn.Linear(
                distribution_dim, num_heads * cross_rank, bias=False
            )
            self.cross_gate = nn.Parameter(torch.zeros(num_heads))
            self.cross_rank = cross_rank
            nn.init.zeros_(self.distribution_direction.weight)
            torch.set_rng_state(rng_state)
        else:
            self.distribution_direction = None
            self.absolute_cross = None
            self.distribution_cross = None
            self.register_parameter("cross_gate", None)
            self.cross_rank = 0
        self.attention_dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens,
        patch_age,
        patch_exposure,
        patch_valid,
        patch_distribution=None,
    ):
        # tokens [B,V,P,D]. The selected current query is different per sample.
        batch, variables, patches, dim = tokens.shape
        positions = torch.arange(patches, device=tokens.device)[None]
        current_index = positions.masked_fill(~patch_valid, -1).max(dim=1).values
        if (current_index < 0).any():
            raise ValueError("Every sample must contain at least one valid patch")
        gather_index = current_index[:, None, None, None].expand(
            -1, variables, 1, dim
        )
        current_tokens = tokens.gather(2, gather_index).squeeze(2)
        query = self.query(current_tokens).reshape(
            batch, variables, self.num_heads, self.head_dim
        )

        key_value = self.key_value(tokens).reshape(
            batch, variables, patches, 2, self.num_heads, self.head_dim
        )
        key, value = key_value.unbind(dim=3)
        logits = torch.einsum("bvhd,bvphd->bvhp", query, key) / self.head_dim ** 0.5

        current_age = patch_age.gather(1, current_index[:, None])
        lag = (current_age - patch_age).clamp_min(0.0)
        pair_parts = [
            patch_age[:, :, None],
            lag[:, :, None],
            current_age[:, None, :].expand(-1, patches, -1),
        ]
        if patch_exposure.shape[-1]:
            pair_parts.append(patch_exposure)
        pair_context = torch.cat(pair_parts, dim=-1)
        history_bias = self.history_kernel(pair_context).permute(0, 2, 1)
        if self.distribution_kernel:
            if patch_distribution is None:
                raise ValueError("patch_distribution is required by the joint kernel")
            current_distribution = patch_distribution.gather(
                1,
                current_index[:, None, None].expand(
                    -1, 1, patch_distribution.shape[-1]
                ),
            ).squeeze(1)
            distribution_delta = current_distribution[:, None, :] - patch_distribution
            sensor_count = distribution_delta.shape[-1] // 2
            mean_delta = distribution_delta[..., :sensor_count]
            scale_delta = (
                current_distribution[:, None, sensor_count:].exp()
                - patch_distribution[..., sensor_count:].exp()
            )
            wasserstein_distance = (
                mean_delta.square().sum(dim=-1)
                + scale_delta.square().sum(dim=-1)
            )
            normalized_delta = distribution_delta / (2 * sensor_count) ** 0.5
            direction_bias = self.distribution_direction(
                normalized_delta
            ).permute(0, 2, 1)
            normalized_distance = torch.log1p(
                wasserstein_distance / sensor_count
            )

            cross_parts = list(pair_parts)
            if patch_exposure.shape[-1]:
                current_exposure = patch_exposure.gather(
                    1,
                    current_index[:, None, None].expand(
                        -1, 1, patch_exposure.shape[-1]
                    ),
                ).squeeze(1)
                cross_parts.append(current_exposure[:, None, :] - patch_exposure)
            cross_context = torch.cat(cross_parts, dim=-1)
            absolute_factor = self.absolute_cross(cross_context).reshape(
                batch, patches, self.num_heads, self.cross_rank
            )
            distribution_factor = self.distribution_cross(
                distribution_delta
            ).reshape(batch, patches, self.num_heads, self.cross_rank)
            absolute_factor = F.normalize(absolute_factor, dim=-1, eps=1e-6)
            distribution_factor = F.normalize(
                distribution_factor, dim=-1, eps=1e-6
            )
            cross_bias = (absolute_factor * distribution_factor).sum(dim=-1)
            cross_bias = cross_bias.permute(0, 2, 1)
            cross_bias = (
                torch.tanh(self.cross_gate)[None, :, None] * cross_bias
            )
            raw_distribution_bias = (
                direction_bias
                - normalized_distance[:, None]
                + cross_bias
            )
            valid_key_count = patch_valid.sum(dim=-1).clamp_min(1)
            energy_radius = torch.rsqrt(
                valid_key_count.to(tokens.dtype) * self.num_heads
            )
            distribution_bias = (
                energy_radius[:, None, None]
                * torch.tanh(raw_distribution_bias)
            )
            history_bias = history_bias + distribution_bias
        logits = logits + history_bias[:, None]
        logits = logits.masked_fill(
            ~patch_valid[:, None, None, :], torch.finfo(logits.dtype).min
        )
        weights = self.attention_dropout(torch.softmax(logits, dim=-1))
        pooled = torch.einsum("bvhp,bvphd->bvhd", weights, value)
        pooled = pooled.reshape(batch, variables, dim)
        return self.output(pooled).mean(dim=1)


class CausalAxialBlock(nn.Module):
    """Kernel-causal temporal attention, same-time channel attention, and FFN."""

    def __init__(
        self,
        hidden_dim=32,
        num_heads=4,
        exposure_dim=0,
        num_sensors=14,
        distribution_kernel=False,
        dropout=0.1,
    ):
        super().__init__()
        self.time_norm = nn.LayerNorm(hidden_dim)
        self.time_attention = KernelCausalTimeAttention(
            hidden_dim,
            num_heads,
            exposure_dim,
            num_sensors,
            distribution_kernel,
            dropout,
        )
        self.channel_norm = nn.LayerNorm(hidden_dim)
        self.channel_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            GeGLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens,
        patch_age,
        patch_exposure,
        patch_valid,
        patch_distribution=None,
    ):
        batch, variables, patches, dim = tokens.shape
        time_output = self.time_attention(
            self.time_norm(tokens),
            patch_age,
            patch_exposure,
            patch_valid,
            patch_distribution,
        )
        tokens = tokens + self.dropout(time_output)
        tokens = tokens * patch_valid[:, None, :, None].to(tokens.dtype)

        channel_input = self.channel_norm(tokens).permute(0, 2, 1, 3)
        channel_input = channel_input.reshape(batch * patches, variables, dim)
        channel_output, _ = self.channel_attention(
            channel_input, channel_input, channel_input, need_weights=False
        )
        channel_output = channel_output.reshape(batch, patches, variables, dim)
        tokens = tokens + self.dropout(channel_output.permute(0, 2, 1, 3))
        tokens = tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))
        return tokens * patch_valid[:, None, :, None].to(tokens.dtype)


class SensorHistoryRUL(nn.Module):
    """Temporal-only VisionRUL with causal age-duration-exposure attention."""

    def __init__(
        self,
        num_sensors=14,
        temporal_patch_size=10,
        temporal_patch_stride=None,
        hidden_dim=32,
        depth=3,
        num_heads=4,
        dropout=0.1,
        exposure_dim=0,
        readout="current",
        difference_embedding=False,
        difference_fusion="concat",
        output_mode="quality",
        output_activation="sigmoid",
        distribution_kernel=False,
        wash_conditioning=False,
        wash_quality_only=False,
        max_wash_count=1.0,
        quality_wash_count_index=None,
        wash_quality_output=True,
    ):
        super().__init__()
        if readout not in {"current", "mean"}:
            raise ValueError("readout must be 'current' or 'mean'")
        if output_mode not in {"direct", "quality"}:
            raise ValueError("output_mode must be 'direct' or 'quality'")
        if output_activation not in {"sigmoid", "softplus"}:
            raise ValueError("output_activation must be 'sigmoid' or 'softplus'")
        if difference_fusion not in {"concat", "residual"}:
            raise ValueError("difference_fusion must be 'concat' or 'residual'")
        self.num_sensors = num_sensors
        self.num_variables = num_sensors
        self.temporal_patch_size = temporal_patch_size
        self.temporal_patch_stride = (
            temporal_patch_size
            if temporal_patch_stride is None
            else int(temporal_patch_stride)
        )
        if not 1 <= self.temporal_patch_stride <= self.temporal_patch_size:
            raise ValueError(
                "temporal_patch_stride must be between 1 and temporal_patch_size"
            )
        self.exposure_dim = exposure_dim
        self.readout = readout
        self.embedding_dim = hidden_dim
        self.difference_embedding = difference_embedding
        self.difference_fusion = difference_fusion
        self.output_mode = output_mode
        self.output_activation = output_activation
        self.distribution_kernel = distribution_kernel
        self.wash_conditioning = bool(wash_conditioning)
        self.wash_quality_only = bool(wash_quality_only)
        if self.wash_conditioning and self.wash_quality_only:
            raise ValueError(
                "wash_conditioning and wash_quality_only are mutually exclusive"
            )
        self.wash_quality_output = bool(
            wash_quality_output
            and (self.wash_conditioning or self.wash_quality_only)
        )
        self.max_wash_count = max(float(max_wash_count), 1.0)
        self.quality_wash_count_index = quality_wash_count_index
        if quality_wash_count_index is not None:
            if not 0 <= int(quality_wash_count_index) < exposure_dim:
                raise ValueError(
                    "quality_wash_count_index must select an exposure channel"
                )
            self.quality_wash_count_index = int(quality_wash_count_index)
        self.attention_dim = hidden_dim * (
            2 if difference_embedding and difference_fusion == "concat" else 1
        )
        self.patch_embedding = nn.Conv2d(
            1,
            hidden_dim,
            kernel_size=(1, temporal_patch_size),
            stride=(1, self.temporal_patch_stride),
        )
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        nn.init.zeros_(self.patch_embedding.bias)
        if difference_embedding and difference_fusion == "concat":
            self.difference_patch_embedding = nn.Conv2d(
                1,
                hidden_dim,
                kernel_size=(1, temporal_patch_size),
                stride=(1, self.temporal_patch_stride),
            )
            nn.init.xavier_uniform_(
                self.difference_patch_embedding.weight.flatten(1)
            )
            nn.init.zeros_(self.difference_patch_embedding.bias)
        else:
            self.difference_patch_embedding = None
        self.blocks = nn.ModuleList(
            [
                CausalAxialBlock(
                    self.attention_dim,
                    num_heads,
                    exposure_dim,
                    num_sensors,
                    distribution_kernel,
                    dropout,
                )
                for _ in range(depth)
            ]
        )
        self.current_pool = KernelCurrentPooling(
            self.attention_dim,
            num_heads,
            exposure_dim,
            num_sensors,
            distribution_kernel,
            dropout,
        )
        self.output_norm = nn.LayerNorm(self.attention_dim)
        self.residual_predictor = nn.Linear(self.attention_dim, 1)
        nn.init.normal_(self.residual_predictor.weight, std=0.02)
        nn.init.zeros_(self.residual_predictor.bias)

        # The output prior is explicitly monotone decreasing in physical age and
        # valid-window coverage. Operating-condition exposure remains unconstrained.
        # Preserve the intended high/neutral initial RUL scale under either
        # output activation. softplus(log(exp(1)-1)) = 1.
        initial_prior_bias = (
            torch.log(torch.expm1(torch.tensor(1.0)))
            if output_activation == "softplus" else torch.tensor(3.0)
        )
        self.prior_bias = nn.Parameter(initial_prior_bias)
        self.age_decay_raw = nn.Parameter(torch.tensor(0.0))
        self.coverage_decay_raw = nn.Parameter(torch.tensor(0.0))
        self.gate_exponent_raw = nn.Parameter(torch.tensor(0.5413))
        if self.wash_conditioning:
            # Wash metadata conditions the sensor patch representation; it is
            # never introduced as an additional variable token.  Therefore
            # channel attention still operates exclusively over sensors.
            self.wash_event_embedding = nn.Embedding(2, self.attention_dim)
            nn.init.zeros_(self.wash_event_embedding.weight)
            nn.init.normal_(self.wash_event_embedding.weight[1], std=0.02)
            self.wash_count_projection = nn.Linear(
                1, self.attention_dim, bias=False
            )
            nn.init.xavier_uniform_(self.wash_count_projection.weight)
            self.wash_condition_norm = nn.LayerNorm(self.attention_dim)
        else:
            self.wash_event_embedding = None
            self.wash_count_projection = None
            self.wash_condition_norm = None
        # A softplus parameterization makes the learned restoration energy
        # non-negative without a hand-set multiplier or clipping threshold.
        # In quality-only mode, wash metadata bypasses all input tokens and
        # attention blocks and acts exclusively on the output prior.
        if self.wash_quality_output:
            self.wash_gain_raw = nn.Parameter(torch.tensor(-2.0))
        else:
            self.register_parameter("wash_gain_raw", None)
        if exposure_dim and self.quality_wash_count_index is None:
            prior_hidden = max(8, self.attention_dim // 2)
            self.prior_exposure = nn.Sequential(
                nn.Linear(exposure_dim, prior_hidden),
                nn.GELU(),
                nn.Linear(prior_hidden, 1),
            )
        else:
            self.prior_exposure = None
        if self.quality_wash_count_index is not None:
            # The attention kernel still receives every exposure channel, but
            # the output prior receives only normalized cumulative wash count.
            # A non-negative gain makes its restoration effect compete with
            # the explicitly non-negative absolute-age decay.
            self.quality_wash_gain_raw = nn.Parameter(torch.tensor(-2.0))
        else:
            self.register_parameter("quality_wash_gain_raw", None)

        # Construct the residual difference branch after the complete AbsoluteRUL
        # path so that, under the same seed, all baseline parameters retain the
        # exact same initialization. The zero gate makes the initial function
        # identical to AbsoluteRUL while still receiving a learning signal.
        if difference_embedding and difference_fusion == "residual":
            self.difference_patch_embedding = nn.Conv2d(
                1,
                hidden_dim,
                kernel_size=(1, temporal_patch_size),
                stride=(1, self.temporal_patch_stride),
            )
            nn.init.xavier_uniform_(
                self.difference_patch_embedding.weight.flatten(1)
            )
            nn.init.zeros_(self.difference_patch_embedding.bias)
            self.difference_norm = nn.LayerNorm(hidden_dim)
            self.difference_projection = nn.Linear(
                hidden_dim, hidden_dim, bias=False
            )
            nn.init.xavier_uniform_(self.difference_projection.weight)
            self.difference_gate = nn.Parameter(torch.tensor(0.0))
        else:
            self.difference_norm = None
            self.difference_projection = None
            self.difference_gate = None

    def _patch_context(self, cycle_ages, exposure, valid_cycle_mask):
        batch, length = cycle_ages.shape
        patch_size = self.temporal_patch_size
        patch_stride = self.temporal_patch_stride
        if length < patch_size:
            raise ValueError("Window length must be at least temporal_patch_size")
        mask_blocks = valid_cycle_mask.unfold(1, patch_size, patch_stride)
        age_blocks = cycle_ages.unfold(1, patch_size, patch_stride)
        patches = mask_blocks.shape[1]
        patch_valid = mask_blocks.any(dim=-1)
        masked_ages = age_blocks.masked_fill(~mask_blocks, -1.0)
        patch_age, last_index = masked_ages.max(dim=-1)
        patch_age = patch_age.clamp_min(0.0)

        if self.exposure_dim:
            exposure_blocks = exposure.unfold(
                1, patch_size, patch_stride
            ).permute(0, 1, 3, 2)
            gather_index = last_index[:, :, None, None].expand(
                -1, -1, 1, self.exposure_dim
            )
            patch_exposure = exposure_blocks.gather(2, gather_index).squeeze(2)
            patch_exposure = patch_exposure * patch_valid[:, :, None]
        else:
            patch_exposure = exposure.new_zeros(batch, patches, 0)
        patch_coverage = mask_blocks.float().mean(dim=-1)
        return patch_age, patch_exposure, patch_valid, patch_coverage

    def _patch_distribution(self, sequence, valid_cycle_mask):
        """Masked per-patch sensor means and log standard deviations."""
        batch, sensors, length = sequence.shape
        patch_size = self.temporal_patch_size
        patch_stride = self.temporal_patch_stride
        values = sequence.unfold(2, patch_size, patch_stride)
        mask = valid_cycle_mask.unfold(
            1, patch_size, patch_stride
        )[:, None]
        weights = mask.to(values.dtype)
        counts = weights.sum(dim=-1).clamp_min(1.0)
        means = (values * weights).sum(dim=-1) / counts
        centered = (values - means[..., None]) * weights
        variances = centered.square().sum(dim=-1) / counts
        scales = torch.sqrt(variances + 1e-5)
        valid = mask.any(dim=-1)
        means = means * valid.to(means.dtype)
        log_scales = torch.log(scales).masked_fill(~valid, 0.0)
        return torch.cat(
            [means.permute(0, 2, 1), log_scales.permute(0, 2, 1)], dim=-1
        )

    def _patch_wash_context(
        self, wash_event, wash_count, valid_cycle_mask
    ):
        """Aggregate maintenance metadata without creating variable tokens."""
        batch, length = wash_event.shape
        patch_size = self.temporal_patch_size
        patch_stride = self.temporal_patch_stride
        mask_blocks = valid_cycle_mask.unfold(1, patch_size, patch_stride)
        event_blocks = wash_event.unfold(1, patch_size, patch_stride)
        count_blocks = wash_count.unfold(1, patch_size, patch_stride)
        patches = mask_blocks.shape[1]
        patch_event = (
            event_blocks.masked_fill(~mask_blocks, 0).amax(dim=-1) > 0
        ).long()
        positions = torch.arange(
            patch_size, device=wash_event.device
        )[None, None, :].expand(batch, patches, -1)
        last_index = positions.masked_fill(~mask_blocks, -1).max(dim=-1).values
        safe_index = last_index.clamp_min(0)
        patch_count = count_blocks.gather(
            2, safe_index[:, :, None]
        ).squeeze(-1)
        patch_valid = last_index >= 0
        patch_count = (
            patch_count.clamp_min(0.0) / self.max_wash_count
        ) * patch_valid.to(patch_count.dtype)
        patch_event = patch_event * patch_valid.long()
        return patch_event, patch_count

    @staticmethod
    def _valid_temporal_difference(sequence, valid_cycle_mask):
        """First difference without a false jump at the padding boundary."""
        difference = torch.zeros_like(sequence)
        valid_pairs = valid_cycle_mask[:, 1:] & valid_cycle_mask[:, :-1]
        difference[:, :, 1:] = (
            sequence[:, :, 1:] - sequence[:, :, :-1]
        ) * valid_pairs[:, None, :].to(sequence.dtype)
        return difference

    def _quality_gated_output(
        self,
        feature,
        current_age,
        current_exposure,
        window_coverage,
        current_wash_count=None,
    ):
        age_decay = F.softplus(self.age_decay_raw)
        coverage_decay = F.softplus(self.coverage_decay_raw)
        prior_logit = (
            self.prior_bias
            - age_decay * current_age
            - coverage_decay * window_coverage
        )
        if self.prior_exposure is not None:
            prior_logit = prior_logit + self.prior_exposure(
                current_exposure
            ).squeeze(-1)
        if self.quality_wash_count_index is not None:
            prior_logit = prior_logit + F.softplus(
                self.quality_wash_gain_raw
            ) * current_exposure[:, self.quality_wash_count_index]
        if self.wash_quality_output:
            if current_wash_count is None:
                raise ValueError(
                    "current_wash_count is required when wash quality output is enabled"
                )
            prior_logit = prior_logit + F.softplus(
                self.wash_gain_raw
            ) * current_wash_count

        gate_exponent = F.softplus(self.gate_exponent_raw) + 1e-3
        quality = window_coverage.clamp(1e-6, 1.0).pow(gate_exponent)
        residual = self.residual_predictor(
            self.output_norm(feature)
        ).squeeze(-1)
        output_logit = prior_logit + quality * residual
        if self.output_activation == "softplus":
            prediction = F.softplus(output_logit)
            prior = F.softplus(prior_logit)
        else:
            prediction = torch.sigmoid(output_logit)
            prior = torch.sigmoid(prior_logit)
        return prediction, prior, quality

    def forward(
        self,
        sequence,
        cycle_ages,
        exposure,
        valid_cycle_mask,
        return_feature=False,
        wash_event=None,
        wash_count=None,
    ):
        if sequence.ndim != 3:
            raise ValueError(f"Expected [B, sensors, time], got {tuple(sequence.shape)}")
        if sequence.shape[1] != self.num_sensors:
            raise ValueError(
                f"Expected {self.num_sensors} sensors, got {sequence.shape[1]}"
            )
        if sequence.shape[-1] < self.temporal_patch_size:
            raise ValueError("Window length must be at least temporal_patch_size")
        if exposure.shape[-1] != self.exposure_dim:
            raise ValueError(
                f"Expected exposure_dim={self.exposure_dim}, got {exposure.shape[-1]}"
            )

        token_map = self.patch_embedding(sequence.unsqueeze(1))
        if self.difference_patch_embedding is not None:
            difference = self._valid_temporal_difference(
                sequence, valid_cycle_mask
            )
            difference_map = self.difference_patch_embedding(
                difference.unsqueeze(1)
            )
            if self.difference_fusion == "concat":
                token_map = torch.cat([token_map, difference_map], dim=1)
            else:
                difference_tokens = difference_map.permute(0, 2, 3, 1)
                difference_tokens = self.difference_projection(
                    self.difference_norm(difference_tokens)
                ).permute(0, 3, 1, 2)
                token_map = token_map + torch.tanh(
                    self.difference_gate
                ) * difference_tokens
        tokens = token_map.permute(0, 2, 3, 1)
        patch_age, patch_exposure, patch_valid, patch_coverage = self._patch_context(
            cycle_ages, exposure, valid_cycle_mask
        )
        patch_distribution = (
            self._patch_distribution(sequence, valid_cycle_mask)
            if self.distribution_kernel else None
        )
        if self.wash_conditioning:
            if wash_event is None or wash_count is None:
                raise ValueError(
                    "wash_event and wash_count are required when wash conditioning is enabled"
                )
            if wash_event.shape != cycle_ages.shape or wash_count.shape != cycle_ages.shape:
                raise ValueError(
                    "wash_event and wash_count must have shape [batch, time]"
                )
            patch_wash_event, patch_wash_count = self._patch_wash_context(
                wash_event, wash_count, valid_cycle_mask
            )
            wash_condition = self.wash_condition_norm(
                self.wash_event_embedding(patch_wash_event)
                + self.wash_count_projection(patch_wash_count[:, :, None])
            )
            tokens = tokens + wash_condition[:, None, :, :]
        tokens = tokens * patch_valid[:, None, :, None].to(tokens.dtype)

        for block in self.blocks:
            tokens = block(
                tokens,
                patch_age,
                patch_exposure,
                patch_valid,
                patch_distribution,
            )
        if self.readout == "current":
            feature = self.current_pool(
                tokens,
                patch_age,
                patch_exposure,
                patch_valid,
                patch_distribution,
            )
        else:
            weights = patch_valid[:, None, :, None].to(tokens.dtype)
            pooled = (tokens * weights).sum(dim=(1, 2))
            denominator = (
                patch_valid.sum(dim=1) * self.num_variables
            ).clamp_min(1)
            feature = pooled / denominator[:, None].to(pooled.dtype)

        current_age = cycle_ages.max(dim=1).values
        positions = torch.arange(
            cycle_ages.shape[1], device=cycle_ages.device
        )[None].expand_as(cycle_ages)
        last_cycle = positions.masked_fill(~valid_cycle_mask, -1).max(dim=1).values
        if self.exposure_dim:
            current_exposure = exposure.gather(
                1,
                last_cycle[:, None, None].expand(-1, 1, self.exposure_dim),
            ).squeeze(1)
        else:
            current_exposure = exposure.new_zeros(sequence.shape[0], 0)
        if self.wash_quality_output:
            if wash_count is None:
                raise ValueError(
                    "wash_count is required when wash quality output is enabled"
                )
            if wash_count.shape != cycle_ages.shape:
                raise ValueError(
                    "wash_count must have shape [batch, time]"
                )
            current_wash_count = wash_count.gather(
                1, last_cycle[:, None]
            ).squeeze(1).clamp_min(0.0) / self.max_wash_count
        else:
            current_wash_count = None
        window_coverage = valid_cycle_mask.float().mean(dim=1)
        if return_feature:
            return feature, current_age, current_exposure, window_coverage
        if self.output_mode == "quality":
            prediction, _, _ = self._quality_gated_output(
                feature,
                current_age,
                current_exposure,
                window_coverage,
                current_wash_count,
            )
        else:
            prediction = torch.sigmoid(
                self.residual_predictor(self.output_norm(feature)).squeeze(-1)
            )
        return prediction

    def parameter_summary(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return {"total": total, "trainable": trainable}


# Public experiment name for the raw-value, causal-kernel, quality-gated model.
AbsoluteRUL = SensorHistoryRUL
