"""Common wash/filter interface surrounding a complete native-method encoder."""
import importlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..joint_observation.model import ObservationModel, JointWashFilter
from ..joint_observation.memory import GatedFourCascade
from ..joint_observation.history import robust_sensors
from ..observation_stability.obs_feature_age_bounded35_model import homogeneous_lift
from ..utils import inverse_softplus, seed_all


class NativeObservation(ObservationModel):
    def __init__(self, encoder, target_scale, method):
        nn.Module.__init__(self)
        self.encoder = encoder
        self.target_scale, self.hidden_dim, self.modes = float(target_scale), 32, 4
        self.method = method
        self.offset = nn.Linear(34, 10)
        self.sensitivity_delta = nn.Linear(34, 10)
        self.noise_scale = nn.Linear(34, 1)
        for layer in (self.offset, self.sensitivity_delta, self.noise_scale):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        nn.init.constant_(self.noise_scale.bias, inverse_softplus(1.))
        self.sensitivity = nn.Parameter(torch.zeros(10))
        self.covariance_raw = nn.Parameter(torch.zeros(55))
        self.register_buffer('covariance_indices', torch.tril_indices(10, 10), persistent=False)
        self.register_buffer('measurement_weights', torch.zeros(10, 32))
        self.control = nn.Sequential(nn.Linear(1, 24), nn.Tanh())
        self.drift, self.process = nn.Linear(24, 1), nn.Linear(24, 1)
        nn.init.zeros_(self.drift.weight); nn.init.constant_(self.drift.bias, -.03)
        nn.init.zeros_(self.process.weight); nn.init.constant_(self.process.bias, inverse_softplus(.5))
        self.events = nn.Sequential(nn.Linear(2, 24), nn.Tanh(), nn.Linear(24, 6))
        nn.init.zeros_(self.events[-1].weight); nn.init.zeros_(self.events[-1].bias)
        with torch.no_grad():
            self.events[-1].bias[0] = .1
            self.events[-1].bias[1] = inverse_softplus(9.)
        self.initial_recovery = nn.Linear(2, 4)
        nn.init.zeros_(self.initial_recovery.weight); nn.init.zeros_(self.initial_recovery.bias)
        self.install_variance_raw = nn.Parameter(torch.tensor(inverse_softplus(100.)))

    def process_condition(self, previous, initial):
        return self.control(initial[..., None])

    def _encode(self, sequence, age, valid, amp=False):
        flat_shape = sequence.shape[:-2]
        values = sequence.reshape(-1, 10, sequence.shape[-1])
        ages = age.reshape(-1, age.shape[-1])
        mask = valid.reshape_as(ages)
        active = mask.any(-1)
        features = values.new_zeros((values.shape[0], 32))
        if bool(active.any()):
            with torch.autocast(device_type=values.device.type, dtype=torch.bfloat16, enabled=amp):
                encoded = self.encoder(values[active], ages[active], mask[active])
            features[active] = encoded.float()
        return features.reshape(*flat_shape, 32)

    def _native_measurement(self, batch, amp=False):
        p = 10
        past = batch['sequence'][..., -(p-1):]
        age = batch['sequence_age'][..., -(p-1):]
        valid = batch['valid'][..., -(p-1):]
        if past.shape[-1] < p-1:
            padding = p-1-past.shape[-1]
            past, age = F.pad(past, (padding, 0)), F.pad(age, (padding, 0))
            valid = F.pad(valid, (padding, 0), value=False)
        values = torch.cat((past, batch['x'][..., None]), -1)
        ages = torch.cat((age, batch['current_day'][..., None]), -1)
        mask = torch.cat((valid, batch['active'][..., None]), -1)
        features = self._encode(values, ages, mask, amp)
        b = values.shape[0]
        reference = values.new_zeros((b, 10, p))
        reference[..., -1] = batch['initial_x']
        reference_valid = torch.zeros((b, p), dtype=torch.bool, device=values.device)
        reference_valid[..., -1] = True
        reference_features = self._encode(reference, reference.new_zeros((b, p)), reference_valid, amp)
        return F.linear(features-reference_features[:, None], self.measurement_weights)

    def latent_validity(self, batch):
        """A row is informative if at least one current physical sensor is valid.

        QC has already repaired all ten input values causally. Every encoded
        coordinate mixes those inputs, so one physical channel's QC flag cannot
        select one latent coordinate. The repaired first reference remains the
        same baseline for every later row; its QC is not a permanent row gate.
        """
        quality = batch['sensor_valid']
        row = quality.bool().any(-1) & batch['active'].bool()
        return row.to(dtype=batch['x'].dtype)[..., None].expand_as(quality)

    def observation_loss(self, batch, amp=False):
        y, h, noise, base_cov, _, _ = self.observation_parameters(batch, amp)
        delta = batch['target']-batch['initial']
        residual = y-h[..., 0]*delta[..., None]
        valid = self.latent_validity(batch)
        reference = base_cov[None, None]*valid[..., :, None]*valid[..., None, :]
        chol = torch.linalg.cholesky(noise+reference)
        whitened = torch.linalg.solve_triangular(chol, residual[..., None], upper=False).squeeze(-1)
        return .5*(whitened.square().sum(-1)+2.*torch.log(
            chol.diagonal(dim1=-2, dim2=-1)).sum(-1))/10.

    def observation_parameters(self, batch, amp=False):
        feature = self._encode(batch['sequence'], batch['sequence_age'], batch['valid'], amp)
        condition = homogeneous_lift(torch.cat((feature, batch['initial'][..., None]), -1))
        offset = self.offset(condition)
        sensitivity = self.sensitivity[None, None]+self.sensitivity_delta(condition)
        scale = F.softplus(self.noise_scale(condition).squeeze(-1))+1e-4
        indices = self.covariance_indices
        raw = self.covariance_raw.new_zeros((10, 10)).index_put((indices[0], indices[1]), self.covariance_raw)
        lower = torch.tril(raw, diagonal=-1)+torch.diag(F.softplus(raw.diagonal())+1e-4)
        base_cov = lower@lower.T+torch.eye(10, device=raw.device)*1e-5
        noise = scale[..., None, None]*base_cov[None, None]
        valid = self.latent_validity(batch)
        noise = noise*valid[..., :, None]*valid[..., None, :]+torch.diag_embed(1-valid)
        b, t = batch['active'].shape
        identity = torch.eye(10, device=raw.device)[None, None].expand(b, t, -1, -1)
        h = torch.cat((sensitivity[..., None], identity), -1)*valid[..., None]
        y = (self._native_measurement(batch, amp)-offset)*valid
        return y, h, noise, base_cov, None, None


class NativeMethodFilter(JointWashFilter):
    def __init__(self, target_scale, method, seed, encoder_kwargs=None):
        nn.Module.__init__(self)
        module = importlib.import_module(f'.encoders.{method}', 'magne.method_ablations')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+13)
            encoder = module.Encoder(**(encoder_kwargs or {}))
        self.base = NativeObservation(encoder, target_scale, method)
        rates = torch.logspace(math.log10(1/30), math.log10(1/2), 4)
        self.memory = GatedFourCascade(rates)
        self.geometry_variant = method
        self.initialization_audit = dict(method=method, from_scratch=True,
            encoder_module=module.__name__, observation_condition='native_feature32 + known_m0',
            observation_head_width=34, process_condition='known_m0_only',
            Gaussian_measurement='native_encoded_current_window minus encoded_initial_reference',
            GDNN_modules=False, D1_D2_D3_branches=False, raw_measurement_bypass=False,
            sensor_summary_bypass=False, direct_age_bypass=False,
            shared_sensor_QC='production robust_sensors; previous-valid causal fill, first fallback TRAIN median',
            QC_mask_use='current physical any-valid row gate only; never a condition-network input',
            latent_observation_validity='all latent coordinates share active & current physical QC.any; no reference-QC intersection',
            NLL_reference_mask='same latent row mask as runtime Gaussian observation')


def fit_native_input_units(frame, engines, scaler, encoder):
    """Fit native TRAIN StandardScaler after the common causal sensor QC.

    For r=(x-c_R)/s_R, nonconstant columns use mean(r) and std(r,ddof=0).
    Thus (r-mean(r))/std(r)=(x-mean(x))/std(x). Official StandardScaler sets a
    constant raw column's scale to one; its equivalent r-coordinate divisor
    is 1/s_R, rather than one. Only requested TRAIN-engine rows enter this fit;
    their per-engine causal repair is identical to runtime and GLS preparation.
    Target and clock scales and the retained observation rows stay intact.
    """
    import numpy as np
    requested = sorted(set(map(str, engines)))
    selected = frame[frame.physical_engine_id.astype(str).isin(requested)]
    if len(selected) == 0:
        raise ValueError('No TRAIN-engine rows for native input StandardScaler')
    groups = [robust_sensors(rows.sort_values(['observation_datetime', 'installation_id']), scaler)[0]
              for _, rows in selected.groupby('physical_engine_id', sort=True)]
    values = np.concatenate(groups).astype(np.float64)
    if values.ndim != 2 or values.shape[1] != 10 or not np.isfinite(values).all():
        raise ValueError('Native input units require finite ten-sensor TRAIN records')
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    constant = np.ptp(values, axis=0) == 0
    robust_scale = np.asarray(scaler.sensor_scale, dtype=np.float64)
    if not np.isfinite(robust_scale).all() or np.any(robust_scale <= 0):
        raise ValueError('The existing TRAIN robust sensor scales must be positive')
    scale[constant] = 1./robust_scale[constant]
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError('Native StandardScaler units must be finite and positive')
    with torch.no_grad():
        encoder.native_input_center.copy_(torch.as_tensor(center,
            device=encoder.native_input_center.device, dtype=encoder.native_input_center.dtype))
        encoder.native_input_scale.copy_(torch.as_tensor(scale,
            device=encoder.native_input_scale.device, dtype=encoder.native_input_scale.dtype))
    return dict(kind='native_TRAIN_StandardScaler_after_shared_causal_QC', fitting_engines=requested,
                rows=len(selected), per_record_weight='equal', std_ddof=0,
                center_in_existing_robust_units=center.tolist(),
                scale_in_existing_robust_units=scale.tolist(),
                constant_columns=np.flatnonzero(constant).tolist(),
                constant_raw_scale=1., constant_robust_coordinate_scale='1/robust_sensor_scale',
                fitting_rule='TRAIN-engine records only, causally repaired within each engine; fixed per-sensor mean/std',
                shared_routes=['strict_past_history', 'current_inclusive_window',
                               'initial_singleton', 'GLS_calibration'],
                target_scaler_unchanged=True, value_clipping=False,
                quality_control='production robust_sensors; common previous-valid fill beyond ten TRAIN-IQR units',
                source='official NST/TimeMixer data_provider/data_loader.py StandardScaler')


def create_model(frame, engines, scaler, args):
    from .measurement import fit_observation, set_calibration
    seed_all(args.seed+101)
    model = NativeMethodFilter(scaler.target_scale, args.variant, args.seed+101).to(args.device)
    if args.variant in ('nonstationary', 'timemixer'):
        model.initialization_audit['native_input_normalization'] = fit_native_input_units(
            frame, engines, scaler, model.base.encoder)
    initialization = fit_observation(frame, engines, scaler, model.base.encoder, args.device, args.amp)
    set_calibration(model, initialization)
    model.initialization_audit['measurement_fit'] = initialization['measurement_spec']
    return model, initialization
